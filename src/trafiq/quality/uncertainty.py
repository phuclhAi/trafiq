"""Uncertainty scoring and review triage.

An auto-labeled batch is only useful if a human can be pointed at the 5% of it
that is wrong. Ranking every instance by how likely it is to need an edit turns
"review 40,000 boxes" into "review 2,000 boxes and spot-check the rest", which
is the entire economic argument for auto-labeling.

The signals combined here are deliberately cheap and model-agnostic, so they
work for a classical proposal generator and for a large detector alike:

* **Score margin** - a detection at 0.55 is a coin flip.
* **Ensemble disagreement** - two sources that disagree on a box or its class.
* **Geometric implausibility** - size, aspect ratio and ground contact that do
  not match the class prior.
* **Temporal instability** - a box that jitters or flips class along its track.
* **Crowding** - heavy overlap, where NMS is most likely to have eaten a true
  positive. This is the dominant failure mode in Vietnamese traffic.
* **Class ambiguity** - `1 - class_score` where the labeler scores its class
  separately from its detection, as the LiDAR size classifier does. For a
  geometric labeler the name is the usual error, not the box.
"""

from __future__ import annotations

import numpy as np

from trafiq.core.geometry import box_iou, xyxy_to_cxcywh
from trafiq.core.types import (
    FLAG_NEEDS_REVIEW,
    FLAG_OCCLUDED,
    FLAG_TRUNCATED,
    InstanceTable,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy

DEFAULT_WEIGHTS: dict[str, float] = {
    "score": 1.0,
    "geometry": 0.8,
    "crowding": 0.7,
    "temporal": 0.6,
    "disagreement": 1.0,
    "size": 0.5,
    "class": 2.0,
}


def score_uncertainty(
    table: InstanceTable,
    taxonomy: Taxonomy | None = None,
    *,
    weights: dict[str, float] | None = None,
    write: bool = True,
) -> np.ndarray:
    """Per-instance uncertainty in [0, 1]. Writes to the `uncertainty` column."""
    tax = taxonomy or default_taxonomy()
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    n = len(table)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    parts = {
        "score": _score_component(table),
        "geometry": _geometry_component(table, tax),
        "crowding": _crowding_component(table),
        "temporal": _temporal_component(table),
        "disagreement": _disagreement_component(table),
        "size": _size_component(table),
        "class": _class_component(table),
    }
    total = np.zeros(n, dtype=np.float64)
    wsum = 0.0
    for k, v in parts.items():
        total += w.get(k, 0.0) * v
        wsum += w.get(k, 0.0)
    out = (total / max(wsum, 1e-9)).astype(np.float32)
    np.clip(out, 0.0, 1.0, out=out)
    if write:
        table.col("uncertainty")[:] = out
    return out


def _class_component(table: InstanceTable) -> np.ndarray:
    """1 - class confidence; zero where no labeler reported one."""
    cs = table.class_score.astype(np.float64)
    return np.where(np.isnan(cs), 0.0, 1.0 - np.clip(cs, 0.0, 1.0))


def _score_component(table: InstanceTable) -> np.ndarray:
    """Peaks at score 0.5 and falls off toward both extremes.

    A 0.05 detection is confidently wrong and a 0.98 one is confidently right;
    neither is worth a reviewer's time compared to the ambiguous middle.
    """
    s = table.score.astype(np.float64)
    return 1.0 - np.abs(2.0 * s - 1.0)


def _geometry_component(table: InstanceTable, tax: Taxonomy) -> np.ndarray:
    """How far a box's aspect ratio sits from its class's usual shape."""
    n = len(table)
    out = np.zeros(n)
    wh = xyxy_to_cxcywh(table.box)[:, 2:]
    ratio = wh[:, 0] / np.maximum(wh[:, 1], 1e-6)
    for c in tax:
        sel = table.class_id == c.id
        if not sel.any() or not c.size_prior:
            continue
        l, w_, h = c.size_prior
        # a vehicle seen from any angle projects between its width and its
        # length over its height
        lo, hi = 0.5 * w_ / h, 1.6 * l / h
        r = ratio[sel]
        dev = np.where(r < lo, lo / np.maximum(r, 1e-6), np.where(r > hi, r / hi, 1.0))
        out[sel] = np.clip(np.log(dev) / np.log(4.0), 0.0, 1.0)
    return out


def _size_component(table: InstanceTable) -> np.ndarray:
    """Tiny boxes are the least reliable labels in any dataset."""
    wh = xyxy_to_cxcywh(table.box)[:, 2:]
    area = np.maximum(wh[:, 0] * wh[:, 1], 1.0)
    # 32x32 px is roughly where a human stops being able to classify a vehicle
    return np.clip(1.0 - np.log(area) / np.log(1024.0), 0.0, 1.0)


def _crowding_component(table: InstanceTable) -> np.ndarray:
    """Maximum IoU with any other instance in the same frame.

    In dense motorbike traffic this is where NMS deletes true positives and
    where a merged box covers two riders, so it directly predicts edits.
    """
    n = len(table)
    out = np.zeros(n)
    for _, rows in table.image_slices().items():
        if len(rows) < 2:
            continue
        iou = box_iou(table.box[rows], table.box[rows])
        np.fill_diagonal(iou, 0.0)
        out[rows] = iou.max(axis=1)
    return np.clip(out / 0.6, 0.0, 1.0)


def _temporal_component(table: InstanceTable) -> np.ndarray:
    """Within a track: class flips and box-size jitter."""
    n = len(table)
    out = np.zeros(n)
    tids = table.track_id
    valid = tids >= 0
    if not valid.any():
        return out
    order = np.argsort(tids, kind="stable")
    sorted_ids = tids[order]
    bounds = np.flatnonzero(np.diff(sorted_ids)) + 1
    for g in np.split(order, bounds):
        if tids[g[0]] < 0 or len(g) < 2:
            continue
        g = g[np.argsort(table.frame_idx[g])]
        cls = table.class_id[g]
        flip = float(len(np.unique(cls)) - 1) / max(len(g) - 1, 1)
        wh = xyxy_to_cxcywh(table.box[g])[:, 2:]
        areas = np.maximum(wh[:, 0] * wh[:, 1], 1.0)
        jitter = np.abs(np.diff(np.log(areas)))
        jit = float(np.median(jitter)) if len(jitter) else 0.0
        out[g] = np.clip(flip + jit / 0.5, 0.0, 1.0)
    return out


def _disagreement_component(table: InstanceTable) -> np.ndarray:
    """Where multiple sources produced overlapping boxes with different classes.

    Only meaningful when `source_id` is populated by an ensemble run; it stays
    zero for a single-source table rather than inventing a signal.
    """
    n = len(table)
    out = np.zeros(n)
    src = table.source_id
    if len(np.unique(src[src >= 0])) < 2:
        return out
    for _, rows in table.image_slices().items():
        if len(rows) < 2:
            continue
        iou = box_iou(table.box[rows], table.box[rows])
        np.fill_diagonal(iou, 0.0)
        overlapping = iou > 0.5
        for i in range(len(rows)):
            partners = np.flatnonzero(overlapping[i])
            if len(partners) == 0:
                continue
            other_src = src[rows[partners]]
            other_cls = table.class_id[rows[partners]]
            cross = other_src != src[rows[i]]
            if not cross.any():
                continue
            disagree = (other_cls[cross] != table.class_id[rows[i]]).mean()
            out[rows[i]] = max(out[rows[i]], float(disagree))
    return out


# ---------------------------------------------------------------------------
# Triage
# ---------------------------------------------------------------------------


def review_queue(
    table: InstanceTable,
    *,
    budget: int | None = None,
    fraction: float | None = 0.15,
    min_uncertainty: float = 0.0,
    by_track: bool = True,
) -> np.ndarray:
    """Row indices to send to a human, most doubtful first.

    With `by_track`, a track's rows are ranked together by the track's worst
    instance and returned as a block. Reviewing a track as a unit is far faster
    than reviewing scattered frames of the same vehicle, and fixing it once
    fixes every frame.
    """
    n = len(table)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    unc = table.uncertainty.astype(np.float64).copy()
    forced = table.has_flag(FLAG_NEEDS_REVIEW)
    unc[forced] = 1.0

    if by_track and (table.track_id >= 0).any():
        tids = table.track_id
        keyed: dict[int, float] = {}
        for t in np.unique(tids[tids >= 0]):
            keyed[int(t)] = float(unc[tids == t].max())
        order_tracks = sorted(keyed, key=lambda t: -keyed[t])
        blocks = [np.flatnonzero(tids == t) for t in order_tracks]
        loose = np.flatnonzero(tids < 0)
        blocks.append(loose[np.argsort(-unc[loose])])
        out = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.int64)
    else:
        out = np.argsort(-unc)

    out = out[unc[out] >= min_uncertainty]
    if budget is None and fraction is not None:
        budget = max(1, int(round(n * fraction)))
    if budget is not None:
        out = out[:budget]
    return out.astype(np.int64)


def flag_for_review(
    table: InstanceTable, rows: np.ndarray | None = None, *, threshold: float = 0.6
) -> int:
    """Set FLAG_NEEDS_REVIEW on the given rows (or everything above threshold)."""
    if rows is None:
        rows = np.flatnonzero(table.uncertainty >= threshold)
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows):
        table.add_flags(rows, FLAG_NEEDS_REVIEW)
    return len(rows)


def summarize(table: InstanceTable, taxonomy: Taxonomy | None = None) -> dict:
    """Headline numbers for a labeling run."""
    tax = taxonomy or default_taxonomy()
    n = len(table)
    if n == 0:
        return {"instances": 0}
    counts: dict[str, int] = {}
    for cid, c in zip(*np.unique(table.class_id, return_counts=True)):
        cdef = tax.get(int(cid))
        counts[cdef.name if cdef else str(int(cid))] = int(c)
    unc = table.uncertainty
    return {
        "instances": n,
        "frames": int(len(np.unique(table.frame_idx))),
        "tracks": int(len(np.unique(table.track_id[table.track_id >= 0]))),
        "with_mask": int(sum(m is not None for m in table.masks)),
        "with_box3d": int((~np.isnan(table.box3d[:, 0])).sum()),
        "occluded": int(table.has_flag(FLAG_OCCLUDED).sum()),
        "truncated": int(table.has_flag(FLAG_TRUNCATED).sum()),
        "needs_review": int(table.has_flag(FLAG_NEEDS_REVIEW).sum()),
        "mean_score": float(table.score.mean()),
        "mean_uncertainty": float(unc.mean()),
        "p90_uncertainty": float(np.percentile(unc, 90)),
        "class_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
    }
