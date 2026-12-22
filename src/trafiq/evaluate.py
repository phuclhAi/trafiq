"""Detection metrics: AP for 2D boxes, masks and 3D/BEV boxes.

Why implement this rather than shelling out to pycocotools: the interesting
question for an auto-labeling tool is not "what is my mAP on COCO" but "how
much of this batch can a human accept without editing". That needs per-class
recall at a *label-quality* IoU (0.7-0.8, not 0.5), agreement between label
sources, and a confusion matrix over a Vietnamese taxonomy - none of which the
standard evaluator reports.

AP follows the COCO definition: 101-point interpolated precision, greedy
matching in descending score order, one prediction per ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from trafiq.core import rle
from trafiq.core.geometry import bev_iou, box3d_iou, box_iou
from trafiq.core.types import InstanceTable
from trafiq.taxonomy import Taxonomy, default_taxonomy

RECALL_POINTS = np.linspace(0.0, 1.0, 101)


@dataclass
class ClassResult:
    class_id: int
    name: str
    n_gt: int = 0
    n_pred: int = 0
    ap: float = 0.0
    ap50: float = 0.0
    ap75: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    mean_iou: float = 0.0


@dataclass
class EvalResult:
    iou_kind: str = "box2d"
    per_class: list[ClassResult] = field(default_factory=list)
    map: float = 0.0
    map50: float = 0.0
    map75: float = 0.0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    n_gt: int = 0
    n_pred: int = 0

    def format(self, top: int | None = None) -> str:
        lines = [
            f"{self.iou_kind}: mAP {self.map:.3f}  AP50 {self.map50:.3f}  AP75 {self.map75:.3f}"
            f"   (gt {self.n_gt}, pred {self.n_pred})",
            f"{'class':<22}{'n_gt':>6}{'n_pred':>8}{'AP':>7}{'AP50':>7}{'AP75':>7}{'P':>7}{'R':>7}{'mIoU':>7}",
        ]
        rows = sorted(self.per_class, key=lambda c: -c.n_gt)
        if top:
            rows = rows[:top]
        for c in rows:
            lines.append(
                f"{c.name:<22}{c.n_gt:>6}{c.n_pred:>8}{c.ap:>7.3f}{c.ap50:>7.3f}"
                f"{c.ap75:>7.3f}{c.precision:>7.3f}{c.recall:>7.3f}{c.mean_iou:>7.3f}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "iou_kind": self.iou_kind,
            "map": self.map,
            "map50": self.map50,
            "map75": self.map75,
            "micro_precision": self.micro_precision,
            "micro_recall": self.micro_recall,
            "n_gt": self.n_gt,
            "n_pred": self.n_pred,
            "per_class": [c.__dict__ for c in self.per_class],
        }


# ---------------------------------------------------------------------------
# IoU backends
# ---------------------------------------------------------------------------


def _iou_matrix(pred: InstanceTable, gt: InstanceTable, rows_p, rows_g, kind: str) -> np.ndarray:
    if len(rows_p) == 0 or len(rows_g) == 0:
        return np.zeros((len(rows_p), len(rows_g)), dtype=np.float32)
    if kind == "box2d":
        return box_iou(pred.box[rows_p], gt.box[rows_g])
    if kind == "bev":
        return bev_iou(pred.box3d[rows_p].astype(np.float64), gt.box3d[rows_g].astype(np.float64))
    if kind == "box3d":
        return box3d_iou(pred.box3d[rows_p].astype(np.float64), gt.box3d[rows_g].astype(np.float64))
    if kind == "mask":
        pm = [pred.masks[i] for i in rows_p]
        gm = [gt.masks[i] for i in rows_g]
        if any(m is None for m in pm) or any(m is None for m in gm):
            # fall back per-pair so a few missing masks do not void the frame
            out = np.zeros((len(rows_p), len(rows_g)), dtype=np.float32)
            for i, a in enumerate(pm):
                for j, b in enumerate(gm):
                    if a is not None and b is not None and a["size"] == b["size"]:
                        out[i, j] = rle.mask_iou(a, b)
            return out
        return rle.mask_iou_matrix(pm, gm)
    raise ValueError(f"unknown iou kind {kind!r}")


# ---------------------------------------------------------------------------
# AP
# ---------------------------------------------------------------------------


def evaluate(
    pred: InstanceTable,
    gt: InstanceTable,
    taxonomy: Taxonomy | None = None,
    *,
    kind: str = "box2d",
    iou_thresholds: np.ndarray | None = None,
    primary_iou: float = 0.5,
    ignore_flags: int = 0,
    min_score: float = 0.0,
    class_agnostic: bool = False,
) -> EvalResult:
    """Compute per-class AP over the IoU sweep.

    Matching is per frame and per class, greedy by descending score, which is
    the COCO rule. Ground truth rows carrying any bit in `ignore_flags` are
    removed from both the recall denominator and the false-positive count, so
    a category the guideline says not to label cannot be penalised either way.

    `class_agnostic` collapses every class to one before matching, which
    separates two questions that normal AP conflates: did we find and localize
    the object, and did we name it correctly. For a geometric labeler those
    have very different answers, and only the second one needs a model.
    """
    tax = taxonomy or default_taxonomy()
    if class_agnostic:
        pred = pred.take(np.arange(len(pred)))
        gt = gt.take(np.arange(len(gt)))
        pred.class_id[:] = 0
        gt.class_id[:] = 0
    if iou_thresholds is None:
        iou_thresholds = np.arange(0.5, 1.0, 0.05)
    iou_thresholds = np.asarray(iou_thresholds, dtype=np.float64)

    keep_p = pred.score >= min_score
    if kind in ("bev", "box3d"):
        keep_p &= ~np.isnan(pred.box3d[:, 0])
    else:
        # an empty 2D box means "no 2D box" (a 3D label no camera sees), not
        # a detection at the image corner
        keep_p &= (pred.box[:, 2] > pred.box[:, 0]) & (pred.box[:, 3] > pred.box[:, 1])
    pred_rows_all = np.flatnonzero(keep_p)

    gt_keep = np.ones(len(gt), dtype=bool)
    if ignore_flags:
        gt_keep &= ~gt.has_flag(ignore_flags)
    if kind not in ("bev", "box3d"):
        gt_keep &= (gt.box[:, 2] > gt.box[:, 0]) & (gt.box[:, 3] > gt.box[:, 1])
    if kind in ("bev", "box3d"):
        gt_keep &= ~np.isnan(gt.box3d[:, 0])
    gt_rows_all = np.flatnonzero(gt_keep)

    pred_frames = _group(pred.frame_idx[pred_rows_all], pred_rows_all)
    gt_frames = _group(gt.frame_idx[gt_rows_all], gt_rows_all)
    frames = sorted(set(pred_frames) | set(gt_frames))

    classes = sorted(set(gt.class_id[gt_rows_all].tolist()) | set(pred.class_id[pred_rows_all].tolist()))
    result = EvalResult(iou_kind=kind, n_gt=len(gt_rows_all), n_pred=len(pred_rows_all))

    aps, ap50s, ap75s = [], [], []
    tp_total = fp_total = fn_total = 0

    for cid in classes:
        cdef = tax.get(int(cid))
        cr = ClassResult(class_id=int(cid), name=cdef.name if cdef else str(cid))

        scores_all: list[np.ndarray] = []
        matched_all: list[np.ndarray] = []   # (n_thr, n_pred) bool
        best_ious: list[float] = []
        n_gt = 0

        for f in frames:
            rp = np.array([r for r in pred_frames.get(f, []) if pred.class_id[r] == cid], dtype=np.int64)
            rg = np.array([r for r in gt_frames.get(f, []) if gt.class_id[r] == cid], dtype=np.int64)
            n_gt += len(rg)
            if len(rp) == 0:
                continue
            order = rp[np.argsort(-pred.score[rp])]
            iou = _iou_matrix(pred, gt, order, rg, kind) if len(rg) else np.zeros((len(order), 0))
            if iou.size:
                best_ious.extend(iou.max(axis=1).tolist())
            else:
                best_ious.extend([0.0] * len(order))

            matched = np.zeros((len(iou_thresholds), len(order)), dtype=bool)
            for ti, thr in enumerate(iou_thresholds):
                taken = np.zeros(len(rg), dtype=bool)
                for pi in range(len(order)):
                    if iou.shape[1] == 0:
                        break
                    cand = iou[pi].copy()
                    cand[taken] = -1.0
                    j = int(np.argmax(cand)) if cand.size else -1
                    if j >= 0 and cand[j] >= thr:
                        taken[j] = True
                        matched[ti, pi] = True
            scores_all.append(pred.score[order])
            matched_all.append(matched)

        cr.n_gt = n_gt
        cr.n_pred = int(sum(len(s) for s in scores_all))
        if cr.n_pred and best_ious:
            cr.mean_iou = float(np.mean(best_ious))

        if n_gt == 0 or cr.n_pred == 0:
            result.per_class.append(cr)
            fn_total += n_gt
            fp_total += cr.n_pred
            if n_gt:
                # COCO rule: a class with ground truth counts toward the mean
                # even when nothing was predicted. Skipping it rewarded never
                # attempting a hard class.
                aps.append(0.0)
                ap50s.append(0.0)
                ap75s.append(0.0)
            continue

        scores = np.concatenate(scores_all)
        matched = np.concatenate(matched_all, axis=1)
        order = np.argsort(-scores)
        matched = matched[:, order]

        ap_per_thr = np.zeros(len(iou_thresholds))
        for ti in range(len(iou_thresholds)):
            tp = np.cumsum(matched[ti])
            fp = np.cumsum(~matched[ti])
            recall = tp / max(n_gt, 1)
            precision = tp / np.maximum(tp + fp, 1e-9)
            ap_per_thr[ti] = _interp_ap(recall, precision)
        cr.ap = float(ap_per_thr.mean())
        cr.ap50 = float(ap_per_thr[_nearest(iou_thresholds, 0.5)])
        cr.ap75 = float(ap_per_thr[_nearest(iou_thresholds, 0.75)])

        pi = _nearest(iou_thresholds, primary_iou)
        tp_c = int(matched[pi].sum())
        fp_c = int((~matched[pi]).sum())
        cr.precision = tp_c / max(tp_c + fp_c, 1)
        cr.recall = tp_c / max(n_gt, 1)
        tp_total += tp_c
        fp_total += fp_c
        fn_total += n_gt - tp_c

        aps.append(cr.ap)
        ap50s.append(cr.ap50)
        ap75s.append(cr.ap75)
        result.per_class.append(cr)

    result.map = float(np.mean(aps)) if aps else 0.0
    result.map50 = float(np.mean(ap50s)) if ap50s else 0.0
    result.map75 = float(np.mean(ap75s)) if ap75s else 0.0
    result.micro_precision = tp_total / max(tp_total + fp_total, 1)
    result.micro_recall = tp_total / max(tp_total + fn_total, 1)
    return result


def _interp_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated average precision (the COCO definition)."""
    if len(recall) == 0:
        return 0.0
    # make precision monotonically decreasing from the right
    p = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    idx = np.clip(idx, 0, len(p) - 1)
    vals = np.where(recall[-1] >= RECALL_POINTS, p[idx], 0.0)
    return float(vals.mean())


def _nearest(arr: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(arr - value)))


def _group(keys: np.ndarray, rows: np.ndarray) -> dict[int, np.ndarray]:
    out: dict[int, list[int]] = {}
    for k, r in zip(keys.tolist(), rows.tolist()):
        out.setdefault(int(k), []).append(int(r))
    return {k: np.array(v, dtype=np.int64) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Agreement and confusion
# ---------------------------------------------------------------------------


def confusion_matrix(
    pred: InstanceTable,
    gt: InstanceTable,
    taxonomy: Taxonomy | None = None,
    *,
    iou_thr: float = 0.5,
    kind: str = "box2d",
) -> tuple[np.ndarray, list[str]]:
    """Class confusion over matched pairs, with a trailing background row/col.

    The background entries are what matter for labeling: the last column counts
    ground truth nothing matched (misses a reviewer must draw by hand) and the
    last row counts predictions with no ground truth (boxes they must delete).
    """
    tax = taxonomy or default_taxonomy()
    n = len(tax)
    names = tax.names + ["(background)"]
    cm = np.zeros((n + 1, n + 1), dtype=np.int64)

    gt_frames = _group(gt.frame_idx, np.arange(len(gt)))
    pred_frames = _group(pred.frame_idx, np.arange(len(pred)))
    for f in sorted(set(gt_frames) | set(pred_frames)):
        rg = gt_frames.get(f, np.empty(0, np.int64))
        rp = pred_frames.get(f, np.empty(0, np.int64))
        if len(rp) == 0:
            for g in rg:
                cm[int(gt.class_id[g]), n] += 1
            continue
        if len(rg) == 0:
            for p in rp:
                cm[n, int(pred.class_id[p])] += 1
            continue
        order = rp[np.argsort(-pred.score[rp])]
        iou = _iou_matrix(pred, gt, order, rg, kind)
        taken = np.zeros(len(rg), dtype=bool)
        for pi, p in enumerate(order):
            cand = iou[pi].copy()
            cand[taken] = -1
            j = int(np.argmax(cand)) if cand.size else -1
            if j >= 0 and cand[j] >= iou_thr:
                taken[j] = True
                cm[int(gt.class_id[rg[j]]), int(pred.class_id[p])] += 1
            else:
                cm[n, int(pred.class_id[p])] += 1
        for j in np.flatnonzero(~taken):
            cm[int(gt.class_id[rg[j]]), n] += 1
    return cm, names


def format_confusion(cm: np.ndarray, names: list[str], top: int = 12) -> str:
    """Print the busiest rows of a confusion matrix."""
    totals = cm.sum(axis=1)
    keep = np.argsort(-totals)[:top]
    keep = np.sort(keep)
    head = "gt \\ pred".ljust(20) + "".join(f"{names[j][:8]:>9}" for j in keep)
    lines = [head]
    for i in keep:
        row = f"{names[i][:19]:<20}" + "".join(f"{cm[i, j]:>9}" for j in keep)
        lines.append(row)
    return "\n".join(lines)


def agreement(
    a: InstanceTable, b: InstanceTable, *, iou_thr: float = 0.5, kind: str = "box2d"
) -> dict[str, float]:
    """Symmetric overlap between two label sources.

    Used to compare two annotators, or a model against a human, when neither is
    designated as truth - which is the normal situation during a labeling pass.
    """
    a_frames = _group(a.frame_idx, np.arange(len(a)))
    b_frames = _group(b.frame_idx, np.arange(len(b)))
    matched = 0
    same_class = 0
    ious: list[float] = []
    for f in sorted(set(a_frames) | set(b_frames)):
        ra = a_frames.get(f, np.empty(0, np.int64))
        rb = b_frames.get(f, np.empty(0, np.int64))
        if len(ra) == 0 or len(rb) == 0:
            continue
        iou = _iou_matrix(a, b, ra, rb, kind)
        taken = np.zeros(len(rb), dtype=bool)
        for i in range(len(ra)):
            cand = iou[i].copy()
            cand[taken] = -1
            j = int(np.argmax(cand)) if cand.size else -1
            if j >= 0 and cand[j] >= iou_thr:
                taken[j] = True
                matched += 1
                ious.append(float(cand[j]))
                if a.class_id[ra[i]] == b.class_id[rb[j]]:
                    same_class += 1
    n_a, n_b = len(a), len(b)
    return {
        "matched": matched,
        "n_a": n_a,
        "n_b": n_b,
        "jaccard": matched / max(n_a + n_b - matched, 1),
        "class_agreement": same_class / max(matched, 1),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }
