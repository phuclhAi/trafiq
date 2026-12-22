"""Domain rules that catch label errors a metric cannot.

AP compares labels to other labels. These rules check a label against what is
physically and legally possible on a Vietnamese road, which catches whole
classes of error that no IoU threshold notices - a bus 40 cm wide, a vehicle
floating two metres above the tarmac, a motorbike labelled without its rider.

Two groups:

* **Guideline rules** encode the Day-2 annotation sheet directly: the four-class
  scope, box tightness, and the required attribute combinations. Running them
  over a student's CVAT export finds the same mistakes a lab coach would.
* **Domain rules** encode Vietnamese traffic: motorbikes dominate, riders and
  their motorbikes come in pairs, and dense overlap is normal rather than a
  sign of duplicate boxes.

Every rule returns row indices plus a message, so a violation is directly
actionable instead of being a number on a dashboard.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from trafiq.core.geometry import box_ioa, box_iou, xyxy_to_cxcywh
from trafiq.core.types import (
    FLAG_CLEAR,
    FLAG_INSIDE,
    FLAG_NEEDS_REVIEW,
    FLAG_OCCLUDED,
    FLAG_TRUNCATED,
    FLAG_UNCLEAR,
    Frame,
    InstanceTable,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy


@dataclass
class Violation:
    rule: str
    severity: str           # error | warning | info
    rows: np.ndarray
    message: str

    def __len__(self) -> int:
        return len(self.rows)


@dataclass
class RuleContext:
    table: InstanceTable
    taxonomy: Taxonomy
    frames: dict[int, Frame] = field(default_factory=dict)


Rule = Callable[[RuleContext], Violation | None]
_REGISTRY: dict[str, Rule] = {}


def rule(name: str) -> Callable[[Rule], Rule]:
    def deco(fn: Rule) -> Rule:
        _REGISTRY[name] = fn
        fn.rule_name = name  # type: ignore[attr-defined]
        return fn

    return deco


# ---------------------------------------------------------------------------
# Geometric sanity
# ---------------------------------------------------------------------------


@rule("degenerate_box")
def _degenerate_box(ctx: RuleContext) -> Violation | None:
    b = ctx.table.box
    bad = np.flatnonzero((b[:, 2] - b[:, 0] < 2) | (b[:, 3] - b[:, 1] < 2))
    if len(bad) == 0:
        return None
    return Violation("degenerate_box", "error", bad,
                     "box narrower than 2 px in one axis")


@rule("box_outside_image")
def _box_outside_image(ctx: RuleContext) -> Violation | None:
    bad: list[int] = []
    for fi, rows in ctx.table.frame_slices().items():
        f = ctx.frames.get(fi)
        if f is None or not f.width or not f.height:
            continue
        b = ctx.table.box[rows]
        out = (b[:, 0] < -1) | (b[:, 1] < -1) | (b[:, 2] > f.width + 1) | (b[:, 3] > f.height + 1)
        bad.extend(rows[out].tolist())
    if not bad:
        return None
    return Violation("box_outside_image", "error", np.array(bad),
                     "box extends beyond the image bounds")


@rule("implausible_aspect")
def _implausible_aspect(ctx: RuleContext) -> Violation | None:
    wh = xyxy_to_cxcywh(ctx.table.box)[:, 2:]
    ratio = wh[:, 0] / np.maximum(wh[:, 1], 1e-6)
    bad = np.flatnonzero((ratio > 12.0) | (ratio < 1.0 / 12.0))
    if len(bad) == 0:
        return None
    return Violation("implausible_aspect", "warning", bad,
                     "aspect ratio beyond 12:1 - usually a merged or split box")


@rule("box3d_below_ground")
def _box3d_below_ground(ctx: RuleContext) -> Violation | None:
    b3 = ctx.table.box3d
    have = ~np.isnan(b3[:, 0])
    if not have.any():
        return None
    z = b3[:, 2].astype(np.float64)
    # The road height depends on the sensor frame: 0 for a road-level origin,
    # about -1.73 m in KITTI's sensor-centred one. Take it from the boxes
    # themselves - the median bottom per frame, the global median for frames
    # with too few boxes to trust - so the rule holds in any frame.
    road = np.full(len(z), np.nanmedian(np.where(have, z, np.nan)))
    for _, rows in ctx.table.frame_slices().items():
        rows = rows[have[rows]]
        if len(rows) >= 3:
            road[rows] = np.median(z[rows])
    # a wheeled vehicle's bottom face sits on the road; +-0.4 m covers kerbs,
    # camber and calibration slop
    bad = np.flatnonzero(have & (np.abs(z - road) > 0.4))
    if len(bad) == 0:
        return None
    return Violation("box3d_below_ground", "warning", bad,
                     "3D box bottom is not near the road plane")


@rule("box3d_size_prior")
def _box3d_size_prior(ctx: RuleContext) -> Violation | None:
    b3 = ctx.table.box3d
    have = ~np.isnan(b3[:, 0])
    bad: list[int] = []
    for c in ctx.taxonomy:
        if not c.size_prior:
            continue
        sel = np.flatnonzero(have & (ctx.table.class_id == c.id))
        if len(sel) == 0:
            continue
        dims = np.maximum(b3[sel, 3:6], 0.05)
        prior = np.array(c.size_prior)
        # a factor of 2.5 in any dimension is not the same vehicle class
        ratio = np.maximum(dims / prior, prior / dims).max(axis=1)
        bad.extend(sel[ratio > 2.5].tolist())
    if not bad:
        return None
    return Violation("box3d_size_prior", "warning", np.array(bad),
                     "3D dimensions differ from the class prior by more than 2.5x")


# ---------------------------------------------------------------------------
# Guideline rules (Day-2 annotation sheet)
# ---------------------------------------------------------------------------


@rule("attribute_completeness")
def _attribute_completeness(ctx: RuleContext) -> Violation | None:
    """Every instance needs exactly one visibility and one boundary value.

    CVAT's defaults make it easy to leave these implicit; the guideline treats
    them as required, and YOLO export silently discards them, so an unset value
    is invisible until someone tries to use the data.
    """
    flags = ctx.table.flags
    vis = ((flags & FLAG_CLEAR) != 0).astype(int) + \
          ((flags & FLAG_OCCLUDED) != 0).astype(int) + \
          ((flags & FLAG_UNCLEAR) != 0).astype(int)
    bnd = ((flags & FLAG_INSIDE) != 0).astype(int) + \
          ((flags & FLAG_TRUNCATED) != 0).astype(int)
    bad = np.flatnonzero((vis != 1) | (bnd != 1))
    if len(bad) == 0:
        return None
    return Violation("attribute_completeness", "error", bad,
                     "missing or conflicting visibility/boundary attribute")


@rule("truncated_consistency")
def _truncated_consistency(ctx: RuleContext) -> Violation | None:
    """`truncated` must agree with whether the box actually touches an edge."""
    bad: list[int] = []
    for fi, rows in ctx.table.frame_slices().items():
        f = ctx.frames.get(fi)
        if f is None or not f.width or not f.height:
            continue
        b = ctx.table.box[rows]
        touching = (
            (b[:, 0] <= 2) | (b[:, 1] <= 2)
            | (b[:, 2] >= f.width - 2) | (b[:, 3] >= f.height - 2)
        )
        marked = (ctx.table.flags[rows] & FLAG_TRUNCATED) != 0
        bad.extend(rows[touching != marked].tolist())
    if not bad:
        return None
    return Violation("truncated_consistency", "warning", np.array(bad),
                     "truncated attribute disagrees with the box's contact with the image edge")


@rule("out_of_scope_class")
def _out_of_scope_class(ctx: RuleContext) -> Violation | None:
    """Classes outside the taxonomy's declared scope."""
    known = {c.id for c in ctx.taxonomy}
    bad = np.flatnonzero(~np.isin(ctx.table.class_id, list(known)))
    if len(bad) == 0:
        return None
    return Violation("out_of_scope_class", "error", bad,
                     "class id is not in the active taxonomy")


@rule("duplicate_box")
def _duplicate_box(ctx: RuleContext) -> Violation | None:
    """Two boxes of the same class at near-identical coordinates.

    The threshold is high (0.9) on purpose: in Vietnamese traffic genuine
    motorbike overlap of 0.6-0.7 is routine, so a lower bar would flag correct
    labels all day.
    """
    bad: list[int] = []
    for _, rows in ctx.table.image_slices().items():
        if len(rows) < 2:
            continue
        iou = box_iou(ctx.table.box[rows], ctx.table.box[rows])
        np.fill_diagonal(iou, 0.0)
        same = ctx.table.class_id[rows][:, None] == ctx.table.class_id[rows][None, :]
        pairs = np.argwhere((iou > 0.9) & same)
        for i, j in pairs:
            if i < j:
                bad.append(int(rows[j]))
    if not bad:
        return None
    return Violation("duplicate_box", "error", np.unique(bad),
                     "near-duplicate box of the same class in one frame")


@rule("contained_box")
def _contained_box(ctx: RuleContext) -> Violation | None:
    """A box almost entirely inside a larger box of the same class.

    Usually a wheel or window labelled as a second vehicle, or a trailer split
    off from its tractor unit.
    """
    bad: list[int] = []
    for _, rows in ctx.table.image_slices().items():
        if len(rows) < 2:
            continue
        boxes = ctx.table.box[rows]
        ioa = box_ioa(boxes, boxes)
        np.fill_diagonal(ioa, 0.0)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        same = ctx.table.class_id[rows][:, None] == ctx.table.class_id[rows][None, :]
        for i, j in np.argwhere((ioa > 0.92) & same):
            if areas[i] < areas[j] * 0.5:
                bad.append(int(rows[i]))
    if not bad:
        return None
    return Violation("contained_box", "warning", np.unique(bad),
                     "small box fully contained in a larger box of the same class")


# ---------------------------------------------------------------------------
# Vietnam-specific domain rules
# ---------------------------------------------------------------------------


@rule("rider_without_vehicle")
def _rider_without_vehicle(ctx: RuleContext) -> Violation | None:
    """A motorbike rider with no motorbike underneath them.

    In these scenes a standing person and a person on a moving motorbike are
    different labels with different downstream meaning, and the pair is the
    easiest way to check that an annotator made the distinction on purpose.
    """
    tax = ctx.taxonomy
    if "motorbike_rider" not in tax or "motorbike" not in tax:
        return None
    rider_id = tax["motorbike_rider"].id
    vehicle_ids = [tax[n].id for n in ("motorbike", "bicycle", "cyclo", "xe_ba_gac") if n in tax]
    bad: list[int] = []
    for _, rows in ctx.table.image_slices().items():
        riders = rows[ctx.table.class_id[rows] == rider_id]
        vehicles = rows[np.isin(ctx.table.class_id[rows], vehicle_ids)]
        if len(riders) == 0:
            continue
        if len(vehicles) == 0:
            bad.extend(riders.tolist())
            continue
        iou = box_iou(ctx.table.box[riders], ctx.table.box[vehicles])
        bad.extend(riders[iou.max(axis=1) < 0.05].tolist())
    if not bad:
        return None
    return Violation("rider_without_vehicle", "warning", np.array(bad),
                     "motorbike_rider with no overlapping two-wheeler")


@rule("motorbike_share")
def _motorbike_share(ctx: RuleContext) -> Violation | None:
    """Flag frames where motorbikes are implausibly rare.

    On a Vietnamese arterial road motorbikes are the majority of vehicles. A
    frame with many vehicles and almost no motorbikes usually means a detector
    trained on Western data classified them all as bicycles or missed them - a
    systematic failure that per-instance checks never surface.
    """
    tax = ctx.taxonomy
    if "motorbike" not in tax:
        return None
    mb = tax["motorbike"].id
    vehicle_ids = [c.id for c in tax if c.group == "vehicle"]
    # A dataset with no two-wheelers anywhere is scope-limited by its guideline
    # (the Day-2 sheet excludes them outright), not a detector failing on them.
    two_wheelers = [tax[n].id for n in ("motorbike", "bicycle", "cyclo", "xe_ba_gac",
                                        "motorbike_rider") if n in tax]
    if not np.isin(ctx.table.class_id, two_wheelers).any():
        return None
    bad: list[int] = []
    for _, rows in ctx.table.frame_slices().items():
        veh = rows[np.isin(ctx.table.class_id[rows], vehicle_ids)]
        if len(veh) < 10:
            continue
        share = float((ctx.table.class_id[veh] == mb).mean())
        if share < 0.1:
            bad.extend(veh.tolist())
    if not bad:
        return None
    return Violation("motorbike_share", "info", np.array(bad),
                     "busy frame with under 10% motorbikes - check for a systematic class error")


@rule("oversized_for_distance")
def _oversized_for_distance(ctx: RuleContext) -> Violation | None:
    """A 3D box whose projected size disagrees with its 2D box.

    Catches lift errors where the frustum grabbed the wrong depth cluster: the
    2D box says the object is small and far, the 3D box says it is next to the
    sensor.
    """
    b3 = ctx.table.box3d
    have = ~np.isnan(b3[:, 0])
    if not have.any():
        return None
    bad: list[int] = []
    for fi, rows in ctx.table.frame_slices().items():
        f = ctx.frames.get(fi)
        if f is None or f.calib is None or not f.height:
            continue
        sel = rows[have[rows]]
        if len(sel) == 0:
            continue
        fy = float(f.calib.K[1, 1])
        depth = np.maximum(b3[sel, 0], 0.5)          # X forward in the LiDAR frame
        expected_h = fy * b3[sel, 5] / depth
        actual_h = ctx.table.box[sel, 3] - ctx.table.box[sel, 1]
        ratio = np.maximum(expected_h / np.maximum(actual_h, 1.0),
                           actual_h / np.maximum(expected_h, 1.0))
        bad.extend(sel[ratio > 2.5].tolist())
    if not bad:
        return None
    return Violation("oversized_for_distance", "warning", np.array(bad),
                     "3D box height disagrees with the 2D box by more than 2.5x")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def check(
    table: InstanceTable,
    frames: list[Frame] | None = None,
    taxonomy: Taxonomy | None = None,
    *,
    only: list[str] | None = None,
    skip: list[str] | None = None,
    flag_rows: bool = True,
) -> list[Violation]:
    """Run the rule set. Returns violations, worst severity first."""
    ctx = RuleContext(
        table=table,
        taxonomy=taxonomy or default_taxonomy(),
        frames={f.index: f for f in (frames or [])},
    )
    names = list(_REGISTRY)
    if only:
        names = [n for n in names if n in only]
    if skip:
        names = [n for n in names if n not in skip]

    out: list[Violation] = []
    for name in names:
        v = _REGISTRY[name](ctx)
        if v is not None and len(v):
            out.append(v)
            if flag_rows and v.severity in ("error", "warning"):
                table.add_flags(v.rows, FLAG_NEEDS_REVIEW)
    rank = {"error": 0, "warning": 1, "info": 2}
    out.sort(key=lambda v: (rank.get(v.severity, 3), -len(v)))
    return out


def format_violations(violations: list[Violation], total: int) -> str:
    if not violations:
        return "no rule violations"
    lines = [f"{len(violations)} rule(s) triggered over {total} instances:"]
    for v in violations:
        lines.append(f"  [{v.severity:<7}] {v.rule:<24} {len(v):>6} rows  {v.message}")
    return "\n".join(lines)


def available_rules() -> list[str]:
    return sorted(_REGISTRY)
