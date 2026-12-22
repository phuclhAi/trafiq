"""Pipeline stages: the units a labeling job is assembled from.

Each stage reads and writes `FrameContext` and nothing else, so they compose in
any order the data supports and each one is timed independently. `build_pipeline`
assembles the standard orders; a config file can name any subset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from trafiq.core import rle
from trafiq.core.geometry import (
    batched_nms,
    clip_boxes,
    nms,
    soft_nms,
    touches_border,
    weighted_box_fusion,
)
from trafiq.core.types import (
    FLAG_AUTO,
    FLAG_CAMERA,
    FLAG_CLEAR,
    FLAG_HEADING_SHAPE,
    FLAG_INSIDE,
    FLAG_OCCLUDED,
    FLAG_TRUNCATED,
    InstanceTable,
)
from trafiq.engine.pipeline import FrameContext, Pipeline
from trafiq.labeling.lift import assign_views, lift_2d_to_3d, lift_3d_to_2d
from trafiq.labeling.pointcloud import ClusterConfig
from trafiq.taxonomy import Taxonomy, default_taxonomy

# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


class Detect2DStage:
    """Run a 2D detector and append its output to the frame's table."""

    def __init__(self, detector, source_id: int = 0, name: str = "detect2d",
                 min_score: float = 0.0, taxonomy: Taxonomy | None = None) -> None:
        self.detector = detector
        self.source_id = source_id
        self.name = name
        self.min_score = min_score
        self.tax = taxonomy or default_taxonomy()

    def __call__(self, ctx: FrameContext) -> None:
        views = [(cid, v, img) for cid, v, img in ctx.views() if img is not None]
        if not views:
            return
        # one call for every camera of the frame, so a batching backend can
        # run the whole rig as a batch
        dets = self.detector.detect([img for _, _, img in views])
        for (cid, v, _), det in zip(views, dets):
            # panoptic stuff (road, sky, ...) is a region layer, not instances:
            # it must never meet NMS, fusion or tracking
            for class_id, mask, score in det.stuff:
                ctx.scratch.setdefault("stuff", []).append((cid, class_id, mask, score))
            if len(det) == 0:
                continue
            det = det.filter(det.scores >= self.min_score)
            if len(det) == 0:
                continue
            boxes = clip_boxes(det.boxes, v.width, v.height)
            masks = det.masks if det.masks else [None] * len(det)
            new = ctx.table.extend_arrays(
                frame_idx=ctx.frame.index,
                class_id=det.class_ids,
                box=boxes,
                score=det.scores,
                flags=FLAG_AUTO | FLAG_CAMERA,
                source_id=self.source_id,
                masks=list(masks),
            )
            ctx.table.camera_id[new] = cid


class Detect3DStage:
    """Run a 3D detector on the point cloud."""

    def __init__(self, detector, source_id: int = 0, name: str = "detect3d",
                 project_to_2d: bool = True) -> None:
        self.detector = detector
        self.source_id = source_id
        self.name = name
        self.project_to_2d = project_to_2d

    def __call__(self, ctx: FrameContext) -> None:
        if ctx.points is None or len(ctx.points) == 0:
            return
        det = self.detector.detect3d(ctx.points)
        if len(det) == 0:
            return
        start = len(ctx.table)
        # Class ambiguity, not detection confidence, is what a reviewer has to
        # resolve on a geometric proposal - the box is usually right and the
        # name is the guess.
        class_conf = det.class_scores if det.class_scores is not None else det.scores
        for i in range(len(det)):
            ctx.table.append(
                frame_idx=ctx.frame.index,
                class_id=int(det.class_ids[i]),
                box=np.zeros(4, dtype=np.float32),
                score=float(det.scores[i]),
                box3d=det.boxes3d[i],
                flags=FLAG_AUTO,
                source_id=self.source_id,
                uncertainty=float(1.0 - class_conf[i]),
                class_score=float(det.class_scores[i]) if det.class_scores is not None else float("nan"),
            )
        rows = np.arange(start, len(ctx.table), dtype=np.int64)
        if det.front_hints is not None:
            ctx.table.add_flags(rows[det.front_hints > 0], FLAG_HEADING_SHAPE)
        visible = det.visible_boxes3d if det.visible_boxes3d is not None else det.boxes3d
        # the measured extent of each new row, for stages that project it
        # into other cameras (fusion on a surround rig)
        ctx.scratch["visible_box3d"] = (rows, np.asarray(visible, dtype=np.float64))
        if not self.project_to_2d:
            return
        if ctx.frame.cameras:
            assign_views(ctx.table, rows, ctx.views(), visible)
        elif ctx.calib is not None and ctx.width and ctx.height:
            lift_3d_to_2d(ctx.table, ctx.calib, ctx.width, ctx.height, rows=rows,
                          source_boxes3d=det.visible_boxes3d)


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------


class SegmentStage:
    """Prompt a segmenter with the boxes already in the table."""

    name = "segment"

    def __init__(self, segmenter, only_missing: bool = True, batch: int = 32,
                 crop_to_box: bool = True) -> None:
        self.segmenter = segmenter
        self.only_missing = only_missing
        self.batch = batch
        self.crop_to_box = crop_to_box

    def __call__(self, ctx: FrameContext) -> None:
        if ctx.image is None or len(ctx.table) == 0:
            return
        rows = np.arange(len(ctx.table))
        if self.only_missing:
            rows = rows[[ctx.table.masks[r] is None for r in rows]]
        if len(rows) == 0:
            return
        boxes = ctx.table.box[rows]
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        rows, boxes = rows[valid], boxes[valid]
        for i in range(0, len(rows), self.batch):
            chunk_rows = rows[i : i + self.batch]
            chunk_boxes = boxes[i : i + self.batch]
            masks = self.segmenter.segment(ctx.image, chunk_boxes)
            for r, b, m in zip(chunk_rows, chunk_boxes, masks):
                if m is None:
                    continue
                if self.crop_to_box:
                    # a mask that leaks outside its prompt is nearly always
                    # wrong, and it is cheap to clip
                    m = rle.crop_to_box(m, b)
                ctx.table.set_mask(int(r), m)


class MaskToBoxStage:
    """Tighten each box onto its mask.

    A segmentation mask is a better box than the detector's own output: the
    detector predicts an amodal-ish rectangle, while the mask is where the
    object's pixels actually are. This is the cheapest box-quality improvement
    in the whole pipeline when masks exist.
    """

    name = "mask_to_box"

    def __init__(self, min_area: int = 16) -> None:
        self.min_area = min_area

    def __call__(self, ctx: FrameContext) -> None:
        for r in range(len(ctx.table)):
            m = ctx.table.masks[r]
            if m is None:
                continue
            if rle.area(m) < self.min_area:
                continue
            box = rle.bbox(m)
            if box[2] > box[0] and box[3] > box[1]:
                ctx.table.box[r] = box


# ---------------------------------------------------------------------------
# Fusion and filtering
# ---------------------------------------------------------------------------


class NmsStage:
    """Deduplicate detections within a frame."""

    name = "nms"

    def __init__(self, iou: float = 0.6, method: str = "soft", class_aware: bool = True) -> None:
        self.iou = iou
        self.method = method
        self.class_aware = class_aware

    def __call__(self, ctx: FrameContext) -> None:
        t = ctx.table
        if len(t) < 2:
            return
        if self.method not in ("hard", "soft"):
            raise ValueError(f"unknown nms method {self.method!r}")
        # boxes only compete with boxes of the same camera image
        kept, scores = [], []
        for cid in np.unique(t.camera_id):
            rows = np.flatnonzero(t.camera_id == cid)
            if self.method == "hard":
                k = (
                    batched_nms(t.box[rows], t.score[rows], t.class_id[rows], self.iou)
                    if self.class_aware
                    else nms(t.box[rows], t.score[rows], self.iou)
                )
                kept.append(rows[k])
                scores.append(t.score[rows[k]])
            else:
                # Soft-NMS keeps genuinely overlapping motorbikes that hard NMS
                # deletes; the decayed score then feeds uncertainty scoring.
                k, sc = soft_nms(t.box[rows], t.score[rows], iou_thr=self.iou)
                kept.append(rows[k])
                scores.append(sc)
        keep = np.concatenate(kept)
        new_scores = np.concatenate(scores)
        order = np.argsort(keep)
        out = t.take(keep[order])
        out.score[:] = new_scores[order]
        ctx.table = out


class FuseStage:
    """Weighted Boxes Fusion across multiple detector sources."""

    name = "fuse"

    def __init__(self, iou: float = 0.55, n_sources: int = 2, keep_masks: bool = True,
                 out_source: int = 0) -> None:
        self.iou = iou
        self.n_sources = n_sources
        self.keep_masks = keep_masks
        # fused boxes act as one camera detector downstream
        self.out_source = out_source

    def __call__(self, ctx: FrameContext) -> None:
        t = ctx.table
        if len(t) == 0:
            return
        parts = []
        # boxes only fuse with boxes of the same camera image
        for (_, cid), rows in t.image_slices().items():
            sub = t.take(rows)
            boxes, scores, cls, agree = weighted_box_fusion(
                sub.box, sub.score, sub.class_id, sub.source_id, iou_thr=self.iou,
                n_sources=self.n_sources,
            )
            out = InstanceTable(capacity=len(boxes) + 8)
            new = out.extend_arrays(
                frame_idx=ctx.frame.index,
                class_id=cls,
                box=boxes,
                score=scores,
                flags=FLAG_AUTO | FLAG_CAMERA,
                source_id=self.out_source,
            )
            out.camera_id[new] = cid
            # a box only one source voted for is the classic false positive
            out.col("uncertainty")[:] = 1.0 - (agree.astype(np.float32) / max(self.n_sources, 1))
            if self.keep_masks:
                _transfer_masks(sub, out)
            parts.append(out)
        ctx.table = InstanceTable.concat_many(parts)


def _transfer_masks(src: InstanceTable, dst: InstanceTable, iou_thr: float = 0.5) -> None:
    """Carry masks across a fusion step by best-overlap matching."""
    from trafiq.core.geometry import box_iou

    have = [i for i in range(len(src)) if src.masks[i] is not None]
    if not have or len(dst) == 0:
        return
    iou = box_iou(dst.box, src.box[have])
    for d in range(len(dst)):
        j = int(np.argmax(iou[d]))
        if iou[d, j] >= iou_thr:
            dst.set_mask(d, src.masks[have[j]])


class FilterStage:
    """Drop instances that cannot be valid labels."""

    name = "filter"

    def __init__(self, taxonomy: Taxonomy | None = None, min_score: float = 0.05,
                 use_class_min_area: bool = True, max_per_frame: int = 400,
                 keep_3d_only: bool = True) -> None:
        self.tax = taxonomy or default_taxonomy()
        self.min_score = min_score
        self.use_class_min_area = use_class_min_area
        self.max_per_frame = max_per_frame
        # a 3D box no camera sees is still a 3D label; drop it only when the
        # ground truth to match covers the camera view alone (KITTI)
        self.keep_3d_only = keep_3d_only

    def __call__(self, ctx: FrameContext) -> None:
        t = ctx.table
        if len(t) == 0:
            return
        box = t.box
        w = box[:, 2] - box[:, 0]
        h = box[:, 3] - box[:, 1]
        has2d = (w > 1) & (h > 1)
        keep = has2d & (t.score >= self.min_score)
        if self.use_class_min_area:
            area = w * h
            min_area = np.full(len(t), 16.0, dtype=np.float32)
            for c in self.tax:
                min_area[t.class_id == c.id] = c.min_area
            keep &= area >= min_area
        if self.keep_3d_only:
            keep |= ~has2d & ~np.isnan(t.box3d[:, 0]) & (t.score >= self.min_score)
        rows = np.flatnonzero(keep)
        if len(rows) > self.max_per_frame:
            rows = rows[np.argsort(-t.score[rows])[: self.max_per_frame]]
            rows = np.sort(rows)
        ctx.table = t.take(rows)


class AttributeStage:
    """Fill the guideline attributes that can be derived geometrically.

    `truncated` is exact - it is a property of the box and the image bounds.
    `occluded` is inferred from overlap with a nearer instance, which is a
    heuristic and is why it is still worth a reviewer's glance.
    """

    name = "attributes"

    def __init__(self, occlusion_ioa: float = 0.35) -> None:
        self.occlusion_ioa = occlusion_ioa

    def __call__(self, ctx: FrameContext) -> None:
        from trafiq.core.geometry import box_ioa

        t = ctx.table
        n = len(t)
        if n == 0:
            return
        sizes = {cid: (v.width, v.height) for cid, v, _ in ctx.views()}
        # truncation and occlusion are properties of one image: group by camera
        for (_, cid), rows in t.image_slices().items():
            w, h = sizes.get(cid, (ctx.width, ctx.height))
            trunc = touches_border(t.box[rows], w, h)
            t.add_flags(rows[trunc], FLAG_TRUNCATED)
            t.add_flags(rows[~trunc], FLAG_INSIDE)
            if len(rows) > 1:
                b = t.box[rows]
                ioa = box_ioa(b, b)
                np.fill_diagonal(ioa, 0.0)
                areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                # only a *larger* neighbour can occlude; equal-size overlap in
                # dense traffic is side-by-side riders, not occlusion
                bigger = areas[None, :] > areas[:, None] * 1.2
                occluded = (ioa * bigger).max(axis=1) >= self.occlusion_ioa
                t.add_flags(rows[occluded], FLAG_OCCLUDED)
                t.add_flags(rows[~occluded], FLAG_CLEAR)
            else:
                t.add_flags(rows, FLAG_CLEAR)


# ---------------------------------------------------------------------------
# Cross-modal
# ---------------------------------------------------------------------------


class Lift2Dto3DStage:
    name = "lift_2d_to_3d"

    def __init__(self, cfg: ClusterConfig | None = None, taxonomy: Taxonomy | None = None,
                 min_points: int = 8, use_mask: bool = True, ground_fallback: bool = False) -> None:
        self.cfg = cfg or ClusterConfig()
        self.tax = taxonomy or default_taxonomy()
        self.min_points = min_points
        self.use_mask = use_mask
        # rows the frustum could not lift (too few returns) are placed on the
        # ground plane from their 2D box (see lift.place_on_ground)
        self.ground_fallback = ground_fallback

    def __call__(self, ctx: FrameContext) -> None:
        if ctx.points is None or ctx.calib is None or len(ctx.table) == 0:
            return
        # rows a 3D detector already measured keep their box
        rows = np.flatnonzero(np.isnan(ctx.table.box3d[:, 0]))
        views = ctx.views()
        if len(views) <= 1:
            lift_2d_to_3d(
                ctx.table, ctx.points, ctx.calib, ctx.width, ctx.height,
                rows=rows, taxonomy=self.tax, cfg=self.cfg, min_points=self.min_points,
                use_mask=self.use_mask,
            )
            self._ground(ctx, views)
            return
        for cid, v, _ in views:
            sel = rows[ctx.table.camera_id[rows] == cid]
            if len(sel) and v.calib is not None:
                # each box is lifted through the frustum of the camera it is in
                lift_2d_to_3d(
                    ctx.table, ctx.points, v.calib, v.width, v.height,
                    rows=sel, taxonomy=self.tax, cfg=self.cfg, min_points=self.min_points,
                    use_mask=self.use_mask,
                )
        self._ground(ctx, views)

    def _ground(self, ctx: FrameContext, views) -> None:
        if not self.ground_fallback:
            return
        from trafiq.labeling.lift import place_on_ground

        t = ctx.table
        left = np.flatnonzero(np.isnan(t.box3d[:, 0]) & ((t.flags & FLAG_CAMERA) != 0)
                              & (t.box[:, 2] > t.box[:, 0]))
        place_on_ground(t, left, ctx.points, views, taxonomy=self.tax)


_TWO_WHEELERS = ("motorbike", "motorbike_rider", "bicycle", "cyclo")


class CameraLidarFusionStage:
    """Late fusion: camera detections confirm and name LiDAR proposals.

    Each modality covers the other's blind spot. LiDAR clustering finds every
    solid thing but cannot tell a kiosk from a van; a camera detector names
    road users but has no depth and misses what it cannot see clearly. So:

    * a LiDAR proposal whose visible 2D box matches a camera detection is
      *confirmed* - it takes the camera's class and a combined score;
    * an unmatched LiDAR proposal is kept with its score scaled by
      `unconfirmed_weight`, so it ranks below confirmed objects without being
      deleted (a car the camera missed is still a car);
    * an unmatched camera detection stays, to be frustum-lifted into 3D by the
      next stage - that recovers objects the clusterer fused or dropped;
    * a matched camera detection is dropped, its information now carried by
      the LiDAR row.
    """

    name = "fuse_camera_lidar"

    def __init__(self, camera_source: int = 0, lidar_source: int = 1, iou: float = 0.3,
                 unconfirmed_weight: float = 0.3, split_ioa: float = 0.6,
                 split_iou: float = 0.5, confirm_score: str = "combine",
                 unseen_weight: float = 1.0, unseen_min_area: float = 900.0,
                 class_margin: float | None = 9.0, axis_margin: float = 0.1,
                 cfg: ClusterConfig | None = None, taxonomy: Taxonomy | None = None) -> None:
        self.camera_source = camera_source
        self.lidar_source = lidar_source
        self.iou = iou
        self.unconfirmed_weight = unconfirmed_weight
        # crowd splitting: a detection counts as inside a cluster above
        # split_ioa; the cluster is a merge if no single detection reaches
        # split_iou with it
        self.split_ioa = split_ioa
        self.split_iou = split_iou
        # score of a confirmed row: "combine" = noisy-OR of LiDAR and camera,
        # "camera" = the camera detection's own score
        if confirm_score not in ("combine", "camera"):
            raise ValueError(f"confirm_score must be combine or camera, got {confirm_score!r}")
        self.confirm_score = confirm_score
        # negative evidence: an unconfirmed cluster that projects clearly into
        # a camera (at least unseen_min_area px, no detection overlapping it)
        # was in view and still not detected - scale its score again
        self.unseen_weight = unseen_weight
        self.unseen_min_area = unseen_min_area
        # with a cluster config, a confirmed box is refitted to the camera's
        # class from the measured extent (sizes follow the class that won)
        self.cfg = cfg
        # a pair is only confirmed when the camera's class can explain the
        # cluster's measured extent: its partial-view size cost may exceed the
        # best class's by at most class_margin (-2 log-likelihood units; 9 is
        # three sigma). A 0.7 m wide cluster is not a car, whatever box it
        # overlaps in the image. None disables the check.
        self.class_margin = class_margin
        # the refit's heading axis follows the size model unless the other
        # axis projects onto the camera box better by more than axis_margin IoU
        self.axis_margin = axis_margin
        self.tax = taxonomy or default_taxonomy()

    def __call__(self, ctx: FrameContext) -> None:
        from trafiq.core.geometry import box_ioa, box_iou
        from trafiq.labeling.lift import boxes3d_to_boxes2d

        t = ctx.table
        cam = np.flatnonzero(t.source_id == self.camera_source)
        lid = np.flatnonzero(t.source_id == self.lidar_source)
        if len(lid) == 0:
            return
        views = ctx.views()
        by_cam = {cid: v for cid, v, _ in views}
        vis = ctx.scratch.get("visible_box3d")
        # (iou, lidar position, camera row, camera id, box in that camera)
        pairs: list[tuple[float, int, int, int, np.ndarray | None]] = []
        if len(views) > 1 and vis is not None:
            # surround rig: an object may sit in two cameras' overlap, so test
            # every LiDAR row against the detections of every camera
            pos = {int(r): i for i, r in enumerate(vis[0])}
            lid = np.array([r for r in lid if int(r) in pos], dtype=np.int64)
            measured = vis[1][[pos[int(r)] for r in lid]] if len(lid) else np.zeros((0, 7))
            in_view = np.zeros(len(lid), dtype=bool)
            for cid, v, _ in views:
                if len(lid) == 0 or v.calib is None:
                    continue
                crow = cam[t.camera_id[cam] == cid]
                b2, valid = boxes3d_to_boxes2d(measured, v.calib, v.width, v.height)
                area = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
                touched = np.zeros(len(lid), dtype=bool)
                if len(crow):
                    iou = box_iou(b2, t.box[crow])
                    iou[~valid] = 0.0
                    touched = (iou > 0.05).any(axis=1) | (box_ioa(b2, t.box[crow]) > 0.3).any(axis=1)
                    for i, j in zip(*np.nonzero(iou >= self.iou)):
                        pairs.append((float(iou[i, j]), int(i), int(crow[j]), cid, b2[i]))
                in_view |= valid & (area >= self.unseen_min_area) & ~touched
        else:
            # rows without a 2D box cannot match, but stay in `lid` so the
            # unconfirmed down-weighting reaches them too
            seen = (t.box[lid, 2] > t.box[lid, 0]) & (t.box[lid, 3] > t.box[lid, 1])
            area = (t.box[lid, 2] - t.box[lid, 0]) * (t.box[lid, 3] - t.box[lid, 1])
            touched = np.zeros(len(lid), dtype=bool)
            if len(cam) and seen.any():
                iou = box_iou(t.box[lid], t.box[cam])
                iou[~seen] = 0.0
                touched = (iou > 0.05).any(axis=1) | (box_ioa(t.box[lid], t.box[cam]) > 0.3).any(axis=1)
                for i, j in zip(*np.nonzero(iou >= self.iou)):
                    pairs.append((float(iou[i, j]), int(i), int(cam[j]),
                                  int(t.camera_id[cam[j]]), None))
            in_view = seen & (area >= self.unseen_min_area) & ~touched
        if len(lid) == 0:
            return
        drop = np.zeros(len(t), dtype=bool)
        merged = self._merged_clusters(t, lid, cam, views, vis)
        drop[lid[merged]] = True
        matched_lid = merged.copy()
        # greedy one-to-one, strongest overlaps first
        for _, i, c, cid, _box in sorted(pairs, key=lambda p: -p[0]):
            if matched_lid[i] or drop[c]:
                continue
            r = lid[i]
            cam_class = int(t.class_id[c])
            if self._rides(ctx, int(r), cam_class):
                # a person on top of a two-wheeler-long cluster rides it
                cam_class = self.tax["motorbike_rider"].id
            if not self._fits(ctx, int(r), cam_class):
                # the detection is of something this cluster cannot be (a car
                # box behind a cyclist); leave both free for a better partner
                continue
            matched_lid[i] = True
            drop[c] = True
            if self.cfg is not None:
                self._refit(ctx, t, int(r), cam_class, by_cam.get(cid), t.box[c])
            t.class_id[r] = cam_class
            t.class_score[r] = t.score[c]
            if self.confirm_score == "combine":
                t.score[r] = 1.0 - (1.0 - t.score[r]) * (1.0 - t.score[c])
            else:
                t.score[r] = t.score[c]
            t.uncertainty[r] = 1.0 - t.score[c]
            # 2D label: the camera's own box and mask, drawn on the object's
            # pixels, not the looser projection of the LiDAR box
            t.box[r] = t.box[c]
            t.camera_id[r] = t.camera_id[c]
            if t.masks[c] is not None:
                t.set_mask(int(r), t.masks[c])
            t.add_flags(np.array([r]), FLAG_CAMERA)
        t.score[lid[~matched_lid]] *= self.unconfirmed_weight
        unseen = ~matched_lid & in_view
        t.score[lid[unseen]] *= self.unseen_weight
        if drop.any():
            ctx.table = t.take(np.flatnonzero(~drop))

    @staticmethod
    def _observed(ctx, r: int) -> np.ndarray | None:
        """Row r's box as fitted to its returns, before any size prior."""
        vis = ctx.scratch.get("visible_box3d")
        if vis is None:
            return None
        pos = np.flatnonzero(vis[0] == r)
        return np.asarray(vis[1][pos[0]], dtype=np.float64) if len(pos) else None

    def _fits(self, ctx, r: int, cam_class: int) -> bool:
        """Can a `cam_class` object explain the extent LiDAR measured for row r?"""
        from trafiq.labeling.pointcloud import size_costs

        if self.class_margin is None or self.cfg is None:
            return True
        observed = self._observed(ctx, r)
        if observed is None:
            return True
        ids, cost, _ = size_costs(
            observed, self.tax, sensor_origin=self.cfg.sensor_origin,
            vertical_res_deg=self.cfg.elevation_res_deg, min_dim=self.cfg.min_box_dim,
            prior_weight=0.0)
        hit = ids == cam_class
        if not hit.any():
            return True  # no size prior to test against
        return float(cost[hit][0] - cost.min()) <= self.class_margin

    def _rides(self, ctx, r: int, cam_class: int) -> bool:
        """Is a camera 'pedestrian' over LiDAR row r really someone riding?

        From behind, a detector sees the rider and misses the thin bicycle
        under them; the LiDAR cluster still has the bicycle's length. A person
        on foot covers well under a metre of ground, so a pedestrian over a
        narrow cluster at least 1.2 m long, which the size classifier already
        took for a two-wheeler, is a rider. (People walking side by side make
        long clusters too, but wide ones.)
        """
        walker, rider = self.tax.get("pedestrian"), self.tax.get("motorbike_rider")
        if walker is None or rider is None or cam_class != walker.id:
            return False
        lidar = self.tax.get(int(ctx.table.class_id[r]))
        if lidar is None or lidar.name not in _TWO_WHEELERS:
            return False
        observed = self._observed(ctx, r)
        if observed is None:
            return False
        long_side, short_side = sorted((float(observed[3]), float(observed[4])), reverse=True)
        return long_side >= 1.2 and short_side <= 1.0

    def _refit(self, ctx, t, r: int, class_id: int, view=None, cam_box=None) -> None:
        """Rebuild row r's 3D box for `class_id` from the extent LiDAR measured.

        The proposal was completed to the size prior of the class the LiDAR
        classifier guessed, with growth capped in case the guess was wrong.
        Once a camera names the object, that prior (a motorbike-sized box
        around a car) and that cap (a car seen from behind, 0.9 m deep, grown
        to 2.25 m) are the largest size errors left, so the box is regrown to
        the camera class without a cap.

        Which footprint side is the length is the other open question: a
        sparse or end-on cluster fits about as well either way. The camera
        settles it - a car seen side-on is wide in the image, seen from behind
        it is narrow - so both readings are projected into the camera that
        confirmed the row, and the one that lands on the detection wins when
        it does so clearly better.
        """
        from trafiq.labeling.pointcloud import (
            classify_partial_box,
            refine_box_with_prior,
            roof_front_hint,
            swap_box_axes,
        )

        observed = self._observed(ctx, r)
        if observed is None:
            return
        cfg = self.cfg
        old_yaw = float(t.box3d[r, 6])
        cid, _, swapped = classify_partial_box(
            observed, self.tax, class_id=class_id, sensor_origin=cfg.sensor_origin,
            vertical_res_deg=cfg.elevation_res_deg, min_dim=cfg.min_box_dim)
        if cid < 0 or self.tax.get(cid) is None or self.tax[cid].size_prior is None:
            return
        def grown(swap: bool) -> np.ndarray:
            b = swap_box_axes(observed) if swap else observed
            return refine_box_with_prior(b, cid, self.tax, sensor_origin=cfg.sensor_origin,
                                         min_dim=cfg.min_box_dim, max_growth=np.inf)

        box = grown(swapped)
        if view is not None and view.calib is not None and cam_box is not None:
            from trafiq.core.geometry import box_iou
            from trafiq.labeling.lift import boxes3d_to_boxes2d

            other = grown(not swapped)
            b2, valid = boxes3d_to_boxes2d(np.stack([box, other]), view.calib, view.width, view.height)
            if valid.all():
                iou = box_iou(b2, np.asarray(cam_box, dtype=np.float64)[None])[:, 0]
                if iou[1] > iou[0] + self.axis_margin:
                    box = other
        flags = int(t.flags[r]) & ~FLAG_HEADING_SHAPE
        if self.tax[cid].name in ("car", "taxi") and ctx.points is not None:
            hint = roof_front_hint(ctx.points, box)
            if hint:
                if hint < 0:
                    box[6] = (box[6] + 2 * np.pi) % (2 * np.pi) - np.pi  # turn around
                flags |= FLAG_HEADING_SHAPE
        elif np.cos(box[6] - old_yaw) < 0:
            # keep whatever direction the row already had along the same axis
            box[6] = (box[6] + 2 * np.pi) % (2 * np.pi) - np.pi
        t.box3d[r] = box
        t.flags[r] = flags

    def _merged_clusters(self, t, lid, cam, views, vis) -> np.ndarray:
        """LiDAR rows that are several camera objects fused into one cluster.

        People standing together, or two parked cars nose to tail, come out of
        the clusterer as one blob. When two or more camera detections sit
        mostly inside one cluster's image box and none of them explains the
        box alone, the cluster is dropped: each detection is then lifted
        through its own frustum and gets its own 3D box.
        """
        from trafiq.core.geometry import box_ioa, box_iou
        from trafiq.labeling.lift import boxes3d_to_boxes2d

        merged = np.zeros(len(lid), dtype=bool)
        if len(cam) < 2 or len(lid) == 0:
            return merged
        groups = []
        if len(views) > 1 and vis is not None:
            pos = {int(r): i for i, r in enumerate(vis[0])}
            measured = vis[1][[pos[int(r)] for r in lid]]
            for cid, v, _ in views:
                crow = cam[t.camera_id[cam] == cid]
                if len(crow) >= 2 and v.calib is not None:
                    b2, valid = boxes3d_to_boxes2d(measured, v.calib, v.width, v.height)
                    groups.append((b2, valid, crow))
        else:
            valid = (t.box[lid, 2] > t.box[lid, 0]) & (t.box[lid, 3] > t.box[lid, 1])
            groups.append((t.box[lid], valid, cam))
        for b2, valid, crow in groups:
            inside = box_ioa(t.box[crow], b2) >= self.split_ioa      # (cam, lid)
            iou = box_iou(b2, t.box[crow])                            # (lid, cam)
            for i in np.flatnonzero(valid):
                members = np.flatnonzero(inside[:, i])
                if len(members) >= 2 and iou[i, members].max() < self.split_iou:
                    merged[i] = True
        return merged


class Nms3DStage:
    """Bird's-eye-view NMS over the frame's 3D boxes, class-agnostic.

    After fusion one object can carry two rows: a LiDAR proposal the camera did
    not confirm in 2D, and the same object's camera box lifted through its
    frustum. Two solid objects cannot share road space, so overlap in BEV
    means a duplicate. Camera-backed rows are kept first, then the rest by
    score. Rows without a 3D box are left alone.
    """

    name = "nms3d"

    def __init__(self, iou: float = 0.1, camera_iou: float = 0.5,
                 taxonomy: Taxonomy | None = None, camera_source: int = 0) -> None:
        self.iou = iou
        # two rows a camera vouches for were separate detections in 2D; only a
        # near-coincident pair (one object seen by two overlapping cameras) is
        # a duplicate - people standing shoulder to shoulder, or motorbikes
        # parked handlebar to handlebar, are not. Two cars cannot overlap,
        # though: between four-wheelers the plain `iou` holds when one of the
        # pair was lifted from a camera box (source `camera_source`) rather
        # than measured as its own cluster. (On nuScenes, 69% of duplicate
        # vehicle labels overlapped the found one by 0.1-0.5, 83% were lifted.)
        self.camera_iou = camera_iou
        self.camera_source = camera_source
        tax = taxonomy or default_taxonomy()
        self._rigid = np.array(sorted(c.id for c in tax if c.group == "vehicle"
                                      and c.name not in _TWO_WHEELERS), dtype=np.int64)

    def __call__(self, ctx: FrameContext) -> None:
        from trafiq.core.geometry import bev_iou

        t = ctx.table
        has = np.flatnonzero(~np.isnan(t.box3d[:, 0]))
        if len(has) < 2:
            return
        boxes = t.box3d[has].astype(np.float64)
        camera = (t.flags[has] & FLAG_CAMERA) != 0
        rigid = np.isin(t.class_id[has], self._rigid)
        lifted = t.source_id[has] == self.camera_source
        # camera-backed rows first: a cluster no camera confirmed never wins
        # over one that a detector saw, whatever their scores
        order = np.lexsort((-t.score[has], ~camera))
        kept: list[int] = []
        for i in order:
            if kept:
                k = np.array(kept)
                iou = bev_iou(boxes[i:i + 1], boxes[k])[0]
                strict = rigid[k] & rigid[i] & (lifted[k] | lifted[i])
                lenient = camera[k] & camera[i] & ~strict
                thr = np.where(lenient, self.camera_iou, self.iou)
                if (iou > thr).any():
                    continue
            kept.append(int(i))
        drop = np.setdiff1d(has, has[kept])
        if len(drop):
            ctx.table = t.take(np.setdiff1d(np.arange(len(t)), drop))


class Lift3Dto2DStage:
    name = "lift_3d_to_2d"

    def __init__(self, with_masks: bool = False) -> None:
        self.with_masks = with_masks

    def __call__(self, ctx: FrameContext) -> None:
        t = ctx.table
        if len(t) == 0:
            return
        # only rows that have a 3D box and no 2D one: a detector that already
        # drew the visible extent must not be overwritten by the amodal box
        rows = np.flatnonzero(~np.isnan(t.box3d[:, 0])
                              & ((t.box[:, 2] <= t.box[:, 0]) | (t.box[:, 3] <= t.box[:, 1])))
        if len(rows) == 0:
            return
        if ctx.frame.cameras:
            assign_views(t, rows, ctx.views(), t.box3d[rows])
        elif ctx.calib is not None:
            lift_3d_to_2d(t, ctx.calib, ctx.width, ctx.height, rows=rows,
                          with_masks=self.with_masks)


class DropImageStage:
    """Release decoded pixels once nothing downstream needs them.

    Without this a long run holds every frame's image alive through the
    prefetch queue and peak RSS tracks the queue depth rather than the batch.
    """

    name = "drop_image"

    def __call__(self, ctx: FrameContext) -> None:
        ctx.image = None
        ctx.points = None


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


@dataclass
class PipelineSpec:
    detector2d: str | None = None
    detector3d: str | None = "lidar_cluster"
    segmenter: str | None = None
    detector2d_args: dict[str, Any] = field(default_factory=dict)
    detector3d_args: dict[str, Any] = field(default_factory=dict)
    segmenter_args: dict[str, Any] = field(default_factory=dict)
    nms: str | None = "soft"
    nms_iou: float = 0.6
    lift: str | None = "auto"        # auto | 2d_to_3d | 3d_to_2d | none
    attributes: bool = True
    filter_instances: bool = True
    min_score: float = 0.15
    mask_to_box: bool = True
    # with both a 2D and a 3D detector: "confirm" lets camera detections name
    # and confirm LiDAR proposals (CameraLidarFusionStage); None keeps both
    fusion: str | None = None
    fusion_args: dict[str, Any] = field(default_factory=dict)
    # several 2D detectors fused per image by weighted box fusion, e.g.
    # [{name: nuclio, args: {url: ...}}, {name: nuclio, args: {url: ...}}];
    # overrides detector2d when set
    detectors2d: list[dict[str, Any]] = field(default_factory=list)
    ensemble_iou: float = 0.55
    nms3d_iou: float | None = 0.1    # duplicate removal after fusion; None disables
    ground_fallback: bool = False    # place unliftable camera detections on the ground plane
    keep_3d_only: bool = True        # keep 3D boxes no camera sees (360-degree labeling)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineSpec:
        """Load a spec from YAML, validating keys rather than ignoring them.

        A silently dropped typo in a config is worse than a crash: the job runs,
        produces different labels than intended, and nothing says so.
        """
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        cluster_raw = raw.pop("cluster", None) or {}
        known = set(cls.__dataclass_fields__)
        unknown = set(raw) - known
        if unknown:
            raise ValueError(
                f"unknown keys in {path}: {sorted(unknown)}; valid keys: {sorted(known)}"
            )
        cluster_known = set(ClusterConfig.__dataclass_fields__)
        cluster_unknown = set(cluster_raw) - cluster_known
        if cluster_unknown:
            raise ValueError(
                f"unknown cluster keys in {path}: {sorted(cluster_unknown)}; "
                f"valid keys: {sorted(cluster_known)}"
            )
        if "sensor_origin" in cluster_raw:
            cluster_raw["sensor_origin"] = tuple(cluster_raw["sensor_origin"])
        return cls(**raw, cluster=ClusterConfig(**cluster_raw))


def build_pipeline(
    spec: PipelineSpec, taxonomy: Taxonomy | None = None, has_points: bool = True
) -> Pipeline:
    """Assemble the stage list implied by a spec."""
    from trafiq.models import build as build_backend

    tax = taxonomy or default_taxonomy()
    stages: list[Any] = []
    n_sources = 0

    members = list(spec.detectors2d) or (
        [{"name": spec.detector2d, "args": spec.detector2d_args}] if spec.detector2d else [])
    has2d = bool(members)
    fusion = spec.fusion if (has2d and spec.detector3d and has_points) else None
    if fusion not in (None, "confirm"):
        raise ValueError(f"unknown fusion {spec.fusion!r}; use confirm or leave it unset")

    for k, m in enumerate(members):
        det = build_backend(m["name"], taxonomy=tax, **m.get("args", {}))
        name = "detect2d" if len(members) == 1 else f"detect2d_{k}_{m['name']}"
        stages.append(Detect2DStage(det, source_id=k, name=name, taxonomy=tax,
                                    min_score=spec.min_score))
    if len(members) > 1:
        # one camera source out of many detectors; boxes several agree on rank first
        stages.append(FuseStage(iou=spec.ensemble_iou, n_sources=len(members), out_source=0))
    camera_source = 0
    n_sources = 1 if has2d else 0
    if fusion and spec.nms and has2d:
        # deduplicate the camera's boxes before any LiDAR row exists
        stages.append(NmsStage(iou=spec.nms_iou, method=spec.nms))

    if spec.detector3d and has_points:
        args3 = dict(spec.detector3d_args)
        if spec.detector3d == "lidar_cluster":
            # the YAML `cluster:` block configures this backend; without this it
            # reached only the 2D->3D lift and every tuning knob was ignored
            cluster = {f: getattr(spec.cluster, f) for f in ClusterConfig.__dataclass_fields__}
            args3 = {**cluster, **args3}
        det3 = build_backend(spec.detector3d, taxonomy=tax, **args3)
        # Only project straight to 2D when nothing else supplies 2D boxes;
        # otherwise the lift stage decides which modality leads.
        lidar_source = n_sources
        stages.append(Detect3DStage(det3, source_id=lidar_source,
                                    project_to_2d=not has2d or bool(fusion)))
        n_sources += 1

    if spec.nms and has2d and not fusion:
        stages.append(NmsStage(iou=spec.nms_iou, method=spec.nms))
    if fusion == "confirm":
        stages.append(CameraLidarFusionStage(camera_source=camera_source,
                                             lidar_source=lidar_source, cfg=spec.cluster,
                                             taxonomy=tax, **spec.fusion_args))

    if spec.segmenter:
        seg = build_backend(spec.segmenter, **spec.segmenter_args)
        stages.append(SegmentStage(seg))
        if spec.mask_to_box:
            stages.append(MaskToBoxStage())

    lift = spec.lift
    if lift == "auto":
        lift = "2d_to_3d" if (has2d and has_points) else "none"
    if lift == "2d_to_3d" and has_points:
        stages.append(Lift2Dto3DStage(cfg=spec.cluster, taxonomy=tax,
                                      ground_fallback=spec.ground_fallback))
    if fusion and spec.nms3d_iou is not None:
        stages.append(Nms3DStage(iou=spec.nms3d_iou, taxonomy=tax, camera_source=camera_source))
    elif lift == "3d_to_2d":
        stages.append(Lift3Dto2DStage())

    if spec.filter_instances:
        stages.append(FilterStage(taxonomy=tax, min_score=spec.min_score,
                                  keep_3d_only=spec.keep_3d_only))
    if spec.attributes:
        stages.append(AttributeStage())
    stages.append(DropImageStage())
    return Pipeline(stages, name="autolabel")
