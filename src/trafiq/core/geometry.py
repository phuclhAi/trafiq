"""Vectorized geometry: box ops, IoU (2D / rotated BEV / 3D), NMS, projection.

Everything here takes and returns numpy arrays and avoids Python-level loops on
the per-instance axis. The rotated-polygon intersection is the one place a loop
survives; it is kept to O(pairs) with an early axis-aligned reject so it only
runs on the handful of pairs that actually overlap.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------------------
# Axis-aligned 2D boxes (xyxy)
# ---------------------------------------------------------------------------


def box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    w = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    h = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return w * h


def box_center(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5], axis=1)


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return np.stack(
        [
            (boxes[:, 0] + boxes[:, 2]) * 0.5,
            (boxes[:, 1] + boxes[:, 3]) * 0.5,
            boxes[:, 2] - boxes[:, 0],
            boxes[:, 3] - boxes[:, 1],
        ],
        axis=1,
    )


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    hw, hh = boxes[:, 2] * 0.5, boxes[:, 3] * 0.5
    return np.stack(
        [boxes[:, 0] - hw, boxes[:, 1] - hh, boxes[:, 0] + hw, boxes[:, 1] + hh], axis=1
    )


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    out = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    np.clip(out[:, 0], 0, width, out=out[:, 0])
    np.clip(out[:, 1], 0, height, out=out[:, 1])
    np.clip(out[:, 2], 0, width, out=out[:, 2])
    np.clip(out[:, 3], 0, height, out=out[:, 3])
    return out


def touches_border(boxes: np.ndarray, width: int, height: int, tol: float = 2.0) -> np.ndarray:
    """True where a box is clipped by the image edge (the `truncated` attribute)."""
    b = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    return (
        (b[:, 0] <= tol)
        | (b[:, 1] <= tol)
        | (b[:, 2] >= width - tol)
        | (b[:, 3] >= height - tol)
    )


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU. a:(N,4) b:(M,4) -> (N,M)."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = box_area(a)[:, None]
    area_b = box_area(b)[None, :]
    return inter / np.maximum(area_a + area_b - inter, EPS)


def box_ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over area of `a`. Useful for occlusion / containment checks."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    return inter / np.maximum(box_area(a)[:, None], EPS)


def giou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Generalized IoU, in [-1, 1]. Degrades gracefully for disjoint boxes."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt_i = np.maximum(a[:, None, :2], b[None, :, :2])
    rb_i = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh_i = np.clip(rb_i - lt_i, 0, None)
    inter = wh_i[..., 0] * wh_i[..., 1]
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    iou = inter / np.maximum(union, EPS)

    lt_e = np.minimum(a[:, None, :2], b[None, :, :2])
    rb_e = np.maximum(a[:, None, 2:], b[None, :, 2:])
    wh_e = np.clip(rb_e - lt_e, 0, None)
    enclose = wh_e[..., 0] * wh_e[..., 1]
    return iou - (enclose - union) / np.maximum(enclose, EPS)


# ---------------------------------------------------------------------------
# NMS
# ---------------------------------------------------------------------------


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """Greedy NMS. Returns kept indices ordered by descending score."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, EPS)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def batched_nms(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_thr: float = 0.5
) -> np.ndarray:
    """Class-aware NMS via coordinate offsetting - one NMS call, not one per class."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    class_ids = np.asarray(class_ids).reshape(-1)
    max_coord = float(boxes.max()) if boxes.size else 0.0
    offsets = class_ids.astype(np.float32) * (max_coord + 1.0)
    shifted = boxes + offsets[:, None]
    return nms(shifted, scores, iou_thr)


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thr: float = 0.3,
    sigma: float = 0.5,
    score_thr: float = 0.001,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian Soft-NMS. Returns (kept indices, decayed scores).

    Preferred over hard NMS in dense Vietnamese traffic where motorbikes
    genuinely overlap and hard NMS deletes true positives.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1).copy()
    n = len(boxes)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    idx = np.arange(n)
    keep: list[int] = []
    kept_scores: list[float] = []
    while idx.size:
        top = int(np.argmax(scores[idx]))
        i = idx[top]
        if scores[i] < score_thr:
            break
        keep.append(int(i))
        kept_scores.append(float(scores[i]))
        idx = np.delete(idx, top)
        if idx.size == 0:
            break
        ious = box_iou(boxes[i : i + 1], boxes[idx])[0]
        decay = np.exp(-(ious**2) / sigma)
        decay[ious <= iou_thr] = 1.0
        scores[idx] *= decay
    return np.array(keep, dtype=np.int64), np.array(kept_scores, dtype=np.float32)


def weighted_box_fusion(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    source_ids: np.ndarray | None = None,
    iou_thr: float = 0.55,
    n_sources: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weighted Boxes Fusion across model ensembles.

    Unlike NMS, WBF *averages* agreeing boxes rather than discarding them, and
    down-weights clusters that only one model voted for. Returns
    (boxes, scores, class_ids, agreement) where agreement is the number of
    distinct sources that contributed.
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    class_ids = np.asarray(class_ids).reshape(-1)
    if len(boxes) == 0:
        return (
            np.zeros((0, 4), np.float32),
            np.zeros(0, np.float32),
            np.zeros(0, np.int16),
            np.zeros(0, np.int16),
        )
    if source_ids is None:
        source_ids = np.zeros(len(boxes), dtype=np.int16)
    source_ids = np.asarray(source_ids).reshape(-1)

    out_boxes: list[np.ndarray] = []
    out_scores: list[float] = []
    out_cls: list[int] = []
    out_agree: list[int] = []

    for cls in np.unique(class_ids):
        sel = np.flatnonzero(class_ids == cls)
        order = sel[np.argsort(-scores[sel])]
        clusters: list[list[int]] = []
        cluster_boxes: list[np.ndarray] = []
        for i in order:
            if cluster_boxes:
                ious = box_iou(boxes[i : i + 1], np.stack(cluster_boxes))[0]
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    clusters[j].append(int(i))
                    members = np.array(clusters[j])
                    w = scores[members]
                    cluster_boxes[j] = (boxes[members] * w[:, None]).sum(0) / max(w.sum(), EPS)
                    continue
            clusters.append([int(i)])
            cluster_boxes.append(boxes[i].copy())
        for members_list, cb in zip(clusters, cluster_boxes):
            members = np.array(members_list)
            w = scores[members]
            n_distinct = len(np.unique(source_ids[members]))
            fused_score = float(w.mean() * min(n_distinct, n_sources) / max(n_sources, 1))
            out_boxes.append(cb)
            out_scores.append(fused_score)
            out_cls.append(int(cls))
            out_agree.append(n_distinct)

    return (
        np.stack(out_boxes).astype(np.float32),
        np.array(out_scores, dtype=np.float32),
        np.array(out_cls, dtype=np.int16),
        np.array(out_agree, dtype=np.int16),
    )


# ---------------------------------------------------------------------------
# 3D boxes: (x, y, z, dx, dy, dz, yaw) with z the bottom-center height
# ---------------------------------------------------------------------------


def box3d_corners(boxes3d: np.ndarray) -> np.ndarray:
    """(N,7) -> (N,8,3) corners. Bottom face first (0-3), then top (4-7)."""
    b = np.asarray(boxes3d, dtype=np.float64).reshape(-1, 7)
    n = len(b)
    if n == 0:
        return np.zeros((0, 8, 3))
    dx, dy, dz = b[:, 3], b[:, 4], b[:, 5]
    # local, origin at bottom-center
    tmpl = np.array(
        [
            [-0.5, -0.5, 0.0],
            [+0.5, -0.5, 0.0],
            [+0.5, +0.5, 0.0],
            [-0.5, +0.5, 0.0],
            [-0.5, -0.5, 1.0],
            [+0.5, -0.5, 1.0],
            [+0.5, +0.5, 1.0],
            [-0.5, +0.5, 1.0],
        ]
    )
    corners = tmpl[None, :, :] * np.stack([dx, dy, dz], axis=1)[:, None, :]
    yaw = b[:, 6]
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.zeros((n, 3, 3))
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    R[:, 2, 2] = 1.0
    corners = np.einsum("nij,nkj->nki", R, corners)
    corners += b[:, None, :3]
    return corners


def box3d_bev_polygon(boxes3d: np.ndarray) -> np.ndarray:
    """(N,7) -> (N,4,2) bird's-eye-view footprint polygons, CCW."""
    return box3d_corners(boxes3d)[:, :4, :2]


def quad_intersection_area(pa: np.ndarray, pb: np.ndarray) -> np.ndarray:
    """Intersection area of K pairs of convex quads, (K,4,2) x (K,4,2) -> (K,).

    The intersection of two convex polygons is the convex polygon whose
    vertices are: corners of A inside B, corners of B inside A, and edge-edge
    crossings. All of those lie on its boundary, so sorting them by angle about
    their centroid and applying the shoelace formula gives the area for every
    pair at once, with no per-pair Python loop.
    """
    pa = np.asarray(pa, dtype=np.float64)
    pb = np.asarray(pb, dtype=np.float64)
    k = len(pa)
    if k == 0:
        return np.zeros(0)
    pa = _ccw_quads(pa)
    pb = _ccw_quads(pb)

    def inside(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
        # pts (K,P,2) inside CCW poly (K,4,2): left of (or on) every edge
        a = poly[:, None, :, :]
        e = np.roll(poly, -1, axis=1)[:, None, :, :] - a
        d = pts[:, :, None, :] - a
        cross = e[..., 0] * d[..., 1] - e[..., 1] * d[..., 0]
        return (cross >= -1e-9).all(axis=2)

    a_in_b = inside(pa, pb)
    b_in_a = inside(pb, pa)

    # edge-edge crossings: (K,4,4)
    p = pa[:, :, None, :]
    r = (np.roll(pa, -1, axis=1) - pa)[:, :, None, :]
    q = pb[:, None, :, :]
    s = (np.roll(pb, -1, axis=1) - pb)[:, None, :, :]
    rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    qp = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / rxs
        u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / rxs
    cross_ok = (np.abs(rxs) > EPS) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    t = np.where(cross_ok, t, 0.0)  # parallel edges divide by zero; masked below
    xpts = (p + t[..., None] * r).reshape(k, 16, 2)

    pts = np.concatenate([pa, pb, xpts], axis=1)  # (K,24,2)
    ok = np.concatenate([a_in_b, b_in_a, cross_ok.reshape(k, 16)], axis=1)
    pts = np.where(ok[..., None], pts, 0.0)
    cnt = ok.sum(axis=1)
    centroid = pts.sum(axis=1) / np.maximum(cnt, 1)[:, None]
    ang = np.arctan2(pts[..., 1] - centroid[:, None, 1], pts[..., 0] - centroid[:, None, 0])
    ang = np.where(ok, ang, np.inf)
    order = np.argsort(ang, axis=1)
    srt = np.take_along_axis(pts, order[..., None], axis=1)
    ok_s = np.take_along_axis(ok, order, axis=1)
    # pad the unused tail with the first vertex so it closes the ring at zero area
    srt = np.where(ok_s[..., None], srt, srt[:, :1, :])
    nxt = np.roll(srt, -1, axis=1)
    area = 0.5 * np.abs((srt[..., 0] * nxt[..., 1] - srt[..., 1] * nxt[..., 0]).sum(axis=1))
    return np.where(cnt >= 3, area, 0.0)


def _ccw_quads(poly: np.ndarray) -> np.ndarray:
    x, y = poly[..., 0], poly[..., 1]
    signed = (x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1)
    return np.where((signed < 0)[:, None, None], poly[:, ::-1], poly)


def bev_iou(a3d: np.ndarray, b3d: np.ndarray) -> np.ndarray:
    """Rotated bird's-eye-view IoU. (N,7),(M,7) -> (N,M).

    An axis-aligned AABB pre-filter drops most pairs, and the survivors are
    intersected in one vectorized pass rather than clipped one at a time.
    """
    a3d = np.asarray(a3d, dtype=np.float64).reshape(-1, 7)
    b3d = np.asarray(b3d, dtype=np.float64).reshape(-1, 7)
    n, m = len(a3d), len(b3d)
    out = np.zeros((n, m), dtype=np.float32)
    if n == 0 or m == 0:
        return out
    pa = box3d_bev_polygon(a3d)
    pb = box3d_bev_polygon(b3d)
    aabb_a = np.concatenate([pa.min(1), pa.max(1)], axis=1).astype(np.float32)
    aabb_b = np.concatenate([pb.min(1), pb.max(1)], axis=1).astype(np.float32)
    coarse = box_iou(aabb_a, aabb_b) > 0
    area_a = a3d[:, 3] * a3d[:, 4]
    area_b = b3d[:, 3] * b3d[:, 4]
    i, j = np.nonzero(coarse)
    inter = quad_intersection_area(pa[i], pb[j])
    out[i, j] = inter / np.maximum(area_a[i] + area_b[j] - inter, EPS)
    return out


def box3d_iou(a3d: np.ndarray, b3d: np.ndarray) -> np.ndarray:
    """Full 3D IoU = BEV intersection x height overlap."""
    a3d = np.asarray(a3d, dtype=np.float64).reshape(-1, 7)
    b3d = np.asarray(b3d, dtype=np.float64).reshape(-1, 7)
    n, m = len(a3d), len(b3d)
    if n == 0 or m == 0:
        return np.zeros((n, m), dtype=np.float32)
    pa = box3d_bev_polygon(a3d)
    pb = box3d_bev_polygon(b3d)
    area_a = a3d[:, 3] * a3d[:, 4]
    area_b = b3d[:, 3] * b3d[:, 4]
    aabb_a = np.concatenate([pa.min(1), pa.max(1)], axis=1).astype(np.float32)
    aabb_b = np.concatenate([pb.min(1), pb.max(1)], axis=1).astype(np.float32)
    coarse = box_iou(aabb_a, aabb_b) > 0

    za0, za1 = a3d[:, 2], a3d[:, 2] + a3d[:, 5]
    zb0, zb1 = b3d[:, 2], b3d[:, 2] + b3d[:, 5]
    out = np.zeros((n, m), dtype=np.float32)
    i, j = np.nonzero(coarse)
    z_overlap = np.minimum(za1[i], zb1[j]) - np.maximum(za0[i], zb0[j])
    keep = z_overlap > 0
    i, j, z_overlap = i[keep], j[keep], z_overlap[keep]
    inter_vol = quad_intersection_area(pa[i], pb[j]) * z_overlap
    vol = area_a[i] * a3d[i, 5] + area_b[j] * b3d[j, 5]
    out[i, j] = inter_vol / np.maximum(vol - inter_vol, EPS)
    return out


def nms3d(boxes3d: np.ndarray, scores: np.ndarray, iou_thr: float = 0.25) -> np.ndarray:
    """BEV NMS - the standard for road scenes, where objects never stack."""
    boxes3d = np.asarray(boxes3d, dtype=np.float64).reshape(-1, 7)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes3d) == 0:
        return np.empty(0, dtype=np.int64)
    order = list(np.argsort(-scores))
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        ious = bev_iou(boxes3d[i : i + 1], boxes3d[order])[0]
        order = [o for o, v in zip(order, ious) if v <= iou_thr]
    return np.array(keep, dtype=np.int64)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


def project_points(points: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (N,3) LiDAR points with a 3x4 matrix.

    Returns (uv (N,2), depth (N,)). Points behind the camera get depth <= 0 and
    must be filtered by the caller.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    cam = hom @ np.asarray(P, dtype=np.float64).T  # (N,3)
    depth = cam[:, 2]
    safe = np.where(np.abs(depth) < EPS, EPS, depth)
    uv = cam[:, :2] / safe[:, None]
    return uv, depth


def points_in_image(
    uv: np.ndarray, depth: np.ndarray, width: int, height: int, min_depth: float = 0.5
) -> np.ndarray:
    return (
        (depth > min_depth)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < height)
    )


def project_box3d_to_box2d(
    boxes3d: np.ndarray, P: np.ndarray, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Tight 2D box enclosing each projected 3D box. Returns (boxes, valid)."""
    boxes3d = np.asarray(boxes3d, dtype=np.float64).reshape(-1, 7)
    n = len(boxes3d)
    if n == 0:
        return np.zeros((0, 4), np.float32), np.zeros(0, bool)
    corners = box3d_corners(boxes3d).reshape(-1, 3)
    uv, depth = project_points(corners, P)
    uv = uv.reshape(n, 8, 2)
    depth = depth.reshape(n, 8)
    in_front = depth > 0.1
    valid = in_front.any(axis=1)
    big = 1e6
    # corners behind the camera do not count; a box with none in front gets
    # an empty box (and valid=False) instead of an all-NaN reduction
    x1 = np.where(in_front, uv[..., 0], np.inf).min(axis=1)
    y1 = np.where(in_front, uv[..., 1], np.inf).min(axis=1)
    x2 = np.where(in_front, uv[..., 0], -np.inf).max(axis=1)
    y2 = np.where(in_front, uv[..., 1], -np.inf).max(axis=1)
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    boxes[~valid] = 0.0
    boxes = np.nan_to_num(boxes, nan=0.0, posinf=big, neginf=-big).astype(np.float32)
    boxes = clip_boxes(boxes, width, height)
    valid &= (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
    return boxes, valid


def points_in_box3d(points: np.ndarray, box3d: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Boolean mask of which points fall inside one oriented box."""
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    cx, cy, cz, dx, dy, dz, yaw = (float(v) for v in box3d)
    c, s = np.cos(-yaw), np.sin(-yaw)
    rel = pts - np.array([cx, cy, 0.0])
    lx = rel[:, 0] * c - rel[:, 1] * s
    ly = rel[:, 0] * s + rel[:, 1] * c
    lz = pts[:, 2] - cz
    return (
        (np.abs(lx) <= dx / 2 + margin)
        & (np.abs(ly) <= dy / 2 + margin)
        & (lz >= -margin)
        & (lz <= dz + margin)
    )


def count_points_in_boxes3d(points: np.ndarray, boxes3d: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Points inside each box. Used to grade label difficulty: a 3D box with
    four returns is not something any method, or any human, can place well."""
    boxes3d = np.asarray(boxes3d, dtype=np.float64).reshape(-1, 7)
    out = np.zeros(len(boxes3d), dtype=np.int64)
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    if len(pts) == 0:
        return out
    for i, b in enumerate(boxes3d):
        if np.isnan(b[0]):
            continue
        # cheap radius reject before the exact oriented test
        radius = 0.5 * float(np.hypot(b[3], b[4])) + margin
        near = np.abs(pts[:, 0] - b[0]) <= radius
        near &= np.abs(pts[:, 1] - b[1]) <= radius
        if not near.any():
            continue
        out[i] = int(points_in_box3d(pts[near], b, margin).sum())
    return out


def yaw_to_alpha(yaw: np.ndarray, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Global yaw -> observation angle alpha (the KITTI convention)."""
    return wrap_angle(np.asarray(yaw) - np.arctan2(np.asarray(x), np.asarray(z)))


def wrap_angle(a: np.ndarray | float) -> np.ndarray:
    """Wrap to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rotation_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
