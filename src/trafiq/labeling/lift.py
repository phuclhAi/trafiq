"""Cross-modal lifting: 3D boxes <-> 2D boxes and masks.

Two directions, each useful for a different reason.

**3D -> 2D** is nearly free and is the cheapest real auto-labeling available:
cluster the LiDAR, fit boxes, project. You get image-space boxes with no
detector, no weights and no GPU, already consistent with the 3D labels.

**2D -> 3D** is the frustum lift. A 2D detection defines a viewing cone; the
points inside it that survive ground removal are the object. This is how a
strong image detector gets turned into 3D boxes without a 3D detector, and it
is much more accurate than clustering alone because the 2D box resolves the
"which returns belong together" question that defeats geometric clustering in
dense traffic.
"""

from __future__ import annotations

import numpy as np

from trafiq.core import rle
from trafiq.core.geometry import (
    box3d_corners,
    points_in_box3d,
    points_in_image,
    project_box3d_to_box2d,
    project_points,
    touches_border,
)
from trafiq.core.types import (
    FLAG_AUTO,
    FLAG_CAMERA,
    FLAG_TRUNCATED,
    Calibration,
    InstanceTable,
)
from trafiq.labeling.pointcloud import (
    ClusterConfig,
    classify_partial_box,
    fit_oriented_box,
    refine_box_with_prior,
    remove_ground,
    swap_box_axes,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy


def boxes3d_to_boxes2d(
    boxes3d: np.ndarray, calib: Calibration, width: int, height: int
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D boxes to tight 2D boxes. Returns (boxes, valid mask)."""
    return project_box3d_to_box2d(boxes3d, calib.P, width, height)


def box3d_to_mask(
    box3d: np.ndarray, calib: Calibration, width: int, height: int
) -> dict | None:
    """Rasterize a projected cuboid's silhouette as an RLE mask.

    The convex hull of the eight projected corners is the cuboid's outline, so
    this gives a mask that is correct for the box but coarse for the vehicle -
    useful as a segmentation prompt or a fallback, not as a final mask.
    """
    b = np.asarray(box3d, dtype=np.float64).reshape(1, 7)
    corners = box3d_corners(b)[0]
    hom = np.concatenate([corners, np.ones((8, 1))], axis=1)
    cam = hom @ calib.lidar2cam.T
    if (cam[:, 2] <= 0.2).any():
        return None
    uv = cam[:, :3] @ calib.K.T
    uv = uv[:, :2] / uv[:, 2:3]
    hull = _convex_hull(uv)
    if len(hull) < 3:
        return None
    return rle.from_polygons([[float(v) for p in hull for v in p]], height, width)


def _convex_hull(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    p = pts[order]

    def half(seq):
        out = []
        for q in seq:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) <= 0:
                    out.pop()
                else:
                    break
            out.append(q)
        return out

    return np.array(half(p)[:-1] + half(p[::-1])[:-1])


def lift_3d_to_2d(
    table: InstanceTable,
    calib: Calibration,
    width: int,
    height: int,
    *,
    rows: np.ndarray | None = None,
    with_masks: bool = False,
    min_area: float = 20.0,
    source_boxes3d: np.ndarray | None = None,
) -> int:
    """Fill in 2D boxes (and optionally masks) for rows that only have 3D.

    Returns the number of rows updated. Rows whose projection lands off-image
    or behind the camera are dropped by setting a zero box, which downstream
    filters treat as invalid.

    `source_boxes3d`, aligned with `rows`, projects those boxes instead of the
    table's own: a detector that completes a partly seen object in 3D can still
    hand over the measured part, whose projection is the visible 2D extent.
    """
    if rows is None:
        rows = np.arange(len(table))
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0:
        return 0
    b3 = table.box3d[rows] if source_boxes3d is None else np.asarray(source_boxes3d)
    valid3d = ~np.isnan(b3[:, 0])
    rows = rows[valid3d]
    if len(rows) == 0:
        return 0

    b3 = b3[valid3d].astype(np.float64)
    boxes, valid = boxes3d_to_boxes2d(b3, calib, width, height)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    valid &= areas >= min_area
    table.box[rows] = boxes
    # same convention as assign_views: no 2D box, no camera
    table.camera_id[rows[~valid]] = -1
    trunc = touches_border(boxes, width, height)
    table.add_flags(rows[trunc & valid], FLAG_TRUNCATED)

    if with_masks:
        for k in np.flatnonzero(valid):
            m = box3d_to_mask(b3[k], calib, width, height)
            if m is not None:
                table.set_mask(int(rows[k]), m)
    return int(valid.sum())


def assign_views(
    table: InstanceTable,
    rows: np.ndarray,
    views,
    boxes3d: np.ndarray,
    *,
    min_area: float = 20.0,
) -> int:
    """Draw each row's 2D box in the camera that sees the largest part of it.

    `views` is FrameContext.views(). On a surround rig an object in an overlap
    zone projects into two cameras; the one showing it larger is the one a
    reviewer would label it in. Rows no camera sees get camera_id -1 and an
    empty box. Returns how many rows found a camera.
    """
    rows = np.asarray(rows, dtype=np.int64)
    b3 = np.asarray(boxes3d, dtype=np.float64).reshape(-1, 7)
    ok3 = ~np.isnan(b3[:, 0])
    safe = np.where(ok3[:, None], b3, 0.0)
    best_area = np.zeros(len(rows))
    best_box = np.zeros((len(rows), 4), dtype=np.float32)
    best_cam = np.full(len(rows), -1, dtype=np.int16)
    best_trunc = np.zeros(len(rows), dtype=bool)
    for cid, v, _ in views:
        if v.calib is None or not v.width or not v.height:
            continue
        b2, valid = boxes3d_to_boxes2d(safe, v.calib, v.width, v.height)
        area = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
        better = valid & ok3 & (area >= min_area) & (area > best_area)
        best_area[better] = area[better]
        best_box[better] = b2[better]
        best_cam[better] = cid
        best_trunc[better] = touches_border(b2[better], v.width, v.height)
    table.box[rows] = best_box
    table.camera_id[rows] = best_cam
    table.add_flags(rows[best_trunc], FLAG_TRUNCATED)
    return int((best_cam >= 0).sum())


# objects that stand on the road; signs and lights hang above it
_GROUNDED = ("vehicle", "vru")


def place_on_ground(
    table: InstanceTable,
    rows: np.ndarray,
    points: np.ndarray,
    views,
    *,
    taxonomy: Taxonomy | None = None,
    max_range: float = 60.0,
    score_weight: float = 0.3,
) -> int:
    """3D boxes for camera detections LiDAR barely hit, from the ground plane.

    A car 50 m out on a 32-beam scan returns a handful of points, too few to
    fit, while the camera sees it plainly. The bottom edge of its 2D box is
    where it meets the road: the ray through the bottom-centre pixel, cut
    with the road surface (estimated from the LiDAR ground returns near the
    hit), gives the near edge of the object. The box takes its class's size
    prior, its centre half a depth further along the ray, and the road
    direction as heading - flagged heading_unsure, scored at `score_weight`
    of the detection, uncertainty 0.7. Boxes cut by the image bottom, beyond
    `max_range`, or of classes that do not stand on the road are skipped.
    Returns how many rows got a box.
    """
    from trafiq.core.types import FLAG_HEADING_UNSURE

    tax = taxonomy or default_taxonomy()
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0 or points is None or len(points) == 0:
        return 0
    pts = np.asarray(points, dtype=np.float64)
    nonground, _, road = remove_ground(pts, return_height=True)
    ground_xy, ground_z = pts[~nonground, :2], road[~nonground]
    if len(ground_z) < 20:
        return 0
    z_global = float(np.median(ground_z))
    by_cam = {cid: v for cid, v, _ in views}
    done = 0
    for r in rows:
        cdef = tax.get(int(table.class_id[r]))
        v = by_cam.get(int(table.camera_id[r]))
        if cdef is None or cdef.size_prior is None or cdef.group not in _GROUNDED \
                or v is None or v.calib is None:
            continue
        x1, y1, x2, y2 = (float(a) for a in table.box[r])
        if y2 >= v.height - 2 or x2 <= x1 or y2 <= y1:
            continue  # the ground contact is outside the image
        cam2ego = np.linalg.inv(v.calib.lidar2cam)
        origin = cam2ego[:3, 3]
        ray = cam2ego[:3, :3] @ np.linalg.solve(v.calib.K, np.array([(x1 + x2) / 2, y2, 1.0]))
        if ray[2] >= -1e-6:
            continue  # pointing at or above the horizon
        hit = None
        z = z_global
        for _ in range(2):  # global road height first, then the local one
            s = (z - origin[2]) / ray[2]
            hit = origin + s * ray
            near = np.linalg.norm(ground_xy - hit[:2], axis=1) < 3.0
            if near.sum() >= 5:
                z = float(np.median(ground_z[near]))
        if hit is None or s <= 0 or np.linalg.norm(hit[:2]) > max_range:
            continue
        length, width, height = cdef.size_prior
        horiz = ray[:2] / max(np.linalg.norm(ray[:2]), 1e-9)
        yaw = 0.0  # along the road the ego drives: the commonest case, flagged anyway
        depth = abs(np.cos(yaw) * horiz[0] + np.sin(yaw) * horiz[1]) * length \
            + abs(-np.sin(yaw) * horiz[0] + np.cos(yaw) * horiz[1]) * width
        centre = hit[:2] + horiz * depth / 2.0
        table.set_box3d(int(r), [centre[0], centre[1], z, length, width, height, yaw])
        table.score[r] *= score_weight
        table.uncertainty[r] = max(float(table.uncertainty[r]), 0.7)
        table.add_flags(np.array([r]), FLAG_HEADING_UNSURE)
        done += 1
    return done


def frustum_points(
    points: np.ndarray,
    box2d: np.ndarray,
    calib: Calibration,
    width: int,
    height: int,
    *,
    shrink: float = 0.0,
    max_depth: float = 90.0,
) -> np.ndarray:
    """Indices of the points that project inside a 2D box.

    `shrink` pulls the box edges inward by a fraction of its size. A small
    shrink is usually worth it: detector boxes include a margin of background,
    and on a road that background is the ground plane plus whatever is directly
    behind the vehicle.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return np.empty(0, dtype=np.int64)
    uv, depth = project_points(pts[:, :3], calib.P)
    inside_img = points_in_image(uv, depth, width, height) & (depth < max_depth)
    x1, y1, x2, y2 = (float(v) for v in box2d)
    if shrink > 0:
        dx = (x2 - x1) * shrink / 2.0
        dy = (y2 - y1) * shrink / 2.0
        x1, y1, x2, y2 = x1 + dx, y1 + dy, x2 - dx, y2 - dy
    inside_box = (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
    return np.flatnonzero(inside_img & inside_box)


def frustum_points_mask(
    points: np.ndarray, mask: dict, calib: Calibration, width: int, height: int
) -> np.ndarray:
    """Like `frustum_points` but gated by an instance mask instead of its box.

    Worth the extra decode whenever a mask exists: for a motorbike the box is
    mostly background and road, while the mask is the object.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return np.empty(0, dtype=np.int64)
    uv, depth = project_points(pts[:, :3], calib.P)
    ok = points_in_image(uv, depth, width, height)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return idx
    m = rle.decode(mask)
    xs = uv[idx, 0].astype(np.int32)
    ys = uv[idx, 1].astype(np.int32)
    return idx[m[ys, xs]]


def _depth_cluster(depths: np.ndarray, gap: float = 1.8) -> np.ndarray:
    """Keep the nearest dense depth group in a frustum.

    A viewing cone through a vehicle also contains the road behind it and any
    traffic further down the street. Sorting by depth and cutting at the first
    large gap isolates the foreground object, which is the one the 2D box was
    drawn around.
    """
    if len(depths) == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(depths)
    d = depths[order]
    gaps = np.flatnonzero(np.diff(d) > gap)
    end = int(gaps[0]) + 1 if len(gaps) else len(d)
    return order[:end]


def lift_2d_to_3d(
    table: InstanceTable,
    points: np.ndarray,
    calib: Calibration,
    width: int,
    height: int,
    *,
    rows: np.ndarray | None = None,
    taxonomy: Taxonomy | None = None,
    cfg: ClusterConfig | None = None,
    min_points: int = 8,
    shrink: float = 0.12,
    use_mask: bool = True,
    depth_gap: float = 1.8,
) -> int:
    """Give every 2D row a 3D box by lifting it through the point cloud.

    Returns how many rows got a box. Rows with too few returns are left without
    one rather than guessed: a fabricated 3D box is worse than a missing one,
    because a reviewer cannot tell it apart from a measured one.

    A return belongs to one object. The frustum of a car parked behind
    another car holds the near car first, so returns already inside the box
    of a camera-backed row - a cluster another detection confirmed, or a box
    lifted before this one - are not offered again; rows are lifted in score
    order, so the surer detection claims contested returns. Without this the
    far car's box lands on the near one: on nuScenes that made duplicate
    labels of found cars and missed the cars behind them.
    """
    tax = taxonomy or default_taxonomy()
    cfg = cfg or ClusterConfig()
    if rows is None:
        rows = np.arange(len(table))
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0 or points is None or len(points) == 0:
        return 0

    nonground, _, road_z = remove_ground(
        points, method=cfg.ground_method, cell=cfg.ground_cell, min_height=cfg.ground_min_height,
        return_height=True,
    )
    obstacle_idx = np.flatnonzero(nonground)
    if len(obstacle_idx) == 0:
        return 0
    obstacle = np.asarray(points, dtype=np.float64)[obstacle_idx]

    uv, depth = project_points(obstacle[:, :3], calib.P)
    visible = points_in_image(uv, depth, width, height)
    # returns already claimed by camera-backed objects
    free = np.ones(len(obstacle), dtype=bool)
    lifting = np.zeros(len(table), dtype=bool)
    lifting[rows] = True
    claimed = np.flatnonzero(~np.isnan(table.box3d[:, 0]) & ((table.flags & FLAG_CAMERA) != 0) & ~lifting)
    for c in claimed:
        free &= ~_inside(obstacle, table.box3d[c])

    n_done = 0
    for r in rows[np.argsort(-table.score[rows], kind="stable")]:
        box = table.box[r]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        mask = table.masks[r] if use_mask else None
        if mask is not None and list(mask["size"]) == [height, width]:
            m = rle.decode(mask)
            cand = np.flatnonzero(visible & free)
            xs = uv[cand, 0].astype(np.int32)
            ys = uv[cand, 1].astype(np.int32)
            sel = cand[m[ys, xs]]
        else:
            x1, y1, x2, y2 = (float(v) for v in box)
            dx = (x2 - x1) * shrink / 2.0
            dy = (y2 - y1) * shrink / 2.0
            inside = (
                (uv[:, 0] >= x1 + dx)
                & (uv[:, 0] <= x2 - dx)
                & (uv[:, 1] >= y1 + dy)
                & (uv[:, 1] <= y2 - dy)
            )
            sel = np.flatnonzero(visible & inside & free)
        if len(sel) < min_points:
            continue
        keep = _depth_cluster(depth[sel], gap=depth_gap)
        sel = sel[keep]
        if len(sel) < min_points:
            continue
        cluster = obstacle[sel]
        # stand the box on the road, not on its lowest return, which already
        # sits ground_min_height above the tarmac
        gz = float(np.median(road_z[obstacle_idx[sel]]))
        b3d = fit_oriented_box(cluster, method=cfg.fit_method, min_dim=cfg.min_box_dim, ground_z=gz)
        if b3d is None:
            continue
        known = int(table.class_id[r]) >= 0
        # a known 2D class still leaves the heading open: one visible face
        # may be the object's side or its end
        cid, _, swapped = classify_partial_box(
            b3d, tax,
            class_id=int(table.class_id[r]) if known else None,
            sensor_origin=cfg.sensor_origin,
            vertical_res_deg=cfg.elevation_res_deg,
            min_dim=cfg.min_box_dim,
        )
        if cfg.use_size_prior and cid >= 0:
            if swapped:
                b3d = swap_box_axes(b3d)
            # the camera named it, so grow to that class's full size: the cap
            # only guards against a wrong guess from size alone
            b3d = refine_box_with_prior(
                b3d, cid, tax, sensor_origin=cfg.sensor_origin, min_dim=cfg.min_box_dim,
                max_growth=np.inf if known else 2.5,
            )
        table.set_box3d(int(r), b3d)
        free &= ~_inside(obstacle, b3d)
        n_done += 1
    return n_done


def _inside(points: np.ndarray, box3d: np.ndarray, margin: float = 0.2) -> np.ndarray:
    """Which points fall inside an oriented box grown by `margin`, over all points."""
    out = np.zeros(len(points), dtype=bool)
    b = np.asarray(box3d, dtype=np.float64)
    radius = 0.5 * float(np.hypot(b[3], b[4])) + margin
    near = np.flatnonzero((np.abs(points[:, 0] - b[0]) <= radius) & (np.abs(points[:, 1] - b[1]) <= radius))
    if len(near):
        out[near] = points_in_box3d(points[near], b, margin)
    return out


def proposals_to_table(
    proposals,
    frame_idx: int,
    calib: Calibration | None = None,
    width: int = 0,
    height: int = 0,
    *,
    source_id: int = 0,
    with_masks: bool = False,
) -> InstanceTable:
    """Turn 3D proposals into an InstanceTable, projecting 2D boxes if possible."""
    table = InstanceTable(capacity=max(len(proposals), 8))
    for p in proposals:
        table.append(
            frame_idx=frame_idx,
            class_id=p.class_id,
            box=np.zeros(4, dtype=np.float32),
            score=float(p.class_score),
            box3d=p.box3d,
            flags=FLAG_AUTO,
            source_id=source_id,
            uncertainty=float(1.0 - p.class_score),
            class_score=float(p.class_score),
        )
    if calib is not None and width and height and len(table):
        lift_3d_to_2d(table, calib, width, height, with_masks=with_masks)
    return table
