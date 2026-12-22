"""Classical 3D auto-labeling: ground removal, clustering, oriented box fitting.

This is the part of the system that produces real labels with no model weights,
no GPU and no training data. That matters for a Vietnamese dataset specifically:
public 3D detectors are trained on nuScenes/KITTI class sets and collapse on
motorbike-dense scenes, so the first pass of labels has to come from geometry.

Pipeline:

    points -> ground removal -> voxel clustering -> oriented box fit -> class prior

Every step is numpy-vectorized. The clustering in particular is connected
components over an occupied-voxel hash rather than pairwise DBSCAN: DBSCAN on
100k points is O(n log n) with a large constant and takes seconds in pure Python,
while the voxel version is a handful of array ops and runs in tens of
milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trafiq.taxonomy import Taxonomy, default_taxonomy

# ---------------------------------------------------------------------------
# Ground removal
# ---------------------------------------------------------------------------


def fit_ground_plane_ransac(
    points: np.ndarray,
    *,
    distance_thr: float = 0.18,
    max_iters: int = 120,
    z_hint: float = -1.0,
    z_band: float = 1.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC a dominant ground plane. Returns (plane [a,b,c,d], inlier mask).

    Candidate triples are drawn only from points near `z_hint`, which is the
    single change that makes plain RANSAC reliable on street scenes: without it,
    a bus roof and two facades form a large consistent plane and the fit
    happily lands there.
    """
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    n = len(pts)
    if n < 3:
        return np.array([0.0, 0.0, 1.0, -z_hint]), np.zeros(n, dtype=bool)

    rng = np.random.default_rng(seed)
    cand = np.flatnonzero(np.abs(pts[:, 2] - z_hint) < z_band)
    if len(cand) < 3:
        cand = np.arange(n)

    best_plane = np.array([0.0, 0.0, 1.0, -z_hint])
    # vectorized over iterations: sample all triples at once
    tri = rng.choice(cand, size=(max_iters, 3), replace=True)
    p0, p1, p2 = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1)
    ok = norms > 1e-6
    normals = normals[ok] / norms[ok, None]
    p0 = p0[ok]
    # a ground plane must be near-horizontal; anything else is a wall
    horizontal = np.abs(normals[:, 2]) > 0.85
    normals, p0 = normals[horizontal], p0[horizontal]
    if len(normals) == 0:
        plane = best_plane
        dist = np.abs(pts @ plane[:3] + plane[3])
        return plane, dist < distance_thr

    d = -np.einsum("ij,ij->i", normals, p0)
    # score each candidate plane against a subsample to keep this O(iters * m)
    m = min(n, 6000)
    sub = pts[rng.choice(n, size=m, replace=False)] if n > m else pts
    dists = np.abs(sub @ normals.T + d[None, :])  # (m, iters)
    counts = (dists < distance_thr).sum(axis=0)
    best = int(np.argmax(counts))
    best_plane = np.array([*normals[best], d[best]])
    if best_plane[2] < 0:  # point the normal up
        best_plane = -best_plane

    # one least-squares refit on the inliers sharpens the plane a lot
    inliers = np.abs(pts @ best_plane[:3] + best_plane[3]) < distance_thr
    if inliers.sum() >= 3:
        q = pts[inliers]
        centroid = q.mean(axis=0)
        _, _, vh = np.linalg.svd(q - centroid, full_matrices=False)
        normal = vh[-1]
        if normal[2] < 0:
            normal = -normal
        if abs(normal[2]) > 0.85:
            best_plane = np.array([*normal, -float(normal @ centroid)])
            inliers = np.abs(pts @ best_plane[:3] + best_plane[3]) < distance_thr
    return best_plane, inliers


def remove_ground(
    points: np.ndarray,
    *,
    method: str = "grid",
    distance_thr: float = 0.18,
    cell: float = 2.0,
    z_hint: float = -1.8,
    min_height: float = 0.15,
    return_height: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a cloud into (non-ground, ground) masks.

    With `return_height`, also returns the estimated road height under each
    point. Callers fitting boxes need it: a cluster's lowest *return* is
    already `min_height` above the tarmac, so using it as the box bottom floats
    every vehicle off the road.

    `grid` estimates a local ground height per XY cell and keeps points above
    it. It handles the crowned road surfaces and ramps that a single global
    plane gets wrong, and it degrades gracefully where a cell has no ground
    return at all. `ransac` is the global-plane alternative, better on flat
    highway captures and cheaper.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        empty = np.zeros(0, bool)
        return (empty, empty, np.zeros(0)) if return_height else (empty, empty)

    if method == "ransac":
        plane, ground = fit_ground_plane_ransac(
            pts, distance_thr=distance_thr, z_hint=z_hint
        )
        signed = pts[:, :3] @ plane[:3] + plane[3]
        nonground = signed > min_height
        if return_height:
            return nonground, ground, pts[:, 2] - signed
        return nonground, ground

    if method != "grid":
        raise ValueError(f"unknown ground method {method!r}; use grid or ransac")

    ix = np.floor(pts[:, 0] / cell).astype(np.int64)
    iy = np.floor(pts[:, 1] / cell).astype(np.int64)
    key = _pack_2d(ix, iy)
    order = np.argsort(key, kind="stable")
    key_sorted = key[order]
    z_sorted = pts[order, 2]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(key_sorted)) + 1))
    # Per-cell minimum as the local road height. It is sensitive to a single
    # stray low return, which is exactly what `min_height` absorbs - a
    # percentile would be more robust but costs a sort per cell.
    cell_floor = np.minimum.reduceat(z_sorted, starts)
    counts = np.diff(np.concatenate([starts, [len(z_sorted)]]))
    cell_id = np.repeat(np.arange(len(starts)), counts)
    floor_per_point = np.empty(len(pts), dtype=np.float64)
    floor_per_point[order] = cell_floor[cell_id]

    height = pts[:, 2] - floor_per_point
    nonground = height > min_height
    if return_height:
        return nonground, ~nonground, floor_per_point
    return nonground, ~nonground


def _pack_2d(ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
    """Pack two int64 grid coordinates into one key without collisions."""
    return (ix.astype(np.int64) << np.int64(32)) ^ (iy.astype(np.int64) & np.int64(0xFFFFFFFF))


# ---------------------------------------------------------------------------
# Voxel operations
# ---------------------------------------------------------------------------


def voxel_downsample(points: np.ndarray, voxel_size: float = 0.1) -> np.ndarray:
    """Keep one averaged point per occupied voxel."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return pts
    idx = np.floor(pts[:, :3] / voxel_size).astype(np.int64)
    key = _pack_3d(idx)
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    starts = np.concatenate(([0], np.flatnonzero(np.diff(key_s)) + 1))
    sums = np.add.reduceat(pts[order], starts, axis=0)
    counts = np.diff(np.concatenate([starts, [len(pts)]]))[:, None]
    return (sums / counts).astype(np.float32)


def _pack_3d(idx: np.ndarray) -> np.ndarray:
    """Pack (N,3) int voxel coords into unique int64 keys.

    A LiDAR scene never spans more than ~2^21 voxels per axis at any sane voxel
    size, so 21 bits each fits int64 with room for the sign shift.
    """
    shifted = idx.astype(np.int64) + np.int64(1 << 20)
    if (shifted < 0).any() or (shifted >= (1 << 21)).any():
        raise ValueError("voxel index out of range; increase voxel_size or crop the cloud")
    return (shifted[:, 0] << np.int64(42)) | (shifted[:, 1] << np.int64(21)) | shifted[:, 2]


# 13 of the 26 neighbours; the other half is covered by symmetry of the edge set
_NEIGHBOR_OFFSETS = np.array(
    [
        (1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1),
        (0, 1, 1), (0, 1, -1),
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
    ],
    dtype=np.int64,
)


def cluster_voxels(
    points: np.ndarray,
    *,
    voxel_size: float = 0.25,
    min_points: int = 12,
    max_points: int = 200_000,
) -> np.ndarray:
    """Euclidean clustering via connected components over occupied voxels.

    Returns a per-point label array, -1 for noise.

    Two points land in the same cluster when their voxels are 26-connected, so
    `voxel_size` plays the role of DBSCAN's eps. For Vietnamese traffic 0.25 m
    is the useful setting: larger merges adjacent motorbikes into one blob,
    smaller shatters a bus into its panels.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if n > max_points:
        raise ValueError(f"{n} points exceeds max_points={max_points}; downsample first")

    idx = np.floor(pts[:, :3] / voxel_size).astype(np.int64)
    return _label_from_voxel_index(idx, n, min_points)


def cluster_spherical(
    points: np.ndarray,
    *,
    sensor_origin: tuple[float, float, float] = (0.0, 0.0, 1.8),
    range_res: float = 0.6,
    azimuth_res_deg: float = 0.5,
    elevation_res_deg: float = 2.2,
    min_points: int = 12,
) -> np.ndarray:
    """Cluster in (range, azimuth, elevation) instead of Cartesian voxels.

    This is the right geometry for a spinning LiDAR and it fixes the failure
    that Cartesian voxels have on real scans: beam spacing grows with distance,
    so at 20 m the vertical gap between two adjacent beams is ~0.3 m. A 0.25 m
    Cartesian voxel therefore shatters a single vehicle into horizontal slices,
    and every slice becomes its own bogus "object".

    Binning by *angle* makes the cell grow with range exactly as the beam
    pattern does, so one vehicle stays one cluster at 5 m and at 40 m. The range
    axis stays absolute, which is what separates a car from the wall behind it.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros(0, dtype=np.int32)

    rel = pts[:, :3] - np.asarray(sensor_origin, dtype=np.float64)
    r = np.linalg.norm(rel, axis=1)
    r = np.maximum(r, 1e-6)
    az = np.arctan2(rel[:, 1], rel[:, 0])
    el = np.arcsin(np.clip(rel[:, 2] / r, -1.0, 1.0))

    idx = np.stack(
        [
            np.floor(r / range_res),
            np.floor(az / np.radians(azimuth_res_deg)),
            np.floor(el / np.radians(elevation_res_deg)),
        ],
        axis=1,
    ).astype(np.int64)
    return _label_from_voxel_index(idx, len(pts), min_points)


def _label_from_voxel_index(idx: np.ndarray, n_points: int, min_points: int) -> np.ndarray:
    """Shared tail of both clusterers: occupied-cell components -> point labels."""
    key = _pack_3d(idx)
    uniq_key, inverse = np.unique(key, return_inverse=True)
    n_vox = len(uniq_key)

    uniq_idx = _unpack_3d(uniq_key)
    edges_a: list[np.ndarray] = []
    edges_b: list[np.ndarray] = []
    for off in _NEIGHBOR_OFFSETS:
        nb_key = _pack_3d(uniq_idx + off)
        pos = np.clip(np.searchsorted(uniq_key, nb_key), 0, n_vox - 1)
        exists = uniq_key[pos] == nb_key
        if exists.any():
            edges_a.append(np.flatnonzero(exists))
            edges_b.append(pos[exists])

    if edges_a:
        vox_label = _connected_components(n_vox, np.concatenate(edges_a), np.concatenate(edges_b))
    else:
        vox_label = np.arange(n_vox, dtype=np.int64)

    labels = vox_label[inverse]
    uniq_lab, counts = np.unique(labels, return_counts=True)
    keep = uniq_lab[counts >= min_points]
    remap = np.full(int(labels.max()) + 1 if n_points else 1, -1, dtype=np.int32)
    remap[keep] = np.arange(len(keep), dtype=np.int32)
    return remap[labels]


def _unpack_3d(key: np.ndarray) -> np.ndarray:
    mask = np.int64((1 << 21) - 1)
    bias = np.int64(1 << 20)
    return np.stack(
        [
            (key >> np.int64(42)) - bias,
            ((key >> np.int64(21)) & mask) - bias,
            (key & mask) - bias,
        ],
        axis=1,
    )


def _connected_components(
    n: int, a: np.ndarray, b: np.ndarray, max_sweeps: int = 200
) -> np.ndarray:
    """Connected-component labels for an undirected edge list, vectorized.

    Label propagation with pointer jumping: every node starts as its own label,
    each sweep pulls a node's label down to the minimum of its neighbours', and
    the jump step collapses the resulting chains in log steps. The invariant
    `label[i] <= i` holds throughout, which is what makes `label[label]` a legal
    and terminating jump.

    A per-edge Python union-find would be clearer, but a dense road scene yields
    millions of edges and that loop alone costs more than the rest of the 3D
    pipeline combined.
    """
    labels = np.arange(n, dtype=np.int64)
    for _ in range(max_sweeps):
        cur = labels.copy()
        np.minimum.at(cur, a, labels[b])
        np.minimum.at(cur, b, labels[a])
        for _ in range(16):
            nxt = cur[cur]
            if np.array_equal(nxt, cur):
                break
            cur = nxt
        if np.array_equal(cur, labels):
            return labels
        labels = cur
    return labels


# ---------------------------------------------------------------------------
# Oriented bounding box fitting
# ---------------------------------------------------------------------------


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew monotone chain. Returns hull vertices CCW."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    p = pts[order]

    def half(seq: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for q in seq:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                if (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) <= 0:
                    out.pop()
                else:
                    break
            out.append(q)
        return out

    lower = half(p)
    upper = half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


def fit_oriented_box(
    cluster: np.ndarray,
    *,
    method: str = "search",
    angle_step_deg: float = 2.0,
    ground_z: float | None = None,
    min_dim: float = 0.25,
) -> np.ndarray | None:
    """Fit a (7,) oriented 3D box to a point cluster.

    `search` is variance-criterion rectangle fitting (Zhang et al., 2017): try
    candidate yaws and keep the one whose points hug the rectangle edges most
    tightly. This is the right default for LiDAR because a vehicle is scanned
    from one side and shows up as an L, not a filled rectangle - PCA on an L
    returns a 45-degree diagonal, which is the classic wrong-heading bug.

    `pca` is the cheaper principal-axis fit, fine for dense or synthetic clouds.
    """
    pts = np.asarray(cluster, dtype=np.float64)
    if len(pts) < 4:
        return None
    xy = pts[:, :2]
    z = pts[:, 2]

    if method == "pca":
        centered = xy - xy.mean(axis=0)
        cov = centered.T @ centered / max(len(centered) - 1, 1)
        evals, evecs = np.linalg.eigh(cov)
        axis = evecs[:, int(np.argmax(evals))]
        yaw = float(np.arctan2(axis[1], axis[0]))
    elif method == "search":
        yaw = _search_best_yaw(xy, angle_step_deg)
    else:
        raise ValueError(f"unknown fit method {method!r}")

    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s], [s, c]])
    local = xy @ R.T
    lo = local.min(axis=0)
    hi = local.max(axis=0)
    dx, dy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    # A vehicle scanned edge-on, or a thin pole, yields a near-zero extent in
    # one axis. Clamping keeps the box a valid solid so IoU and volume stay
    # meaningful downstream; the true extent is unobservable either way.
    dx = max(dx, min_dim)
    dy = max(dy, min_dim)
    center_local = (lo + hi) / 2.0
    cb, sb = np.cos(yaw), np.sin(yaw)
    Rb = np.array([[cb, -sb], [sb, cb]])
    cx, cy = Rb @ center_local

    z_bottom = float(z.min()) if ground_z is None else float(ground_z)
    dz = max(float(z.max() - z_bottom), min_dim)

    # convention: dx is the long side, so yaw points along the vehicle body
    if dy > dx:
        dx, dy = dy, dx
        yaw += np.pi / 2.0
    yaw = float((yaw + np.pi) % (2 * np.pi) - np.pi)
    return np.array([cx, cy, z_bottom, dx, dy, dz, yaw], dtype=np.float64)


def _search_best_yaw(xy: np.ndarray, angle_step_deg: float) -> float:
    """Pick the yaw whose bounding rectangle the points sit closest to.

    Scored on the full candidate set at once: for every angle, project, take the
    distance of each point to the nearer edge in both axes, and sum 1/d. Points
    lying on the rectangle boundary drive that sum up, so the best-scoring angle
    is the one where the L-shaped scan lines up with two rectangle sides.
    """
    if len(xy) > 600:
        # Dense clusters repeat the same outline many times over. Snapping to
        # a 5 cm grid keeps that outline and drops the duplicates in one
        # vectorized pass; the earlier convex hull was a Python loop that cost
        # ~0.2 s per bus and dominated the whole 3D stage.
        cells = np.unique(np.floor(xy / 0.05).astype(np.int64), axis=0)
        xy = (cells + 0.5) * 0.05
    angles = np.radians(np.arange(0.0, 90.0, angle_step_deg))
    c, s = np.cos(angles), np.sin(angles)
    # (A, N) projections onto each candidate axis pair
    p1 = c[:, None] * xy[None, :, 0] + s[:, None] * xy[None, :, 1]
    p2 = -s[:, None] * xy[None, :, 0] + c[:, None] * xy[None, :, 1]
    d1 = np.minimum(p1 - p1.min(axis=1, keepdims=True), p1.max(axis=1, keepdims=True) - p1)
    d2 = np.minimum(p2 - p2.min(axis=1, keepdims=True), p2.max(axis=1, keepdims=True) - p2)
    d = np.minimum(d1, d2)
    np.maximum(d, 0.01, out=d)
    score = (1.0 / d).sum(axis=1)
    return float(angles[int(np.argmax(score))])


# ---------------------------------------------------------------------------
# End-to-end proposal generation
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ClusterConfig:
    # "spherical" matches the sensor's beam pattern and is the right default for
    # LiDAR; "voxel" is for already-dense or fused clouds.
    cluster_method: str = "spherical"
    sensor_origin: tuple[float, float, float] = (0.0, 0.0, 1.8)
    range_res: float = 0.6
    azimuth_res_deg: float = 0.5
    elevation_res_deg: float = 2.2
    voxel_size: float = 0.25
    min_points: int = 14
    ground_method: str = "grid"
    ground_cell: float = 2.0
    ground_min_height: float = 0.2
    downsample: float = 0.0
    max_range: float = 80.0
    min_range: float = 1.5
    fit_method: str = "search"
    max_box_length: float = 20.0
    max_box_width: float = 4.0
    max_box_height: float = 5.0
    min_box_height: float = 0.5
    min_box_dim: float = 0.25
    use_size_prior: bool = True
    # second pass that separates motorbikes the clusterer fused; see _split_cluster
    split_clusters: bool = True
    split_cell: float = 0.12
    split_max_height: float = 2.0
    split_penalty: float = 0.3
    # learned object-vs-background score replacing the point-count heuristic:
    # "builtin" (trained on KITTI raw, HDL-64E) or a path to a model JSON
    objectness: str | None = None


@dataclass(slots=True)
class Proposal3D:
    box3d: np.ndarray
    n_points: int
    class_id: int
    class_score: float           # confidence in the *class*
    score: float                 # confidence that an object is here at all
    point_indices: np.ndarray
    observed_box3d: np.ndarray | None = None  # fitted to the returns, before the prior
    features: np.ndarray | None = None        # objectness features, see cluster_features
    front_hint: int = 0                       # 1: heading set from the roof line, 0: unknown


def propose_boxes3d(
    points: np.ndarray,
    cfg: ClusterConfig | None = None,
    taxonomy: Taxonomy | None = None,
) -> list[Proposal3D]:
    """Full geometric 3D proposal generator: cloud in, oriented boxes out."""
    cfg = cfg or ClusterConfig()
    tax = taxonomy or default_taxonomy()
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return []

    rng_xy = np.linalg.norm(pts[:, :2], axis=1)
    in_range = (rng_xy > cfg.min_range) & (rng_xy < cfg.max_range)
    pts = pts[in_range]
    if len(pts) == 0:
        return []

    nonground, _, ground_z = remove_ground(
        pts,
        method=cfg.ground_method,
        cell=cfg.ground_cell,
        min_height=cfg.ground_min_height,
        return_height=True,
    )
    obstacle = pts[nonground]
    obstacle_ground_z = ground_z[nonground]
    if len(obstacle) < cfg.min_points:
        return []

    if cfg.downsample > 0:
        work = voxel_downsample(obstacle, cfg.downsample)
        # downsampling merges points, so re-derive the road height per kept
        # point from the nearest surviving estimate rather than carrying stale
        # indices across the reduction
        work_ground_z = None
    else:
        work = obstacle
        work_ground_z = obstacle_ground_z
    if cfg.cluster_method == "spherical":
        labels = cluster_spherical(
            work,
            sensor_origin=cfg.sensor_origin,
            range_res=cfg.range_res,
            azimuth_res_deg=cfg.azimuth_res_deg,
            elevation_res_deg=cfg.elevation_res_deg,
            min_points=cfg.min_points,
        )
    elif cfg.cluster_method == "voxel":
        labels = cluster_voxels(work, voxel_size=cfg.voxel_size, min_points=cfg.min_points)
    else:
        raise ValueError(f"unknown cluster_method {cfg.cluster_method!r}")

    out: list[Proposal3D] = []
    frame_intensity = _frame_intensity(work)
    valid = np.flatnonzero(labels >= 0)
    order = valid[np.argsort(labels[valid], kind="stable")]
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    for sel in np.split(order, bounds) if len(order) else []:
        if len(sel) < cfg.min_points:
            continue
        fit = _fit_cluster(work, work_ground_z, sel, cfg, tax, frame_intensity)
        parts = [fit] if fit is not None else []
        if cfg.split_clusters:
            parts = _split_cluster(work, work_ground_z, sel, fit, cfg, tax, frame_intensity) or parts
        out.extend(p for p, _ in parts)
    if cfg.objectness and out:
        from trafiq.models.objectness import load_objectness

        prob = load_objectness(cfg.objectness).predict(np.stack([p.features for p in out]))
        for prop, pr in zip(out, prob):
            prop.score = float(pr)
    return out


def _fit_cluster(
    work: np.ndarray,
    work_ground_z: np.ndarray | None,
    sel: np.ndarray,
    cfg: ClusterConfig,
    tax: Taxonomy,
    frame_intensity: float = float("nan"),
) -> tuple[Proposal3D, float] | None:
    """One cluster -> (proposal, best size cost), or None if it is not an object."""
    gz = float(np.median(work_ground_z[sel])) if work_ground_z is not None else None
    box = fit_oriented_box(work[sel], method=cfg.fit_method, min_dim=cfg.min_box_dim, ground_z=gz)
    if box is None:
        return None
    dx, dy, dz = box[3], box[4], box[5]
    if dx > cfg.max_box_length or dy > cfg.max_box_width:
        return None
    if dz > cfg.max_box_height or dz < cfg.min_box_height:
        return None
    ids, cost, swap = size_costs(
        box, tax,
        sensor_origin=cfg.sensor_origin,
        vertical_res_deg=cfg.elevation_res_deg,
        min_dim=cfg.min_box_dim,
    )
    if len(ids) == 0:
        cid, cscore, swapped, best_cost = -1, 0.0, False, 0.0
    else:
        p = np.exp(-0.5 * (cost - cost.min()))
        best = int(np.argmin(cost))
        cid, cscore = int(ids[best]), float(p[best] / p.sum())
        swapped, best_cost = bool(swap[best]), float(cost[best])
    observed = box.copy()
    if cfg.use_size_prior and cid >= 0:
        if swapped:
            box = swap_box_axes(box)
        box = refine_box_with_prior(
            box, cid, tax, sensor_origin=cfg.sensor_origin, min_dim=cfg.min_box_dim
        )
    front = 0
    if tax.get(cid) is not None and tax[cid].name in _ROOF_CUE_CLASSES:
        hint = roof_front_hint(work[sel], box)
        if hint:
            if hint < 0:
                box = box.copy()
                box[6] = (box[6] + 2 * np.pi) % (2 * np.pi) - np.pi  # turn around: yaw + pi, wrapped
            front = 1
    prop = Proposal3D(
        box3d=box,
        n_points=len(sel),
        class_id=cid,
        class_score=cscore,
        score=detection_confidence(len(sel), box),
        point_indices=sel,
        observed_box3d=observed,
        features=cluster_features(work[sel], observed, gz, cfg.sensor_origin,
                                  frame_intensity=frame_intensity),
        front_hint=front,
    )
    return prop, best_cost


def _split_cluster(
    work: np.ndarray,
    work_ground_z: np.ndarray | None,
    sel: np.ndarray,
    whole: tuple[Proposal3D, float] | None,
    cfg: ClusterConfig,
    tax: Taxonomy,
    frame_intensity: float = float("nan"),
) -> list[tuple[Proposal3D, float]] | None:
    """Split a cluster that is really several low objects standing close.

    Motorbikes ride at headways the angular clusterer cannot resolve, so two or
    three of them come out as one blob. Re-clustering the blob's footprint on a
    finer BEV grid separates them, but the same grid also shatters a car whose
    windows return nothing. The split is therefore a model choice: it is kept
    only when the pieces fit their size priors better than the whole does, by
    more than `split_penalty` per extra object. Two halves of a car fit nothing
    better than a car; two motorbikes fit nothing worse than one fused blob.

    Returns the pieces, or None to keep the cluster as it was.
    """
    pts = work[sel]
    if len(sel) < 2 * cfg.min_points:
        return None
    if float(pts[:, 2].max() - pts[:, 2].min()) > cfg.split_max_height:
        return None
    rng = float(np.linalg.norm(pts[:, :2].mean(axis=0) - np.asarray(cfg.sensor_origin[:2])))
    # never finer than the angular step, or a single object falls apart
    cell = max(cfg.split_cell, rng * np.radians(cfg.azimuth_res_deg))
    ij = np.floor(pts[:, :2] / cell).astype(np.int64)
    sub = _label_from_voxel_index(np.c_[ij, np.zeros(len(ij), np.int64)], len(ij), cfg.min_points)
    k = int(sub.max()) + 1 if len(sub) else 0
    if k < 2:
        return None
    pieces = [_fit_cluster(work, work_ground_z, sel[sub == q], cfg, tax, frame_intensity)
              for q in range(k)]
    pieces = [p for p in pieces if p is not None]
    if len(pieces) < 2:
        return None
    whole_cost = whole[1] if whole is not None else np.inf
    split_cost = sum(c for _, c in pieces) + cfg.split_penalty * (len(pieces) - 1)
    return pieces if split_cost < whole_cost else None


FEATURE_NAMES: tuple[str, ...] = (
    "log_points", "log_density", "log_dx", "log_dy", "log_dz", "top_above_ground",
    "bottom_gap", "max_elevation_deg", "min_elevation_deg", "linearity", "planarity",
    "scattering", "normal_z", "edge_fraction", "intensity_ratio", "intensity_spread",
    "log_range",
)


def _frame_intensity(points: np.ndarray) -> float:
    """Median return intensity of the frame, so intensity features are relative.

    Sensors report reflectance on different scales (KITTI 0-1, many others
    0-255); a ratio to the frame median transfers between them.
    """
    if points.shape[1] < 4 or len(points) == 0:
        return float("nan")
    return float(np.median(points[:, 3]))


def cluster_features(
    pts: np.ndarray,
    box3d: np.ndarray,
    ground_z: float | None,
    sensor_origin: tuple[float, float, float] = (0.0, 0.0, 1.8),
    *,
    frame_intensity: float = float("nan"),
) -> np.ndarray:
    """Shape and appearance of one cluster, for telling objects from background.

    Geometry alone cannot do this on real scans: a facade 15 m away is cut by
    the top beam at the height of a truck and fits a truck-sized box. What
    separates them is how the returns are arranged, so the features describe
    that arrangement and nothing about *where* in the street the cluster is.
    The lateral position would score well on one road and fail at the next
    intersection, so it is deliberately absent. Order matches FEATURE_NAMES.
    """
    p = np.asarray(pts, dtype=np.float64)
    xyz = p[:, :3]
    n = len(xyz)
    origin = np.asarray(sensor_origin, dtype=np.float64)
    rel = xyz - origin
    horiz = np.maximum(np.linalg.norm(rel[:, :2], axis=1), 1e-6)
    elev = np.degrees(np.arctan2(rel[:, 2], horiz))
    r_c = float(np.median(horiz))
    gz = float(np.min(xyz[:, 2])) if ground_z is None else float(ground_z)

    cov = np.cov(xyz.T) if n > 3 else np.eye(3) * 1e-6
    evals, evecs = np.linalg.eigh(cov)  # ascending
    l3, l2, l1 = np.maximum(evals, 1e-9)
    normal = evecs[:, 0]

    # share of returns within 15 cm of the fitted rectangle's outline: a car is
    # an L of two faces, a bush fills its footprint
    c, s = np.cos(-box3d[6]), np.sin(-box3d[6])
    local = (xyz[:, :2] - box3d[:2]) @ np.array([[c, -s], [s, c]]).T
    half = np.array([box3d[3], box3d[4]]) / 2.0
    edge = np.min(half[None, :] - np.abs(local), axis=1) < 0.15

    if p.shape[1] >= 4 and np.isfinite(frame_intensity) and frame_intensity > 0:
        inten = p[:, 3] / frame_intensity
        i_ratio, i_spread = float(np.median(inten)), float(np.percentile(inten, 90) - np.percentile(inten, 10))
    else:
        i_ratio, i_spread = 1.0, 0.0

    dx, dy, dz = (max(float(v), 0.05) for v in box3d[3:6])
    return np.array([
        np.log(n),
        np.log(n) + 2.0 * np.log(max(r_c, 1.0)),  # returns per solid angle ~ n * r^2
        np.log(dx), np.log(dy), np.log(dz),
        float(xyz[:, 2].max() - gz),
        float(xyz[:, 2].min() - gz),
        float(elev.max()), float(elev.min()),
        (l1 - l2) / l1, (l2 - l3) / l1, l3 / l1,
        abs(float(normal[2])),
        float(edge.mean()),
        i_ratio, i_spread,
        np.log(max(r_c, 1.0)),
    ], dtype=np.float64)


# a sedan or hatchback carries its roof behind the middle (the bonnet is
# longer than the boot); pickups, vans, trucks and buses do not follow it
_ROOF_CUE_CLASSES = ("car", "taxi")


def roof_front_hint(pts: np.ndarray, box3d: np.ndarray, *, min_points: int = 30,
                    min_span: float = 0.6, min_offset: float = 0.1) -> int:
    """+1 if the box's +x end is the car's front, -1 if it is the back, 0 if unclear.

    The highest returns of a car sit on the cabin roof, which is behind the
    middle of the body on nearly every sedan and hatchback. Measured on human
    nuScenes boxes the roof centroid lies behind the centre for 78% of cars,
    and on unresolved predicted boxes the cue decides 41% of parked cars at 88%
    accuracy. It is only read when the returns cover most of the body length:
    a car seen end-on shows one face, whose top is wherever that face is.
    """
    p = np.asarray(pts, dtype=np.float64)[:, :3]
    x, y, z, length, width, height, yaw = (float(v) for v in box3d)
    c, s = np.cos(-yaw), np.sin(-yaw)
    d = p[:, :2] - (x, y)
    lx = c * d[:, 0] - s * d[:, 1]
    ly = s * d[:, 0] + c * d[:, 1]
    inside = (np.abs(lx) < length / 2 + 0.2) & (np.abs(ly) < width / 2 + 0.2) \
        & (p[:, 2] > z + 0.2) & (p[:, 2] < z + height + 0.3)
    if inside.sum() < min_points:
        return 0
    lx, h = lx[inside], p[inside, 2] - z
    lo, hi = np.percentile(lx, 5), np.percentile(lx, 95)
    if (hi - lo) / max(length, 1e-6) < min_span:
        return 0
    top = h > 0.8 * h.max()
    if top.sum() < 5:
        return 0
    offset = (lx[top].mean() - (lo + hi) / 2) / (length / 2)
    if abs(offset) < min_offset:
        return 0
    return 1 if offset < 0 else -1


def detection_confidence(n_points: int, box3d: np.ndarray) -> float:
    """How sure we are that *something* is here, independent of what it is.

    Keeping this separate from `class_score` matters downstream: a cluster of
    800 returns is a confident detection even when the size prior cannot decide
    between a van and a minibus. Collapsing the two made the tracker discard
    every LiDAR proposal, because a class confidence of 0.25 read as a weak
    detection.
    """
    # saturates around 120 points, which is roughly where an oriented fit stops
    # improving with more returns
    support = 1.0 - np.exp(-n_points / 60.0)
    dx, dy, dz = float(box3d[3]), float(box3d[4]), float(box3d[5])
    plausible = 1.0 if (0.3 <= dx <= 20 and 0.2 <= dy <= 4 and 0.3 <= dz <= 5) else 0.4
    return float(np.clip(0.25 + 0.75 * support * plausible, 0.0, 1.0))


def refine_box_with_prior(
    box3d: np.ndarray,
    class_id: int,
    taxonomy: Taxonomy | None = None,
    *,
    sensor_origin: tuple[float, float, float] = (0.0, 0.0, 1.8),
    max_growth: float = 2.5,
    min_dim: float = 0.25,
) -> np.ndarray:
    """Extend an under-observed box to its class prior, away from the sensor.

    A LiDAR sees one or two faces of a vehicle. Fitting a box to those returns
    gives the right *near* face and a badly truncated extent: a car observed
    from behind fits as ~1.6 m long instead of 4.4 m. The near face is the part
    that is actually measured, so the fix is to pin it and grow the box into the
    occluded volume until it matches the class prior.

    This is the single largest source of 3D IoU on real scans - without it, box
    centres sit roughly a metre toward the sensor on every vehicle.
    """
    tax = taxonomy or default_taxonomy()
    cdef = tax.get(class_id)
    if cdef is None or cdef.size_prior is None:
        return box3d
    prior = np.array(cdef.size_prior, dtype=np.float64)
    out = np.array(box3d, dtype=np.float64)
    dx, dy, dz = out[3], out[4], out[5]

    def target(obs: float, want: float) -> float:
        if obs >= want:
            return obs
        if obs <= min_dim * 1.2:
            # a single visible face carries no depth at all; capping growth at
            # a multiple of the clamped 0.25 m would leave a sliver
            return want
        return min(want, obs * max_growth)

    target_dx = target(dx, prior[0])
    target_dy = target(dy, prior[1])
    if target_dx <= dx and target_dy <= dy:
        return out

    yaw = out[6]
    c, s = np.cos(yaw), np.sin(yaw)
    axis_long = np.array([c, s])
    axis_short = np.array([-s, c])
    to_sensor = np.array(sensor_origin[:2]) - out[:2]
    n = np.linalg.norm(to_sensor)
    if n < 1e-6:
        return out
    to_sensor /= n

    # grow along each axis only in the direction pointing away from the sensor
    grow_long = target_dx - dx
    grow_short = target_dy - dy
    sign_long = -np.sign(float(axis_long @ to_sensor)) or 1.0
    sign_short = -np.sign(float(axis_short @ to_sensor)) or 1.0
    out[:2] += axis_long * (grow_long / 2.0) * sign_long
    out[:2] += axis_short * (grow_short / 2.0) * sign_short
    out[3] = target_dx
    out[4] = target_dy
    if dz < prior[2]:
        out[5] = min(prior[2], dz * max_growth)
    return out


def classify_by_size(box3d: np.ndarray, taxonomy: Taxonomy | None = None) -> tuple[int, float]:
    """Size-prior classification. Returns (class_id, confidence).

    Thin wrapper over `classify_partial_box` for callers that only need the
    class; see there for the observation model.
    """
    cid, conf, _ = classify_partial_box(box3d, taxonomy)
    return cid, conf


# Log-ratio tolerances of the observation model, which depend on which way an
# extent runs. Across the line of sight the near face is measured directly, so
# it is tight both ways. Along it the far half of the object is self-occluded
# (short readings are expected) and merges with whatever stands behind (long
# readings happen too).
_SIGMA_OVER_ACROSS = 0.1
_SIGMA_OVER_ALONG = 0.25
_SIGMA_UNDER_ACROSS = 0.25
_SIGMA_UNDER_ALONG = 0.65
_PRIOR_WEIGHT = 0.25


def classify_partial_box(
    box3d: np.ndarray,
    taxonomy: Taxonomy | None = None,
    *,
    class_id: int | None = None,
    sensor_origin: tuple[float, float, float] = (0.0, 0.0, 1.8),
    vertical_res_deg: float = 2.2,
    min_dim: float = 0.25,
) -> tuple[int, float, bool]:
    """Classify a fitted box as a *partial* view. Returns (class_id, conf, swapped).

    A LiDAR box is a lower bound on the object, not a measurement of it, and a
    symmetric nearest-prior match gets three things wrong because of that:

    - A truck 50 m ahead shows only its tail: a 2.0 x 0.25 m sliver. Matched
      symmetrically that is a `barrier`. Here extents below the prior cost
      little, extents above it cost a lot.
    - That sliver's long side is the truck's *width*. Each class is scored under
      both assignments of the observed footprint to (length, width), and
      `swapped` reports when the end-face reading won, so the caller can turn
      the heading by 90 degrees.
    - Height is unobservable between beams: at 50 m and 2.2 degrees the gap is
      ~1.9 m, so a 3 m truck legitimately reads as 1.3 m. Height deficits within
      the beam gap are free.

    A frequency prior from the taxonomy breaks the ties that geometry cannot,
    such as a motorbike against a vendor cart of the same size. Pass `class_id`
    to keep the class fixed and only resolve the orientation.
    """
    ids, cost, swapped = size_costs(
        box3d, taxonomy, class_id=class_id, sensor_origin=sensor_origin,
        vertical_res_deg=vertical_res_deg, min_dim=min_dim,
    )
    if len(ids) == 0:
        return (-1 if class_id is None else int(class_id)), 0.0, False
    logits = -0.5 * cost
    logits -= logits.max()
    p = np.exp(logits)
    p /= p.sum()
    best = int(np.argmax(p))
    return int(ids[best]), float(p[best]), bool(swapped[best])


def size_costs(
    box3d: np.ndarray,
    taxonomy: Taxonomy | None = None,
    *,
    class_id: int | None = None,
    sensor_origin: tuple[float, float, float] = (0.0, 0.0, 1.8),
    vertical_res_deg: float = 2.2,
    min_dim: float = 0.25,
    prior_weight: float = _PRIOR_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class (ids, cost, swapped) under the partial-view model.

    `cost` is a -2 log posterior up to a shared constant, frequency prior
    included, so it is comparable across boxes as well as across classes: the
    cluster splitter uses that to ask whether two boxes explain the points
    better than one. `prior_weight=0` leaves the geometry alone, for callers
    that already know the class from elsewhere.
    """
    tax = taxonomy or default_taxonomy()
    cands = [c for c in tax if c.size_prior and (class_id is None or c.id == class_id)]
    if not cands:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0, bool)
    ids = np.array([c.id for c in cands])
    priors = np.array([c.size_prior for c in cands], dtype=np.float64)
    all_freq = np.array([max(c.frequency, 1e-6) for c in tax if c.size_prior], dtype=np.float64)
    freq = np.array([max(c.frequency, 1e-6) for c in cands], dtype=np.float64)

    dx, dy, dz = (max(float(v), 0.05) for v in box3d[3:6])
    ray = np.asarray(box3d[:2], dtype=np.float64) - np.asarray(sensor_origin[:2], dtype=np.float64)
    rng = float(np.linalg.norm(ray))
    ray = ray / rng if rng > 1e-6 else np.array([1.0, 0.0])
    beam_gap = rng * np.tan(np.radians(vertical_res_deg))
    yaw = float(box3d[6])
    # |cos| between each box axis and the line of sight: 0 = seen face-on
    los_x = abs(np.cos(yaw) * ray[0] + np.sin(yaw) * ray[1])
    los_y = abs(-np.sin(yaw) * ray[0] + np.cos(yaw) * ray[1])

    def horizontal(obs: float, prior: np.ndarray, los: float) -> np.ndarray:
        r = np.log(obs / prior)
        sigma_under = _SIGMA_UNDER_ACROSS + (_SIGMA_UNDER_ALONG - _SIGMA_UNDER_ACROSS) * los
        sigma_over = _SIGMA_OVER_ACROSS + (_SIGMA_OVER_ALONG - _SIGMA_OVER_ACROSS) * los
        cost = np.where(r > 0, r / sigma_over, r / sigma_under) ** 2
        if obs <= min_dim * 1.2:
            # one face seen: the depth extent is unobserved, not small
            cost = np.where(r > 0, cost, 0.0)
        return cost

    along = horizontal(dx, priors[:, 0], los_x) + horizontal(dy, priors[:, 1], los_y)
    across = horizontal(dx, priors[:, 1], los_x) + horizontal(dy, priors[:, 0], los_y)
    h_over = np.maximum(np.log(dz / priors[:, 2]), 0.0) / _SIGMA_OVER_ALONG
    h_under = np.maximum(np.log(priors[:, 2] / (dz + beam_gap)), 0.0) / _SIGMA_UNDER_ACROSS
    cost = np.minimum(along, across) + h_over**2 + h_under**2

    # the prior is tempered so a rough frequency table nudges ties instead of
    # overruling clear geometry
    cost = cost - 2.0 * prior_weight * np.log(freq / all_freq.sum())
    return ids, cost, across < along


def swap_box_axes(box3d: np.ndarray) -> np.ndarray:
    """Same footprint, heading turned 90 degrees: the observed long side is the width."""
    out = np.array(box3d, dtype=np.float64)
    out[3], out[4] = out[4], out[3]
    out[6] = (out[6] + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
    return out
