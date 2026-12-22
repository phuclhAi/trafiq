"""Synthetic traffic scene generator with exact 2D+3D ground truth.

This exists for three reasons, all practical:

1. **The pipeline needs a correctness oracle.** Auto-labeling quality is
   meaningless without ground truth. Here the GT is exact by construction, so
   `trafiq eval` measures real AP rather than model-vs-model agreement.
2. **Nothing else should be required to run the tool.** A new user with no
   dataset and no GPU can still execute every stage end to end.
3. **The class mix is Vietnamese.** Scenes default to ~65% motorbikes at close
   headway, which is the regime where NMS, tracking and occlusion handling
   actually break. A KITTI-like scene of well-separated cars hides those bugs.

The renderer is a small painter's-algorithm rasterizer: vehicles are cuboids,
projected with the real camera matrix, depth-sorted and filled. That is enough
for geometry-correct boxes, masks and LiDAR returns; it is not, and does not
try to be, photorealistic.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trafiq.core import rle
from trafiq.core.geometry import box3d_corners
from trafiq.core.types import Calibration, Frame, InstanceTable
from trafiq.taxonomy import Taxonomy, default_taxonomy

# Class mix for an urban Vietnamese arterial road at daytime.
VN_CLASS_MIX: dict[str, float] = {
    "motorbike": 0.58,
    "car": 0.14,
    "truck": 0.06,
    "bus": 0.04,
    "van": 0.04,
    "bicycle": 0.04,
    "xe_ba_gac": 0.03,
    "pedestrian": 0.03,
    "cyclo": 0.02,
    "minibus": 0.02,
}


@dataclass(slots=True)
class SceneConfig:
    n_frames: int = 20
    width: int = 960
    height: int = 540
    fov_deg: float = 75.0
    n_vehicles: int = 26
    road_half_width: float = 9.0
    max_depth: float = 70.0
    # A data-collection rig uses a high-line sensor; 32 beams is a
    # perception-grade sensor and leaves too few returns to label from.
    lidar_beams: int = 64
    lidar_points_per_beam: int = 1200
    night: bool = False
    rain: bool = False
    seed: int = 0
    fps: float = 10.0
    class_mix: dict[str, float] | None = None


@dataclass(slots=True)
class _Actor:
    class_name: str
    track_id: int
    x: float          # lateral, +right
    z: float          # forward depth
    y: float          # ground height (bottom of the box), +down in camera frame
    lwh: tuple[float, float, float]
    yaw: float
    speed: float
    color: tuple[int, int, int]


@dataclass(slots=True)
class _Silhouette:
    """A cuboid's amodal coverage, stored as a window instead of a full frame."""

    x0: int
    y0: int
    x1: int
    y1: int
    mask: np.ndarray


class SyntheticScene:
    """Generates frames, ground truth and LiDAR for one synthetic sequence."""

    def __init__(self, cfg: SceneConfig | None = None, taxonomy: Taxonomy | None = None) -> None:
        self.cfg = cfg or SceneConfig()
        self.tax = taxonomy or default_taxonomy()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.calib = Calibration.pinhole(self.cfg.width, self.cfg.height, self.cfg.fov_deg)
        # Camera is 1.4 m above the road, looking down +Z. In camera coords +Y
        # is down, so the road plane sits at y = +1.4.
        self.cam_height = 1.4
        self.actors: list[_Actor] = self._spawn_actors()
        # The road, sky and lane markings never change, so pay for them once.
        self._bg_cache: np.ndarray | None = None

    # -- world ---------------------------------------------------------------

    def _spawn_actors(self) -> list[_Actor]:
        mix = self.cfg.class_mix or VN_CLASS_MIX
        names = list(mix)
        probs = np.array([mix[n] for n in names], dtype=np.float64)
        probs /= probs.sum()
        actors: list[_Actor] = []
        for tid in range(self.cfg.n_vehicles):
            name = str(self.rng.choice(names, p=probs))
            cdef = self.tax[name]
            l, w, h = cdef.size_prior or (4.0, 1.8, 1.5)
            jitter = self.rng.normal(1.0, 0.06, 3)
            l, w, h = float(l * jitter[0]), float(w * jitter[1]), float(h * jitter[2])
            # motorbikes and pedestrians use the whole width including shoulders
            lane_span = self.cfg.road_half_width * (1.15 if name in ("motorbike", "bicycle", "pedestrian", "cyclo") else 0.85)
            x = float(self.rng.uniform(-lane_span, lane_span))
            z = float(self.rng.uniform(4.0, self.cfg.max_depth))
            oncoming = x < 0
            base_speed = {"motorbike": 8.0, "bicycle": 4.0, "pedestrian": 1.2, "cyclo": 3.0}.get(name, 10.0)
            speed = float(self.rng.normal(base_speed, base_speed * 0.25))
            yaw = (math.pi if oncoming else 0.0) + float(self.rng.normal(0, 0.06))
            actors.append(
                _Actor(
                    class_name=name,
                    track_id=tid,
                    x=x,
                    z=z,
                    y=self.cam_height,
                    lwh=(l, w, h),
                    yaw=yaw,
                    speed=speed if not oncoming else -speed,
                    color=cdef.color,
                )
            )
        return actors

    def _advance(self, dt: float) -> None:
        for a in self.actors:
            a.z += a.speed * dt
            a.x += float(self.rng.normal(0, 0.05))  # lane wander
            if a.z > self.cfg.max_depth:
                a.z -= self.cfg.max_depth - 3.0
            if a.z < 3.0:
                a.z += self.cfg.max_depth - 3.0

    # -- geometry ------------------------------------------------------------

    def _actor_box3d(self, a: _Actor) -> np.ndarray:
        """(7,) in camera coords, with z the *bottom* of the box.

        Camera frame here is x-right, y-down, z-forward, and our Box3D convention
        stores (x, y, z, dx, dy, dz, yaw) in a z-up frame, so we hand back the
        LiDAR-style frame: X forward, Y left, Z up.
        """
        l, w, h = a.lwh
        # camera -> lidar-style: X=z_cam, Y=-x_cam, Z=cam_height - y
        yaw = float((a.yaw + np.pi) % (2 * np.pi) - np.pi)
        return np.array([a.z, -a.x, 0.0, l, w, h, yaw], dtype=np.float64)

    def _lidar2cam(self) -> np.ndarray:
        """LiDAR (X fwd, Y left, Z up) -> camera (x right, y down, z fwd)."""
        M = np.zeros((4, 4))
        M[0, 1] = -1.0   # cam x = -Y
        M[1, 2] = -1.0   # cam y = -Z
        M[2, 0] = 1.0    # cam z =  X
        M[1, 3] = self.cam_height
        M[3, 3] = 1.0
        return M

    def calibration(self) -> Calibration:
        return Calibration(
            K=self.calib.K.copy(),
            lidar2cam=self._lidar2cam(),
            image_size=(self.cfg.width, self.cfg.height),
        )

    # -- rendering -----------------------------------------------------------

    def render_frame(self, frame_idx: int) -> tuple[np.ndarray, InstanceTable, np.ndarray]:
        """Render one frame. Returns (image HWC uint8, ground truth, lidar points)."""
        cfg = self.cfg
        calib = self.calibration()
        img = self._background().copy()
        depth_buf = np.full((cfg.height, cfg.width), np.inf, dtype=np.float32)
        # Which actor owns each pixel right now. Painting a nearer actor
        # overwrites this, which is what makes occlusion come out exact instead
        # of approximated from bounding-box overlap.
        id_buf = np.full((cfg.height, cfg.width), -1, dtype=np.int32)

        table = InstanceTable()
        # painter's algorithm: far to near
        order = sorted(range(len(self.actors)), key=lambda i: -self.actors[i].z)
        drawn: list[tuple[_Actor, _Silhouette]] = []  # (actor, amodal silhouette)

        for ai in order:
            a = self.actors[ai]
            b3d = self._actor_box3d(a)
            corners_l = box3d_corners(b3d[None, :])[0]  # (8,3) in lidar frame
            hom = np.concatenate([corners_l, np.ones((8, 1))], axis=1)
            cam = hom @ calib.lidar2cam.T
            if (cam[:, 2] <= 0.3).any():
                continue
            uv = cam[:, :3] @ calib.K.T
            uv = uv[:, :2] / uv[:, 2:3]
            if uv[:, 0].max() < 0 or uv[:, 0].min() > cfg.width:
                continue
            if uv[:, 1].max() < 0 or uv[:, 1].min() > cfg.height:
                continue

            silhouette = self._paint_cuboid(
                img, depth_buf, id_buf, len(drawn), uv, cam[:, 2], a.color, a.z
            )
            if silhouette is None:
                continue
            drawn.append((a, silhouette))

        self._emit_instances(table, frame_idx, drawn, id_buf)
        img = self._postprocess(img)
        points = self.render_lidar()
        return img, table, points

    def _background(self) -> np.ndarray:
        if self._bg_cache is not None:
            return self._bg_cache
        cfg = self.cfg
        h, w = cfg.height, cfg.width
        img = np.zeros((h, w, 3), dtype=np.uint8)
        horizon = int(h * 0.42)
        # sky gradient
        sky_top = np.array([60, 70, 90] if cfg.night else [135, 170, 210], dtype=np.float32)
        sky_bot = np.array([90, 95, 110] if cfg.night else [200, 220, 235], dtype=np.float32)
        t = np.linspace(0, 1, horizon, dtype=np.float32)[:, None]
        img[:horizon] = (sky_top[None, :] * (1 - t) + sky_bot[None, :] * t)[:, None, :].astype(np.uint8)
        # road
        road_top = np.array([45, 45, 48] if cfg.night else [110, 110, 112], dtype=np.float32)
        road_bot = np.array([28, 28, 30] if cfg.night else [78, 78, 80], dtype=np.float32)
        t2 = np.linspace(0, 1, h - horizon, dtype=np.float32)[:, None]
        img[horizon:] = (road_top[None, :] * (1 - t2) + road_bot[None, :] * t2)[:, None, :].astype(np.uint8)
        # lane markings, drawn in perspective
        calib = self.calibration()
        for lane_x in (-3.5, 0.0, 3.5):
            for z in np.arange(5.0, self.cfg.max_depth, 4.0):
                seg = np.array([[z, -lane_x, 0.0], [z + 2.0, -lane_x, 0.0]])
                hom = np.concatenate([seg, np.ones((2, 1))], axis=1)
                cam = hom @ calib.lidar2cam.T
                if (cam[:, 2] <= 0.5).any():
                    continue
                uv = cam[:, :3] @ calib.K.T
                uv = uv[:, :2] / uv[:, 2:3]
                _draw_line(img, uv[0], uv[1], (220, 220, 200), width=max(1, int(30 / z)))
        self._bg_cache = img
        return img

    def _paint_cuboid(
        self,
        img: np.ndarray,
        depth_buf: np.ndarray,
        id_buf: np.ndarray,
        actor_slot: int,
        uv: np.ndarray,
        cam_depth: np.ndarray,
        color: tuple[int, int, int],
        z: float,
    ) -> np.ndarray | None:
        """Fill the cuboid's faces, updating the depth and id buffers.

        Returns the *amodal* silhouette - every pixel the cuboid covers,
        including those it lost to a nearer object. The visible mask is read
        back from the id buffer once the whole frame is painted.
        """
        faces = (
            (0, 1, 2, 3),  # bottom
            (4, 5, 6, 7),  # top
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        )
        h, w = img.shape[:2]
        win = _poly_window(uv, h, w)
        if win is None:
            return None
        x0, y0, x1, y1 = win
        silhouette = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        img_win = img[y0:y1, x0:x1]
        depth_win = depth_buf[y0:y1, x0:x1]
        id_win = id_buf[y0:y1, x0:x1]

        # shade each face by its mean depth so the cuboid reads as 3D
        face_order = sorted(faces, key=lambda f: -float(cam_depth[list(f)].mean()))
        base = np.array(color, dtype=np.float32)
        fog = np.clip(1.0 - z / (self.cfg.max_depth * 1.35), 0.25, 1.0)
        for fi, f in enumerate(face_order):
            filled = _fill_convex_window(uv[list(f)], x0, y0, x1, y1)
            if not filled.any():
                continue
            silhouette |= filled
            shade = 0.55 + 0.45 * (fi / max(len(face_order) - 1, 1))
            col = np.clip(base * shade * fog + 18 * (1 - fog), 0, 255).astype(np.uint8)
            face_depth = np.float32(cam_depth[list(f)].mean())
            paint = filled & (face_depth < depth_win)
            if not paint.any():
                continue
            img_win[paint] = col
            depth_win[paint] = face_depth
            id_win[paint] = actor_slot
        if not silhouette.any():
            return None
        return _Silhouette(x0, y0, x1, y1, silhouette)

    def _emit_instances(
        self,
        table: InstanceTable,
        frame_idx: int,
        drawn: list[tuple[_Actor, _Silhouette]],
        id_buf: np.ndarray,
    ) -> None:
        """Turn the painted frame into ground-truth rows.

        Visibility comes from the id buffer, so `occluded` means "this object
        really lost pixels to something in front of it", which is the same
        judgement the Day-2 guideline asks a human annotator to make.
        """
        from trafiq.core.types import FLAG_CLEAR, FLAG_INSIDE, FLAG_OCCLUDED, FLAG_TRUNCATED

        h, w = id_buf.shape
        for slot, (actor, sil) in enumerate(drawn):
            id_win = id_buf[sil.y0 : sil.y1, sil.x0 : sil.x1]
            visible_win = id_win == slot
            n_visible = int(visible_win.sum())
            if n_visible < 12:
                continue  # fully hidden behind traffic; a human would not label it
            full = np.zeros((h, w), dtype=bool)
            full[sil.y0 : sil.y1, sil.x0 : sil.x1] = visible_win
            m = rle.encode(full)
            box = rle.bbox(m)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            visible_ratio = n_visible / max(int(sil.mask.sum()), 1)
            flags = FLAG_OCCLUDED if visible_ratio < 0.92 else FLAG_CLEAR
            truncated = box[0] <= 1 or box[1] <= 1 or box[2] >= w - 1 or box[3] >= h - 1
            flags |= FLAG_TRUNCATED if truncated else FLAG_INSIDE
            table.append(
                frame_idx=frame_idx,
                class_id=self.tax[actor.class_name].id,
                box=box,
                score=1.0,
                track_id=actor.track_id,
                flags=flags,
                box3d=self._actor_box3d(actor),
                mask=m,
            )

    def _postprocess(self, img: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        out = img.astype(np.float32)
        if cfg.rain:
            streaks = self.rng.random(img.shape[:2]) > 0.995
            out[streaks] = np.minimum(out[streaks] + 70, 255)
            out = out * 0.85 + 30
        if cfg.night:
            out = out * 0.55
        # Uniform integer noise rather than Gaussian: visually equivalent as
        # sensor grain at this amplitude, and ~6x cheaper over a 1.5M-pixel frame.
        noise = self.rng.integers(-4, 5, size=img.shape, dtype=np.int16)
        return np.clip(out + noise, 0, 255).astype(np.uint8)

    # -- LiDAR ---------------------------------------------------------------

    def render_lidar(self) -> np.ndarray:
        """Ray-cast a spinning LiDAR against the ground plane and actor cuboids.

        Returns (N, 4): x, y, z, intensity in the same road-level frame the
        3D boxes and `Calibration.lidar2cam` use - X forward, Y left, Z up,
        origin on the road directly below the sensor. Casting happens from the
        sensor at +1.8 m and the result is shifted up at the end, so points and
        labels share one frame.
        """
        cfg = self.cfg
        sensor_h = 1.8
        n_beams = cfg.lidar_beams
        per_beam = cfg.lidar_points_per_beam
        # vertical FOV like a mid-tier 32-line sensor
        elev = np.radians(np.linspace(-24.0, 8.0, n_beams))
        azim = np.linspace(-np.pi / 2.2, np.pi / 2.2, per_beam)
        el, az = np.meshgrid(elev, azim, indexing="ij")
        dirs = np.stack(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1
        )  # (B, A, 3) - kept as a grid so azimuth stays sliceable

        # ground plane at z = -sensor_h
        t_hit = np.full(dirs.shape[:2], np.inf)
        downward = dirs[:, :, 2] < -1e-6
        t_hit[downward] = -sensor_h / dirs[:, :, 2][downward]
        t_hit[t_hit > cfg.max_depth * 1.4] = np.inf
        intensity = np.full(dirs.shape[:2], 0.25, dtype=np.float32)

        for a in self.actors:
            b = self._actor_box3d(a)
            b_sensor = b.copy()
            b_sensor[2] = -sensor_h  # box bottom sits on the road
            # A vehicle subtends a few degrees at range. Testing every ray
            # against every box is ~99% wasted work, so clip to the azimuth
            # columns the box can possibly occupy before intersecting.
            lo, hi = _azimuth_span(b_sensor)
            c0 = int(np.searchsorted(azim, lo, side="left")) - 1
            c1 = int(np.searchsorted(azim, hi, side="right")) + 1
            c0, c1 = max(c0, 0), min(c1, per_beam)
            if c1 <= c0:
                continue
            sub = dirs[:, c0:c1, :].reshape(-1, 3)
            t_box = _ray_box_intersect(sub, b_sensor).reshape(n_beams, c1 - c0)
            window = t_hit[:, c0:c1]
            closer = t_box < window
            window[closer] = t_box[closer]
            intensity[:, c0:c1][closer] = 0.6 + 0.35 * (hash(a.class_name) % 10) / 10.0

        dirs = dirs.reshape(-1, 3)
        t_hit = t_hit.ravel()
        intensity = intensity.ravel()
        valid = np.isfinite(t_hit) & (t_hit > 0.5)
        pts = dirs[valid] * t_hit[valid, None]
        inten = intensity[valid]
        # sensor noise grows with range, as it does on a real unit
        rng_noise = self.rng.normal(0, 0.012, pts.shape) * (1 + np.linalg.norm(pts, axis=1)[:, None] / 40)
        pts = pts + rng_noise
        pts[:, 2] += sensor_h  # sensor frame -> road-level frame
        return np.concatenate([pts, inten[:, None]], axis=1).astype(np.float32)

    # -- dataset writing -----------------------------------------------------

    def write(self, out_dir: str | Path, with_lidar: bool = True, quality: int = 88) -> Path:
        """Materialize the sequence to disk; returns the dataset root."""
        from trafiq.io.readers import encode_image, write_points_bin

        out = Path(out_dir)
        (out / "images").mkdir(parents=True, exist_ok=True)
        if with_lidar:
            (out / "points").mkdir(parents=True, exist_ok=True)

        frames: list[Frame] = []
        gt = InstanceTable()
        calib = self.calibration()
        dt = 1.0 / self.cfg.fps

        for i in range(self.cfg.n_frames):
            img, table, points = self.render_frame(i)
            img_rel = f"images/{i:06d}.jpg"
            (out / img_rel).write_bytes(encode_image(img, quality=quality))
            pts_rel = None
            if with_lidar:
                pts_rel = f"points/{i:06d}.bin"
                write_points_bin(out / pts_rel, points)
            frames.append(
                Frame(
                    index=i,
                    image_path=img_rel,
                    points_path=pts_rel,
                    timestamp=i * dt,
                    scene_id="synth-000",
                    calib=calib,
                    width=self.cfg.width,
                    height=self.cfg.height,
                    tags={"night": self.cfg.night, "rain": self.cfg.rain},
                )
            )
            gt = gt.concat(table)
            self._advance(dt)

        (out / "frames.json").write_text(
            json.dumps([f.to_dict() for f in frames], indent=2), encoding="utf-8"
        )
        gt.meta["taxonomy"] = self.tax.name
        gt.meta["source"] = "synthetic"
        gt.to_npz(out / "ground_truth.npz")
        self.tax.to_yaml(out / "taxonomy.yaml")
        return out


# ---------------------------------------------------------------------------
# Rasterization helpers
# ---------------------------------------------------------------------------


def _poly_window(poly: np.ndarray, h: int, w: int) -> tuple[int, int, int, int] | None:
    """Clipped integer bounding window [x0,y0,x1,y1) of a polygon, or None."""
    pts = np.asarray(poly, dtype=np.float64)
    if len(pts) < 3:
        return None
    x0 = max(0, int(np.floor(pts[:, 0].min())))
    y0 = max(0, int(np.floor(pts[:, 1].min())))
    x1 = min(w, int(np.ceil(pts[:, 0].max())) + 1)
    y1 = min(h, int(np.ceil(pts[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _fill_convex_window(poly: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Rasterize a convex polygon into a window-sized mask, fully vectorized.

    Every polygon here is a cuboid face, so it is convex and each scanline meets
    the boundary exactly twice. That lets the whole fill collapse to a span
    per row (min/max intersection) computed for all rows at once - no Python
    loop over scanlines, which was ~45% of total render time when it was there.
    """
    pts = np.asarray(poly, dtype=np.float64)
    wh, ww = y1 - y0, x1 - x0
    if wh <= 0 or ww <= 0 or len(pts) < 3:
        return np.zeros((max(wh, 0), max(ww, 0)), dtype=bool)

    xs, ys = pts[:, 0] - x0, pts[:, 1] - y0
    xs_n, ys_n = np.roll(xs, -1), np.roll(ys, -1)
    lower = np.minimum(ys, ys_n)
    upper = np.maximum(ys, ys_n)

    rows = np.arange(wh, dtype=np.float64) + 0.5            # (R,)
    hit = (lower[None, :] <= rows[:, None]) & (rows[:, None] < upper[None, :])  # (R,E)

    dy = ys_n - ys
    safe_dy = np.where(np.abs(dy) < 1e-12, 1.0, dy)
    t = (rows[:, None] - ys[None, :]) / safe_dy[None, :]
    xint = xs[None, :] + t * (xs_n - xs)[None, :]           # (R,E)

    span_lo = np.where(hit, xint, np.inf).min(axis=1)
    span_hi = np.where(hit, xint, -np.inf).max(axis=1)
    row_valid = hit.any(axis=1)

    xa = np.ceil(span_lo - 0.5)
    xb = np.floor(span_hi - 0.5)
    cols = np.arange(ww, dtype=np.float64)[None, :]
    canvas = (cols >= xa[:, None]) & (cols <= xb[:, None]) & row_valid[:, None]
    return canvas


def _draw_line(img: np.ndarray, p0: np.ndarray, p1: np.ndarray, color, width: int = 1) -> None:
    h, w = img.shape[:2]
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    if n > 5000:
        return
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    r = max(0, width // 2)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            xi = np.clip((xs + dx).astype(int), 0, w - 1)
            yi = np.clip((ys + dy).astype(int), 0, h - 1)
            inside = (xs + dx >= 0) & (xs + dx < w) & (ys + dy >= 0) & (ys + dy < h)
            img[yi[inside], xi[inside]] = color


def _ray_box_intersect(dirs: np.ndarray, box3d: np.ndarray) -> np.ndarray:
    """Slab-method ray/oriented-box intersection from the origin.

    dirs: (N,3) unit vectors. box3d: (7,). Returns t (inf where no hit).
    """
    cx, cy, cz, dx, dy, dz, yaw = box3d
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    center = np.array([cx, cy, cz + dz / 2.0])
    o = R @ (-center)
    d = dirs @ R.T
    half = np.array([dx, dy, dz]) / 2.0

    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t1 = (-half - o) * inv
        t2 = (half - o) * inv
    lo = np.minimum(t1, t2)
    hi = np.maximum(t1, t2)
    # A ray exactly parallel to a slab gives 0/0 -> nan. Substituting +-inf is
    # the same answer as nanmax/nanmin but roughly 4x faster, and the nan path
    # is hot here because axis-aligned vehicles are the common case.
    np.copyto(lo, -np.inf, where=np.isnan(lo))
    np.copyto(hi, np.inf, where=np.isnan(hi))
    tmin = lo.max(axis=1)
    tmax = hi.min(axis=1)
    hit = (tmax >= np.maximum(tmin, 0)) & (tmin > 0)
    out = np.full(len(dirs), np.inf)
    out[hit] = tmin[hit]
    return out


def _azimuth_span(box3d: np.ndarray) -> tuple[float, float]:
    """Azimuth range (radians) subtended by a box as seen from the origin."""
    corners = box3d_corners(box3d[None, :])[0]
    ang = np.arctan2(corners[:, 1], corners[:, 0])
    lo, hi = float(ang.min()), float(ang.max())
    # A box straddling the +-pi seam would give a bogus [-pi, pi] span; the
    # sensor only sweeps the forward arc, so treat that as "test everything".
    if hi - lo > np.pi:
        return -np.pi, np.pi
    return lo, hi


def make_demo_dataset(
    out_dir: str | Path,
    n_frames: int = 20,
    seed: int = 0,
    n_vehicles: int = 26,
    night: bool = False,
    rain: bool = False,
    with_lidar: bool = True,
) -> Path:
    cfg = SceneConfig(
        n_frames=n_frames, seed=seed, n_vehicles=n_vehicles, night=night, rain=rain
    )
    return SyntheticScene(cfg).write(out_dir, with_lidar=with_lidar)
