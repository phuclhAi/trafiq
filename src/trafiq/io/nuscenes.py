"""Import nuScenes: a six-camera surround rig, a 32-beam LiDAR, 360-degree labels.

KITTI's cameras all face forward, so anything beside or behind the vehicle has
no image evidence. nuScenes has CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT,
CAM_BACK, CAM_BACK_LEFT and CAM_BACK_RIGHT around a LIDAR_TOP, with 3D boxes
for every object in range - which is what labeling all around the vehicle
needs.

The tables are read directly (no nuscenes-devkit), keyframes only. Per sample:

* the sweep is moved into the *ego frame at the LiDAR timestamp* - X forward,
  Y left, Z up, origin on the road under the rear axle - and written as a
  KITTI-style float32 x y z intensity ``.bin``, the layout trafiq and CVAT both
  read; returns from the ego vehicle's own body are cropped;
* each camera's extrinsics go *through the world frame*: the cameras fire as
  the LiDAR sweeps past them, up to ~40 ms apart, and at 10 m/s skipping the
  ego-motion correction shifts a projection by 0.4 m;
* annotations (global frame, box centre) become trafiq boxes (ego frame,
  bottom face, length along heading); boxes with no LiDAR return are dropped,
  as in the nuScenes detection benchmark.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from trafiq.core.types import (
    FLAG_HUMAN,
    FLAG_OCCLUDED,
    Calibration,
    CameraView,
    Frame,
    InstanceTable,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")

# nuScenes category -> trafiq class. Unlisted categories (trailer, debris,
# pushable objects, bicycle racks) are left out of the ground truth.
NUSCENES_CLASS_MAP: dict[str, str] = {
    "vehicle.car": "car",
    "vehicle.emergency.police": "car",
    "vehicle.emergency.ambulance": "van",
    "vehicle.truck": "truck",
    "vehicle.bus.rigid": "bus",
    "vehicle.bus.bendy": "bus",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorbike",
    "vehicle.bicycle": "bicycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.wheelchair": "pedestrian",
    "human.pedestrian.stroller": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "movable_object.barrier": "barrier",
    "movable_object.trafficcone": "traffic_cone",
    "animal": "animal",
}

# the ego vehicle (Renault Zoe) around the rear-axle origin, with a margin
_EGO_BODY = (-1.2, 4.0, -1.2, 1.2)


def quat_to_matrix(q) -> np.ndarray:
    """nuScenes quaternion (w, x, y, z) -> 3x3 rotation."""
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _transform(rotation, translation) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = quat_to_matrix(rotation)
    t[:3, 3] = np.asarray(translation, dtype=np.float64)
    return t


class _Tables:
    def __init__(self, root: Path, version: str) -> None:
        def load(name):
            return json.loads((root / version / f"{name}.json").read_text(encoding="utf-8"))

        self.sample = {r["token"]: r for r in load("sample")}
        self.scene = load("scene")
        logs = {r["token"]: r for r in load("log")} if (root / version / "log.json").exists() else {}
        # Singapore drives on the left, Boston on the right
        self.traffic = {s["token"]: ("left" if logs.get(s["log_token"], {}).get("location", "")
                                     .startswith("singapore") else "right")
                        for s in self.scene if s.get("log_token") in logs}
        self.ego = {r["token"]: r for r in load("ego_pose")}
        self.calib = {r["token"]: r for r in load("calibrated_sensor")}
        sensor = {r["token"]: r["channel"] for r in load("sensor")}
        self.channel = {tok: sensor[c["sensor_token"]] for tok, c in self.calib.items()}
        self.instance = {r["token"]: r for r in load("instance")}
        self.category = {r["token"]: r["name"] for r in load("category")}
        self.visibility = {r["token"]: r["level"] for r in load("visibility")}
        self.data: dict[str, dict[str, dict]] = defaultdict(dict)
        for r in load("sample_data"):
            if r["is_key_frame"]:
                self.data[r["sample_token"]][self.channel[r["calibrated_sensor_token"]]] = r
        self.ann: dict[str, list[dict]] = defaultdict(list)
        for r in load("sample_annotation"):
            self.ann[r["sample_token"]].append(r)

    def ego_to_world(self, sd: dict) -> np.ndarray:
        e = self.ego[sd["ego_pose_token"]]
        return _transform(e["rotation"], e["translation"])

    def sensor_to_ego(self, sd: dict) -> np.ndarray:
        c = self.calib[sd["calibrated_sensor_token"]]
        return _transform(c["rotation"], c["translation"])


def import_nuscenes(
    root: str | Path,
    out_dir: str | Path,
    *,
    version: str = "v1.0-mini",
    scenes: list[str] | None = None,
    taxonomy: Taxonomy | None = None,
):
    """Write a trafiq dataset (frames.json, lidar/*.bin, ground_truth.npz).

    Camera images stay where nuScenes put them; frames reference them by
    relative path. Returns the dataset.
    """
    from trafiq.io.dataset import Dataset
    from trafiq.labeling.lift import assign_views

    root = Path(root).resolve()
    out = Path(out_dir).resolve()
    (out / "lidar").mkdir(parents=True, exist_ok=True)
    tax = taxonomy or default_taxonomy()
    tb = _Tables(root, version)

    def rel(p: Path) -> str:
        try:
            return Path(os.path.relpath(p, out)).as_posix()
        except ValueError:
            return p.as_posix()

    frames: list[Frame] = []
    gt = InstanceTable()
    instance_ids: dict[str, int] = {}
    for scene in tb.scene:
        if scenes and scene["name"] not in scenes:
            continue
        tok = scene["first_sample_token"]
        while tok:
            sample = tb.sample[tok]
            data = tb.data[tok]
            lidar_sd = data["LIDAR_TOP"]
            ego_l = tb.ego_to_world(lidar_sd)
            idx = len(frames)

            # sweep -> ego frame, ego body cropped, KITTI-style 4-float .bin
            raw = np.fromfile(root / lidar_sd["filename"], dtype=np.float32).reshape(-1, 5)
            lid2ego = tb.sensor_to_ego(lidar_sd)
            xyz = raw[:, :3] @ lid2ego[:3, :3].T + lid2ego[:3, 3]
            x0, x1, y0, y1 = _EGO_BODY
            body = (xyz[:, 0] > x0) & (xyz[:, 0] < x1) & (xyz[:, 1] > y0) & (xyz[:, 1] < y1)
            pts = np.c_[xyz, raw[:, 3]][~body].astype(np.float32)
            pts_path = out / "lidar" / f"{idx:06d}.bin"
            pts.tofile(pts_path)

            views = []
            for cam in CAMERAS:
                sd = data.get(cam)
                if sd is None:
                    continue
                cal = tb.calib[sd["calibrated_sensor_token"]]
                cam2ego = _transform(cal["rotation"], cal["translation"])
                # points live in the ego frame at the LiDAR time; the camera
                # saw the world from where the vehicle was at *its* time
                lidar2cam = np.linalg.inv(cam2ego) @ np.linalg.inv(tb.ego_to_world(sd)) @ ego_l
                calib = Calibration(K=np.asarray(cal["camera_intrinsic"], dtype=np.float64),
                                    lidar2cam=lidar2cam, image_size=(sd["width"], sd["height"]))
                views.append(CameraView(cam, rel(root / sd["filename"]), calib,
                                        sd["width"], sd["height"]))
            primary = views[0]
            frames.append(Frame(
                index=idx, image_path=primary.image_path, points_path=rel(pts_path),
                timestamp=lidar_sd["timestamp"] / 1e6, scene_id=scene["name"],
                calib=primary.calib, width=primary.width, height=primary.height,
                tags={"camera": primary.name,
                      **({"traffic": tb.traffic[scene["token"]]} if scene["token"] in tb.traffic else {})},
                cameras=views[1:], ego_pose=ego_l,
            ))

            world2ego = np.linalg.inv(ego_l)
            start = len(gt)
            for a in tb.ann[tok]:
                if a["num_lidar_pts"] < 1:
                    continue
                cat = tb.category[tb.instance[a["instance_token"]]["category_token"]]
                name = NUSCENES_CLASS_MAP.get(cat)
                if name is None or name not in tax:
                    continue
                c = world2ego @ np.r_[np.asarray(a["translation"], dtype=np.float64), 1.0]
                r = world2ego[:3, :3] @ quat_to_matrix(a["rotation"])
                w, l, h = (float(v) for v in a["size"])
                yaw = float(np.arctan2(r[1, 0], r[0, 0]))
                flags = FLAG_HUMAN
                if tb.visibility.get(a["visibility_token"], "v80-100") in ("v0-40", "v40-60"):
                    flags |= FLAG_OCCLUDED
                tid = instance_ids.setdefault(a["instance_token"], len(instance_ids))
                gt.append(frame_idx=idx, class_id=tax[name].id, box=np.zeros(4, np.float32),
                          score=1.0, track_id=tid, flags=flags,
                          box3d=[c[0], c[1], c[2] - h / 2.0, l, w, h, yaw])
            rows = np.arange(start, len(gt))
            if len(rows):
                # 2D ground truth: the projection of the human 3D box in the
                # camera that sees most of it
                assign_views(gt, rows, [(i, v, None) for i, v in enumerate(frames[-1].views())],
                             gt.box3d[rows])
            tok = sample["next"]

    ds = Dataset(frames, root=out, name=out.name)
    ds.save()
    gt.meta["source"] = f"nuscenes {version}"
    gt.to_npz(out / "ground_truth.npz")
    return Dataset.from_frames_json(out / "frames.json", name=out.name)
