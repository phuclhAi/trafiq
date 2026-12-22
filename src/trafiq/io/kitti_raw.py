"""Import a KITTI raw drive: real camera frames, real LiDAR, human 3D labels.

The synthetic scene is a correctness oracle; KITTI raw is the first contact
with a real sensor. One drive (``2011_09_26_drive_XXXX_sync``) carries:

* ``image_02/data/*.png`` - the rectified left colour camera,
* ``velodyne_points/data/*.bin`` - HDL-64E sweeps, float32 x y z reflectance,
* ``tracklet_labels.xml`` - human 3D boxes with track ids,
* ``oxts/data/*.txt`` - GPS/IMU, read into each frame's ego pose so boxes can
  be tracked in the world frame (heading from motion, one size per track),

and the date folder above it carries ``calib_velo_to_cam.txt`` and
``calib_cam_to_cam.txt``.

Coordinates stay in KITTI's native velodyne frame (X forward, Y left, Z up,
origin *at the sensor*, so the road sits near z = -1.73). Nothing is shifted:
the files a reviewer opens in CVAT are the original KITTI files. The labeler
is told where the sensor is through ``cluster.sensor_origin`` instead (see
``configs/kitti_raw.yaml``).

Tracklet poses give the centre of the box's *bottom* face, which is trafiq's
convention too, so boxes copy across unchanged.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

from trafiq.core.types import (
    FLAG_HUMAN,
    FLAG_OCCLUDED,
    FLAG_TRUNCATED,
    Calibration,
    Frame,
    InstanceTable,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy

# KITTI tracklet class -> trafiq class. Tram and Misc have no counterpart and
# are left out of the ground truth rather than forced into a wrong class.
KITTI_CLASS_MAP: dict[str, str] = {
    "Car": "car",
    "Van": "van",
    "Truck": "truck",
    "Pedestrian": "pedestrian",
    "Person_sitting": "pedestrian",
    "Cyclist": "bicycle",
}

# tracklet truncation states; 2 (out of image) and 3 (behind the camera) have
# no image evidence and are not labeled in KITTI's own camera benchmarks
_TRUNC_OUT_OF_IMAGE = 2


def _read_calib_file(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        try:
            out[key.strip()] = np.array([float(v) for v in val.split()], dtype=np.float64)
        except ValueError:
            continue  # calib_time and other non-numeric entries
    return out


def read_calibration(calib_dir: str | Path, camera: int = 2) -> Calibration:
    """Velodyne -> rectified camera `camera`, as trafiq's (K, lidar2cam)."""
    calib_dir = Path(calib_dir)
    v2c = _read_calib_file(calib_dir / "calib_velo_to_cam.txt")
    c2c = _read_calib_file(calib_dir / "calib_cam_to_cam.txt")

    tr = np.eye(4)
    tr[:3, :3] = v2c["R"].reshape(3, 3)
    tr[:3, 3] = v2c["T"]
    r_rect = np.eye(4)
    r_rect[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
    p = c2c[f"P_rect_{camera:02d}"].reshape(3, 4)
    K = p[:, :3].copy()
    # P = K [I | b]: the 4th column is the baseline of this camera relative to
    # camera 0, folded into the extrinsics so trafiq's K stays a pure intrinsic
    offset = np.eye(4)
    offset[:3, 3] = np.linalg.solve(K, p[:, 3])
    size = c2c.get(f"S_rect_{camera:02d}")
    image_size = (int(size[0]), int(size[1])) if size is not None else None
    return Calibration(K=K, lidar2cam=offset @ r_rect @ tr, image_size=image_size)


def _rigid(path: Path) -> np.ndarray:
    m = _read_calib_file(path)
    out = np.eye(4)
    out[:3, :3] = m["R"].reshape(3, 3)
    out[:3, 3] = m["T"]
    return out


def read_oxts_poses(drive_dir: str | Path, calib_dir: str | Path | None = None) -> list[np.ndarray] | None:
    """World-from-velodyne pose per frame, from the drive's OXTS records.

    The GPS position goes through the devkit's Mercator projection (scale
    fixed at the first frame's latitude), the attitude is yaw-pitch-roll of
    the IMU, and calib_imu_to_velo.txt moves it onto the LiDAR. Poses are
    relative to the first frame, which keeps world coordinates small.
    Returns None when the drive has no oxts folder.
    """
    drive = Path(drive_dir)
    files = sorted((drive / "oxts" / "data").glob("*.txt"))
    calib_dir = Path(calib_dir) if calib_dir else drive.parent
    if not files or not (calib_dir / "calib_imu_to_velo.txt").exists():
        return None
    velo_from_imu = _rigid(calib_dir / "calib_imu_to_velo.txt")
    imu_from_velo = np.linalg.inv(velo_from_imu)
    earth = 6378137.0
    scale = None
    poses = []
    for f in files:
        lat, lon, alt, roll, pitch, yaw = (float(v) for v in f.read_text().split()[:6])
        if scale is None:
            scale = np.cos(np.radians(lat))
        tx = scale * np.radians(lon) * earth
        ty = scale * earth * np.log(np.tan(np.radians(90.0 + lat) / 2.0))
        cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        world_from_imu = np.eye(4)
        world_from_imu[:3, :3] = rz @ ry @ rx
        world_from_imu[:3, 3] = (tx, ty, alt)
        poses.append(world_from_imu @ imu_from_velo)
    first = np.linalg.inv(poses[0])
    return [first @ q for q in poses]


def read_timestamps(path: Path) -> list[float] | None:
    """Seconds since the first line of a KITTI timestamps.txt."""
    if not path.exists():
        return None
    stamps = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        day, frac = (line.split(".") + ["0"])[:2]
        t = datetime.strptime(day, "%Y-%m-%d %H:%M:%S").timestamp() + float("0." + frac)
        stamps.append(t)
    return [t - stamps[0] for t in stamps] if stamps else None


def read_tracklets(
    path: str | Path,
    taxonomy: Taxonomy | None = None,
    *,
    n_frames: int | None = None,
    keep_out_of_image: bool = False,
) -> InstanceTable:
    """Parse ``tracklet_labels.xml`` into a ground-truth table (3D boxes only)."""
    tax = taxonomy or default_taxonomy()
    root = ET.parse(Path(path)).getroot()
    out = InstanceTable()
    for tid, item in enumerate(root.iter("item")):
        kind = item.findtext("objectType")
        if kind is None:  # pose items are also <item>; tracklets carry objectType
            continue
        name = KITTI_CLASS_MAP.get(kind.strip())
        if name is None or name not in tax:
            continue
        cid = tax[name].id
        h, w, l = (float(item.findtext(k)) for k in ("h", "w", "l"))
        first = int(item.findtext("first_frame"))
        poses = item.find("poses")
        if poses is None:
            continue
        for k, pose in enumerate(p for p in poses if p.tag == "item"):
            frame = first + k
            if n_frames is not None and frame >= n_frames:
                break
            trunc = int(float(pose.findtext("truncation", "0")))
            if trunc >= _TRUNC_OUT_OF_IMAGE and not keep_out_of_image:
                continue
            tx, ty, tz, rz = (float(pose.findtext(k)) for k in ("tx", "ty", "tz", "rz"))
            occl = int(float(pose.findtext("occlusion", "0")))
            flags = FLAG_HUMAN
            if occl >= 1:
                flags |= FLAG_OCCLUDED
            if trunc == 1:
                flags |= FLAG_TRUNCATED
            out.append(frame_idx=frame, class_id=cid, box=np.zeros(4, np.float32), score=1.0,
                       track_id=tid, flags=flags, box3d=[tx, ty, tz, l, w, h, rz])
    out.meta["source"] = "kitti_tracklets"
    return out


def import_kitti_raw(
    drive_dir: str | Path,
    out_dir: str | Path,
    *,
    calib_dir: str | Path | None = None,
    camera: int = 2,
    taxonomy: Taxonomy | None = None,
):
    """Write a trafiq dataset (frames.json + ground_truth.npz) for one drive.

    The frames point at the original KITTI files instead of copying ~600 MB;
    paths are stored relative to `out_dir` when both live on the same drive.
    """
    from trafiq.io.dataset import Dataset
    from trafiq.io.readers import read_image_size
    from trafiq.labeling.lift import lift_3d_to_2d

    drive = Path(drive_dir).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    calib = read_calibration(Path(calib_dir) if calib_dir else drive.parent, camera)

    clouds = sorted((drive / "velodyne_points" / "data").glob("*.bin"))
    if not clouds:
        raise FileNotFoundError(f"no velodyne_points/data/*.bin under {drive}")
    img_dir = drive / f"image_{camera:02d}" / "data"

    def rel(p: Path) -> str:
        try:
            return Path(os.path.relpath(p, out)).as_posix()
        except ValueError:  # different Windows drive letters
            return p.as_posix()

    poses = read_oxts_poses(drive, calib_dir)
    if poses is not None and len(poses) != len(clouds):
        poses = None  # a partial oxts folder cannot be aligned with the sweeps
    stamps = read_timestamps(drive / "velodyne_points" / "timestamps.txt")
    if stamps is None or len(stamps) != len(clouds):
        stamps = [0.1 * i for i in range(len(clouds))]  # the HDL-64E spins at 10 Hz
    frames = []
    for i, pc in enumerate(clouds):
        img = img_dir / f"{pc.stem}.png"
        w, h = read_image_size(img) if img.exists() else (calib.image_size or (0, 0))
        frames.append(Frame(index=i, image_path=rel(img) if img.exists() else None,
                            points_path=rel(pc), scene_id=drive.name, calib=calib,
                            width=w, height=h, timestamp=stamps[i],
                            tags={"traffic": "right"},  # Karlsruhe
                            ego_pose=poses[i] if poses is not None else None))
    ds = Dataset(frames, root=out, name=drive.name)
    ds.save()

    tracklets = drive / "tracklet_labels.xml"
    if tracklets.exists():
        gt = read_tracklets(tracklets, taxonomy, n_frames=len(frames))
        if len(gt) and frames[0].width:
            # 2D ground truth is the projection of the human 3D box; KITTI raw
            # has no hand-drawn 2D boxes
            lift_3d_to_2d(gt, calib, frames[0].width, frames[0].height)
        gt.to_npz(out / "ground_truth.npz")
    return Dataset.from_frames_json(out / "frames.json", name=drive.name)
