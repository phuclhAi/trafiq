"""KITTI 3D object layout: one label_2/*.txt and calib/*.txt per frame.

KITTI remains the format most 3D detection codebases read, so this is the 3D
counterpart to the COCO export. Two conventions have to be converted, and both
are classic sources of silently wrong boxes:

* **Axes.** KITTI labels live in the *camera* frame (x right, y down, z
  forward) with the box origin at the bottom face centre; trafiq stores boxes in
  a LiDAR-style frame (x forward, y left, z up).
* **Dimensions.** KITTI writes `height, width, length` in that order, and its
  `rotation_y` is measured about the camera's y axis, which runs opposite to our
  z-up yaw.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from trafiq.core.geometry import wrap_angle, yaw_to_alpha
from trafiq.core.types import FLAG_OCCLUDED, FLAG_TRUNCATED, Calibration, Frame, InstanceTable
from trafiq.taxonomy import Taxonomy, default_taxonomy

# KITTI's own class vocabulary; anything outside it is written as DontCare.
KITTI_CLASSES = ("Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc")


def box3d_to_kitti(box3d: np.ndarray, lidar2cam: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(x,y,z,dx,dy,dz,yaw) in LiDAR frame -> (camera xyz, ry, alpha)."""
    b = np.asarray(box3d, dtype=np.float64)
    bottom_center = np.array([b[0], b[1], b[2], 1.0])
    cam = (lidar2cam @ bottom_center)[:3]
    # our yaw is CCW about +Z (up); KITTI's rotation_y is about camera +Y (down)
    ry = wrap_angle(-b[6] - np.pi / 2.0)
    alpha = float(yaw_to_alpha(np.array([ry]), np.array([cam[0]]), np.array([cam[2]]))[0])
    return cam, float(ry), alpha


def kitti_to_box3d(cam_xyz: np.ndarray, hwl: np.ndarray, ry: float, cam2lidar: np.ndarray) -> np.ndarray:
    """Inverse of `box3d_to_kitti`."""
    h, w, l = (float(v) for v in hwl)
    p = np.array([cam_xyz[0], cam_xyz[1], cam_xyz[2], 1.0])
    lid = (cam2lidar @ p)[:3]
    yaw = wrap_angle(-ry - np.pi / 2.0)
    return np.array([lid[0], lid[1], lid[2], l, w, h, float(yaw)], dtype=np.float64)


def write_kitti(
    out_dir: str | Path,
    table: InstanceTable,
    frames: Sequence[Frame],
    taxonomy: Taxonomy | None = None,
    *,
    write_calib: bool = True,
    strict_classes: bool = False,
) -> Path:
    """Write KITTI label_2 (and calib) files.

    With `strict_classes`, only classes that exist in KITTI's vocabulary are
    written; otherwise our own class names are used, which most modern
    codebases accept and which avoids collapsing motorbike into Cyclist.
    """
    tax = taxonomy or default_taxonomy()
    root = Path(out_dir)
    label_dir = root / "label_2"
    label_dir.mkdir(parents=True, exist_ok=True)
    if write_calib:
        (root / "calib").mkdir(parents=True, exist_ok=True)

    groups = table.frame_slices()
    for f in frames:
        stem = Path(f.image_path or f"{f.index:06d}.jpg").stem
        calib = f.calib or Calibration.pinhole(f.width or 1, f.height or 1)
        lines: list[str] = []
        for r in groups.get(f.index, []):
            cdef = tax.get(int(table.class_id[r]))
            name = cdef.name if cdef else "Misc"
            if strict_classes:
                name = (cdef.maps.get("kitti") if cdef else "") or "DontCare"
                if name not in KITTI_CLASSES:
                    name = "DontCare"
            box = table.box[r]
            flags = int(table.flags[r])
            truncated = 1.0 if flags & FLAG_TRUNCATED else 0.0
            occluded = 1 if flags & FLAG_OCCLUDED else 0
            b3 = table.box3d[r]
            if np.isnan(b3[0]):
                # 2D-only rows still belong in the file; KITTI marks unknown 3D
                # with -1000 rather than omitting the object
                lines.append(
                    f"{name} {truncated:.2f} {occluded} -10.00 "
                    f"{box[0]:.2f} {box[1]:.2f} {box[2]:.2f} {box[3]:.2f} "
                    f"-1.00 -1.00 -1.00 -1000.00 -1000.00 -1000.00 -10.00 "
                    f"{float(table.score[r]):.4f}"
                )
                continue
            cam, ry, alpha = box3d_to_kitti(b3.astype(np.float64), calib.lidar2cam)
            h_, w_, l_ = float(b3[5]), float(b3[4]), float(b3[3])
            lines.append(
                f"{name} {truncated:.2f} {occluded} {alpha:.2f} "
                f"{box[0]:.2f} {box[1]:.2f} {box[2]:.2f} {box[3]:.2f} "
                f"{h_:.2f} {w_:.2f} {l_:.2f} "
                f"{cam[0]:.2f} {cam[1]:.2f} {cam[2]:.2f} {ry:.2f} "
                f"{float(table.score[r]):.4f}"
            )
        (label_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        if write_calib:
            (root / "calib" / f"{stem}.txt").write_text(_calib_text(calib), encoding="utf-8")
    return root


def _calib_text(calib: Calibration) -> str:
    P = np.zeros((3, 4))
    P[:3, :3] = calib.K
    lines = []
    for i in range(4):
        lines.append(f"P{i}: " + " ".join(f"{v:.12e}" for v in P.reshape(-1)))
    lines.append("R0_rect: " + " ".join(f"{v:.12e}" for v in np.eye(3).reshape(-1)))
    lines.append(
        "Tr_velo_to_cam: " + " ".join(f"{v:.12e}" for v in calib.lidar2cam[:3, :].reshape(-1))
    )
    lines.append("Tr_imu_to_velo: " + " ".join(f"{v:.12e}" for v in np.eye(4)[:3, :].reshape(-1)))
    return "\n".join(lines) + "\n"


def read_kitti(
    root: str | Path, taxonomy: Taxonomy | None = None, *, image_size: tuple[int, int] | None = None
) -> tuple[InstanceTable, list[Frame], Taxonomy]:
    """Read a KITTI-format directory (label_2 + optional calib)."""
    base = Path(root)
    tax = taxonomy or default_taxonomy()
    label_dir = base / "label_2" if (base / "label_2").is_dir() else base
    files = sorted(label_dir.glob("*.txt"))

    kitti_to_ours = tax.mapping_from("kitti")
    frames: list[Frame] = []
    table = InstanceTable()

    for fi, lf in enumerate(files):
        calib = _read_calib(base / "calib" / lf.name)
        w, h = image_size or (0, 0)
        frames.append(
            Frame(index=fi, image_path=f"{lf.stem}.png", width=w, height=h, calib=calib)
        )
        cam2lidar = np.linalg.inv(calib.lidar2cam) if calib else np.eye(4)
        for line in lf.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 15:
                continue
            name = parts[0]
            if name == "DontCare":
                continue
            cid = tax[name].id if name in tax else kitti_to_ours.get(name, -1)
            if cid < 0:
                continue
            truncated = float(parts[1])
            occluded = int(float(parts[2]))
            box = [float(v) for v in parts[4:8]]
            hwl = [float(v) for v in parts[8:11]]
            cam_xyz = [float(v) for v in parts[11:14]]
            ry = float(parts[14])
            score = float(parts[15]) if len(parts) > 15 else 1.0
            box3d = None
            if cam_xyz[0] > -999:
                box3d = kitti_to_box3d(np.array(cam_xyz), np.array(hwl), ry, cam2lidar)
            flags = 0
            if truncated > 0.1:
                flags |= FLAG_TRUNCATED
            if occluded > 0:
                flags |= FLAG_OCCLUDED
            table.append(
                frame_idx=fi, class_id=cid, box=box, score=score, flags=flags, box3d=box3d
            )
    table.meta["source"] = "kitti"
    return table, frames, tax


def _read_calib(path: Path) -> Calibration:
    if not path.exists():
        return Calibration()
    K = np.eye(3)
    lidar2cam = np.eye(4)
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        vals = np.array([float(v) for v in rest.split()])
        if key.strip() == "P2" and vals.size >= 12 or key.strip() == "P0" and vals.size >= 12 and np.allclose(K, np.eye(3)):
            K = vals.reshape(3, 4)[:3, :3]
        elif key.strip() == "Tr_velo_to_cam" and vals.size >= 12:
            lidar2cam[:3, :] = vals.reshape(3, 4)
    return Calibration(K=K, lidar2cam=lidar2cam)
