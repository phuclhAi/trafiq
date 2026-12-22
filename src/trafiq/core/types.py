"""Core data model for trafiq.

The central design decision: annotations are stored **columnar** (struct-of-arrays)
rather than as a list of Python objects. A 100k-instance dataset is a handful of
contiguous numpy arrays, so filtering, NMS, IoU and class remapping are single
vectorized calls instead of Python loops. Per-instance objects (Instance) exist
only as ergonomic views materialized on demand.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Attribute flags - packed into a single uint32 column.
# Mirrors the CVAT attribute vocabulary used in the labeling guideline.
# ---------------------------------------------------------------------------

FLAG_CLEAR = 1 << 0
FLAG_OCCLUDED = 1 << 1
FLAG_UNCLEAR = 1 << 2
FLAG_INSIDE = 1 << 3
FLAG_TRUNCATED = 1 << 4
FLAG_CONFIDENT = 1 << 5
FLAG_NEEDS_REVIEW = 1 << 6
FLAG_CROWD = 1 << 7
FLAG_AUTO = 1 << 8       # produced by a model, never touched by a human
FLAG_HUMAN = 1 << 9      # verified or drawn by a human
FLAG_HAS_MASK = 1 << 10
FLAG_HAS_BOX3D = 1 << 11
FLAG_NIGHT = 1 << 12
FLAG_RAIN = 1 << 13
FLAG_HELMET = 1 << 14    # rider wearing helmet (VN-specific)
FLAG_NO_HELMET = 1 << 15
FLAG_CAMERA = 1 << 16    # a camera detection backs this row (detected or confirmed)
FLAG_HEADING_UNSURE = 1 << 17  # 3D box axis is measured, its front/back is not
FLAG_HEADING_SHAPE = 1 << 18   # front/back read from the car's roof line

FLAG_NAMES: dict[str, int] = {
    "clear": FLAG_CLEAR,
    "occluded": FLAG_OCCLUDED,
    "unclear": FLAG_UNCLEAR,
    "inside": FLAG_INSIDE,
    "truncated": FLAG_TRUNCATED,
    "confident": FLAG_CONFIDENT,
    "needs_review": FLAG_NEEDS_REVIEW,
    "crowd": FLAG_CROWD,
    "auto": FLAG_AUTO,
    "human": FLAG_HUMAN,
    "has_mask": FLAG_HAS_MASK,
    "has_box3d": FLAG_HAS_BOX3D,
    "night": FLAG_NIGHT,
    "rain": FLAG_RAIN,
    "helmet": FLAG_HELMET,
    "no_helmet": FLAG_NO_HELMET,
    "camera": FLAG_CAMERA,
    "heading_unsure": FLAG_HEADING_UNSURE,
    "heading_shape": FLAG_HEADING_SHAPE,
}
FLAG_BY_BIT: dict[int, str] = {v: k for k, v in FLAG_NAMES.items()}

_U32_MAX = 0xFFFFFFFF


def flags_to_names(flags: int) -> list[str]:
    return [name for name, bit in FLAG_NAMES.items() if flags & bit]


def names_to_flags(names: Sequence[str]) -> int:
    out = 0
    for n in names:
        bit = FLAG_NAMES.get(n)
        if bit is None:
            raise KeyError(f"unknown attribute flag {n!r}; known: {sorted(FLAG_NAMES)}")
        out |= bit
    return out


# ---------------------------------------------------------------------------
# Column schema: (name, dtype, width, fill)
# ---------------------------------------------------------------------------

_COLUMNS: tuple[tuple[str, str, int, float], ...] = (
    ("frame_idx", "int32", 1, -1),
    ("class_id", "int16", 1, -1),
    ("score", "float32", 1, 0.0),
    ("track_id", "int32", 1, -1),
    ("flags", "uint32", 1, 0),
    ("box", "float32", 4, 0.0),        # xyxy, absolute pixels
    ("box3d", "float32", 7, np.nan),   # x y z  dx dy dz  yaw  (ego/LiDAR frame)
    ("source_id", "int16", 1, -1),     # which model/annotator produced it
    ("uncertainty", "float32", 1, 0.0),
    # confidence in the *class* when a labeler can tell it apart from the
    # detection score (the LiDAR size classifier can); NaN when it cannot
    ("class_score", "float32", 1, np.nan),
    # which camera of the frame the 2D `box` is drawn in: 0 is the frame's
    # primary camera, 1.. are Frame.cameras in order, -1 means no camera sees it
    ("camera_id", "int16", 1, 0),
)

_COLUMN_NAMES = tuple(c[0] for c in _COLUMNS)


class InstanceTable:
    """Columnar, growable store of 2D/3D annotations.

    All columns are kept in lockstep. `masks` is a parallel list of RLE dicts
    (or None) because masks are variable-length and not worth flattening until
    export time.
    """

    __slots__ = ("_n", "_cap", "_cols", "masks", "meta")

    def __init__(self, capacity: int = 0) -> None:
        self._n = 0
        self._cap = 0
        self._cols: dict[str, np.ndarray] = {}
        self.masks: list[dict | None] = []
        self.meta: dict[str, Any] = {}
        # Always allocate: an empty table still has to answer column queries,
        # and a zero-capacity one would leave `_cols` unpopulated.
        self._grow(max(capacity, 8))

    # -- storage management -------------------------------------------------

    def _grow(self, target: int) -> None:
        if target <= self._cap:
            return
        new_cap = max(8, self._cap * 2, target)
        for name, dtype, width, fill in _COLUMNS:
            shape = (new_cap,) if width == 1 else (new_cap, width)
            buf = np.full(shape, fill, dtype=dtype)
            old = self._cols.get(name)
            if old is not None and self._n:
                buf[: self._n] = old[: self._n]
            self._cols[name] = buf
        self._cap = new_cap

    def __len__(self) -> int:
        return self._n

    def __repr__(self) -> str:
        nm = sum(m is not None for m in self.masks)
        return f"<InstanceTable n={self._n} cap={self._cap} masks={nm}>"

    # -- column access ------------------------------------------------------

    def col(self, name: str) -> np.ndarray:
        """Live view of a column, trimmed to the current length."""
        return self._cols[name][: self._n]

    @property
    def frame_idx(self) -> np.ndarray:
        return self.col("frame_idx")

    @property
    def class_id(self) -> np.ndarray:
        return self.col("class_id")

    @property
    def score(self) -> np.ndarray:
        return self.col("score")

    @property
    def track_id(self) -> np.ndarray:
        return self.col("track_id")

    @property
    def flags(self) -> np.ndarray:
        return self.col("flags")

    @property
    def box(self) -> np.ndarray:
        return self.col("box")

    @property
    def box3d(self) -> np.ndarray:
        return self.col("box3d")

    @property
    def source_id(self) -> np.ndarray:
        return self.col("source_id")

    @property
    def uncertainty(self) -> np.ndarray:
        return self.col("uncertainty")

    @property
    def class_score(self) -> np.ndarray:
        return self.col("class_score")

    @property
    def camera_id(self) -> np.ndarray:
        return self.col("camera_id")

    # -- mutation -----------------------------------------------------------

    def append(
        self,
        *,
        frame_idx: int,
        class_id: int,
        box: Sequence[float] | np.ndarray | None = None,
        score: float = 1.0,
        track_id: int = -1,
        flags: int = 0,
        box3d: Sequence[float] | np.ndarray | None = None,
        mask: dict | None = None,
        source_id: int = -1,
        uncertainty: float = 0.0,
        class_score: float = float("nan"),
    ) -> int:
        """Append one instance. Returns its row index."""
        i = self._n
        self._grow(i + 1)
        self._cols["frame_idx"][i] = frame_idx
        self._cols["class_id"][i] = class_id
        self._cols["score"][i] = score
        self._cols["track_id"][i] = track_id
        self._cols["source_id"][i] = source_id
        self._cols["uncertainty"][i] = uncertainty
        self._cols["class_score"][i] = class_score
        if box is not None:
            self._cols["box"][i] = box
        if box3d is not None:
            self._cols["box3d"][i] = box3d
            flags |= FLAG_HAS_BOX3D
        else:
            self._cols["box3d"][i] = np.nan
        if mask is not None:
            flags |= FLAG_HAS_MASK
        self._cols["flags"][i] = flags
        self.masks.append(mask)
        self._n = i + 1
        return i

    def extend_arrays(
        self,
        *,
        frame_idx: np.ndarray | int,
        class_id: np.ndarray,
        box: np.ndarray,
        score: np.ndarray | float = 1.0,
        track_id: np.ndarray | int = -1,
        flags: np.ndarray | int = 0,
        source_id: int = -1,
        masks: list[dict | None] | None = None,
    ) -> np.ndarray:
        """Bulk append from arrays. Returns the new row indices.

        This is the hot path used by model adapters - one call per batch, not
        one call per detection.
        """
        class_id = np.asarray(class_id)
        k = int(class_id.shape[0])
        if k == 0:
            return np.empty(0, dtype=np.int64)
        box = np.asarray(box, dtype=np.float32).reshape(k, 4)
        start = self._n
        self._grow(start + k)
        sl = slice(start, start + k)
        self._cols["frame_idx"][sl] = frame_idx
        self._cols["class_id"][sl] = class_id
        self._cols["score"][sl] = score
        self._cols["track_id"][sl] = track_id
        self._cols["source_id"][sl] = source_id
        self._cols["box"][sl] = box
        self._cols["box3d"][sl] = np.nan
        f = np.zeros(k, dtype=np.uint32)
        f |= np.asarray(flags, dtype=np.uint32)
        if masks is not None:
            if len(masks) != k:
                raise ValueError(f"masks length {len(masks)} != {k}")
            has = np.array([m is not None for m in masks], dtype=bool)
            f[has] |= np.uint32(FLAG_HAS_MASK)
            self.masks.extend(masks)
        else:
            self.masks.extend([None] * k)
        self._cols["flags"][sl] = f
        self._n = start + k
        return np.arange(start, start + k, dtype=np.int64)

    def set_mask(self, row: int, mask: dict | None) -> None:
        self.masks[row] = mask
        if mask is not None:
            self._cols["flags"][row] |= np.uint32(FLAG_HAS_MASK)
        else:
            self._cols["flags"][row] &= np.uint32(~FLAG_HAS_MASK & _U32_MAX)

    def set_box3d(self, row: int, box3d: Sequence[float] | np.ndarray | None) -> None:
        if box3d is None:
            self._cols["box3d"][row] = np.nan
            self._cols["flags"][row] &= np.uint32(~FLAG_HAS_BOX3D & _U32_MAX)
        else:
            self._cols["box3d"][row] = box3d
            self._cols["flags"][row] |= np.uint32(FLAG_HAS_BOX3D)

    def add_flags(self, rows: np.ndarray | slice, bits: int) -> None:
        self._cols["flags"][: self._n][rows] |= np.uint32(bits)

    def clear_flags(self, rows: np.ndarray | slice, bits: int) -> None:
        self._cols["flags"][: self._n][rows] &= np.uint32(~bits & _U32_MAX)

    def has_flag(self, bits: int) -> np.ndarray:
        return (self.flags & np.uint32(bits)) != 0

    # -- selection ----------------------------------------------------------

    def take(self, rows: np.ndarray | Sequence[int]) -> InstanceTable:
        """Return a new table containing only `rows`, in the given order."""
        rows = np.asarray(rows, dtype=np.int64)
        out = InstanceTable(capacity=max(len(rows), 8))
        for name in _COLUMN_NAMES:
            src = self._cols[name][: self._n]
            out._cols[name][: len(rows)] = src[rows]
        out._n = len(rows)
        out.masks = [self.masks[i] for i in rows]
        out.meta = dict(self.meta)
        return out

    def where(self, mask: np.ndarray) -> InstanceTable:
        return self.take(np.flatnonzero(mask))

    def by_frame(self, frame_idx: int) -> InstanceTable:
        return self.where(self.frame_idx == frame_idx)

    def frame_slices(self) -> dict[int, np.ndarray]:
        """Map frame_idx -> row indices. One O(n log n) pass, not a loop per frame."""
        fi = self.frame_idx
        if len(fi) == 0:
            return {}
        order = np.argsort(fi, kind="stable")
        sorted_fi = fi[order]
        boundaries = np.flatnonzero(np.diff(sorted_fi)) + 1
        groups = np.split(order, boundaries)
        starts = np.concatenate(([0], boundaries))
        keys = sorted_fi[starts]
        return {int(k): g for k, g in zip(keys, groups)}

    def image_slices(self) -> dict[tuple[int, int], np.ndarray]:
        """Row indices per (frame, camera): the rows whose 2D boxes share an image.

        Anything comparing 2D boxes - overlap, NMS, occlusion - must group by
        image, not by frame: on a surround rig two boxes in different cameras
        can share pixel coordinates without having anything to do with each
        other. For a single-camera table this is frame_slices keyed by
        (frame, 0).
        """
        if self._n == 0:
            return {}
        fi = self.frame_idx.astype(np.int64)
        ci = self.camera_id.astype(np.int64)
        order = np.lexsort((ci, fi))
        key = np.stack([fi[order], ci[order]], axis=1)
        bounds = np.flatnonzero(np.any(np.diff(key, axis=0) != 0, axis=1)) + 1
        return {(int(g[0, 0]), int(g[0, 1])): o for g, o in
                zip(np.split(key, bounds), np.split(order, bounds))}

    @classmethod
    def concat_many(cls, parts: Sequence[InstanceTable]) -> InstanceTable:
        """Merge N tables in a single allocation.

        Folding with pairwise `concat` would copy the accumulated prefix once
        per part, which is quadratic over a long job.
        """
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls()
        if len(parts) == 1:
            return parts[0]
        total = sum(len(p) for p in parts)
        out = cls(capacity=total)
        offset = 0
        for p in parts:
            n = len(p)
            for name in _COLUMN_NAMES:
                out._cols[name][offset : offset + n] = p.col(name)
            out.masks.extend(p.masks)
            out.meta.update(p.meta)
            offset += n
        out._n = total
        return out

    def concat(self, other: InstanceTable) -> InstanceTable:
        out = InstanceTable(capacity=self._n + other._n + 8)
        for name in _COLUMN_NAMES:
            out._cols[name][: self._n] = self._cols[name][: self._n]
            out._cols[name][self._n : self._n + other._n] = other._cols[name][: other._n]
        out._n = self._n + other._n
        out.masks = list(self.masks) + list(other.masks)
        out.meta = {**self.meta, **other.meta}
        return out

    # -- views --------------------------------------------------------------

    def instance(self, row: int) -> Instance:
        return Instance(self, row)

    def __iter__(self) -> Iterator[Instance]:
        for i in range(self._n):
            yield Instance(self, i)

    # -- serialization ------------------------------------------------------

    def to_npz(self, path: str | Path) -> None:
        payload: dict[str, Any] = {name: self._cols[name][: self._n] for name in _COLUMN_NAMES}
        payload["_masks"] = np.array(json.dumps(self.masks, default=_json_default))
        payload["_meta"] = np.array(json.dumps(self.meta, default=_json_default))
        np.savez_compressed(Path(path), **payload)

    @classmethod
    def from_npz(cls, path: str | Path) -> InstanceTable:
        with np.load(Path(path), allow_pickle=False) as z:
            n = int(z["frame_idx"].shape[0])
            out = cls(capacity=max(n, 8))
            for name in _COLUMN_NAMES:
                if name in z:
                    out._cols[name][:n] = z[name]
            out._n = n
            out.masks = json.loads(str(z["_masks"]))
            out.meta = json.loads(str(z["_meta"]))
        return out


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


@dataclass(slots=True)
class Instance:
    """Ergonomic read view onto one row of an InstanceTable."""

    table: InstanceTable
    row: int

    @property
    def box(self) -> np.ndarray:
        return self.table.box[self.row]

    @property
    def box3d(self) -> np.ndarray | None:
        v = self.table.box3d[self.row]
        return None if np.isnan(v[0]) else v

    @property
    def mask(self) -> dict | None:
        return self.table.masks[self.row]

    @property
    def class_id(self) -> int:
        return int(self.table.class_id[self.row])

    @property
    def score(self) -> float:
        return float(self.table.score[self.row])

    @property
    def track_id(self) -> int:
        return int(self.table.track_id[self.row])

    @property
    def frame_idx(self) -> int:
        return int(self.table.frame_idx[self.row])

    @property
    def flags(self) -> int:
        return int(self.table.flags[self.row])

    @property
    def attributes(self) -> list[str]:
        return flags_to_names(self.flags)

    def __repr__(self) -> str:
        b = self.box
        return (
            f"Instance(frame={self.frame_idx} cls={self.class_id} score={self.score:.3f} "
            f"box=[{b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f}] track={self.track_id})"
        )


# ---------------------------------------------------------------------------
# Sensor + frame containers
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Calibration:
    """Camera intrinsics and LiDAR->camera extrinsics."""

    K: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    lidar2cam: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    dist: np.ndarray | None = None
    image_size: tuple[int, int] | None = None  # (W, H)

    @property
    def cam2lidar(self) -> np.ndarray:
        return np.linalg.inv(self.lidar2cam)

    @property
    def P(self) -> np.ndarray:
        """3x4 projection mapping LiDAR homogeneous points to pixels."""
        return self.K @ self.lidar2cam[:3, :]

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "K": self.K.tolist(),
            "lidar2cam": self.lidar2cam.tolist(),
            "image_size": list(self.image_size) if self.image_size else None,
        }
        if self.dist is not None:
            d["dist"] = self.dist.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Calibration:
        return cls(
            K=np.asarray(d["K"], dtype=np.float64),
            lidar2cam=np.asarray(d.get("lidar2cam", np.eye(4)), dtype=np.float64),
            dist=np.asarray(d["dist"], dtype=np.float64) if d.get("dist") is not None else None,
            image_size=tuple(d["image_size"]) if d.get("image_size") else None,
        )

    @classmethod
    def pinhole(cls, width: int, height: int, fov_deg: float = 70.0) -> Calibration:
        """A reasonable default intrinsic for a dashcam-style camera."""
        f = (width / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
        K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]], dtype=np.float64)
        return cls(K=K, image_size=(width, height))


@dataclass(slots=True)
class CameraView:
    """One camera of a multi-camera rig, as captured for one frame."""

    name: str
    image_path: str
    calib: Calibration
    width: int = 0
    height: int = 0

    def to_dict(self) -> dict:
        return {"name": self.name, "image_path": self.image_path, "width": self.width,
                "height": self.height, "calib": self.calib.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> CameraView:
        return cls(name=d["name"], image_path=d["image_path"], width=d.get("width", 0),
                   height=d.get("height", 0), calib=Calibration.from_dict(d["calib"]))


@dataclass(slots=True)
class Frame:
    """One synchronized sample: an image and/or a point cloud.

    `image_path`/`calib` describe the primary camera. A surround rig adds the
    other cameras in `cameras`; `views()` lists all of them with the primary
    first, which is the numbering the `camera_id` column uses. `ego_pose`
    (vehicle -> world, 4x4) lets a tracker follow objects in world space while
    the vehicle itself moves.
    """

    index: int
    image_path: str | None = None
    points_path: str | None = None
    timestamp: float = 0.0
    scene_id: str = ""
    calib: Calibration | None = None
    width: int = 0
    height: int = 0
    tags: dict[str, Any] = field(default_factory=dict)
    cameras: list[CameraView] = field(default_factory=list)
    ego_pose: np.ndarray | None = None

    # populated lazily by the IO layer; never serialized
    image: np.ndarray | None = field(default=None, repr=False, compare=False)
    points: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "image_path": self.image_path,
            "points_path": self.points_path,
            "timestamp": self.timestamp,
            "scene_id": self.scene_id,
            "width": self.width,
            "height": self.height,
            "tags": self.tags,
            "calib": self.calib.to_dict() if self.calib else None,
            **({"cameras": [c.to_dict() for c in self.cameras]} if self.cameras else {}),
            **({"ego_pose": np.asarray(self.ego_pose).tolist()} if self.ego_pose is not None else {}),
        }

    def views(self) -> list[CameraView]:
        """Every camera of the frame, primary first (index = camera_id)."""
        out = []
        if self.image_path is not None and self.calib is not None:
            out.append(CameraView(name=str(self.tags.get("camera", "primary")),
                                  image_path=self.image_path, calib=self.calib,
                                  width=self.width, height=self.height))
        return out + list(self.cameras)

    @classmethod
    def from_dict(cls, d: dict) -> Frame:
        return cls(
            index=d["index"],
            image_path=d.get("image_path"),
            points_path=d.get("points_path"),
            timestamp=d.get("timestamp", 0.0),
            scene_id=d.get("scene_id", ""),
            width=d.get("width", 0),
            height=d.get("height", 0),
            tags=d.get("tags", {}),
            calib=Calibration.from_dict(d["calib"]) if d.get("calib") else None,
            cameras=[CameraView.from_dict(c) for c in d.get("cameras", [])],
            ego_pose=np.asarray(d["ego_pose"], dtype=np.float64) if d.get("ego_pose") else None,
        )
