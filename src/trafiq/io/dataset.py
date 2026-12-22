"""Dataset: a list of frames plus the loading strategy that feeds the pipeline.

Frames may live as loose files, inside .tfq shards, or be generated on the fly.
`Dataset` hides that behind one iterator so a pipeline never learns where its
pixels came from.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from trafiq.core.types import Calibration, Frame, InstanceTable
from trafiq.engine.pipeline import FrameContext
from trafiq.io.readers import (
    IMAGE_SUFFIXES,
    Prefetcher,
    decode_image,
    decode_pcd,
    decode_ply,
    decode_points_bin,
    read_image,
    read_image_size,
    read_points,
)
from trafiq.io.shards import ShardSet


class Dataset:
    """An ordered set of frames with a root directory for relative paths."""

    def __init__(
        self,
        frames: Sequence[Frame],
        root: str | Path = ".",
        shards: ShardSet | None = None,
        ground_truth: InstanceTable | None = None,
        name: str = "dataset",
    ) -> None:
        self.frames = list(frames)
        self.root = Path(root)
        self.shards = shards
        self.ground_truth = ground_truth
        self.name = name

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> Frame:
        return self.frames[i]

    def __iter__(self) -> Iterator[Frame]:
        return iter(self.frames)

    def __repr__(self) -> str:
        src = "shards" if self.shards else "files"
        gt = f" gt={len(self.ground_truth)}" if self.ground_truth is not None else ""
        return f"<Dataset {self.name} frames={len(self.frames)} src={src}{gt}>"

    # -- construction -------------------------------------------------------

    @classmethod
    def from_frames_json(cls, path: str | Path, name: str | None = None) -> Dataset:
        p = Path(path)
        root = p.parent
        frames = [Frame.from_dict(d) for d in json.loads(p.read_text(encoding="utf-8"))]
        gt_path = root / "ground_truth.npz"
        gt = InstanceTable.from_npz(gt_path) if gt_path.exists() else None
        shards = None
        if (root / "shards").is_dir() and any((root / "shards").glob("*.tfq")):
            shards = ShardSet.open_dir(root / "shards")
        return cls(frames, root=root, shards=shards, ground_truth=gt, name=name or root.name)

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        pattern: str = "**/*",
        calib: Calibration | None = None,
        points_dir: str | Path | None = None,
        name: str | None = None,
        probe_size: bool = True,
    ) -> Dataset:
        """Scan a folder of images (optionally paired with point clouds by stem)."""
        root = Path(directory)
        if (root / "frames.json").exists():
            return cls.from_frames_json(root / "frames.json", name=name)

        images = sorted(
            p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not images:
            raise FileNotFoundError(f"no images under {root} matching {pattern!r}")

        pts_by_stem: dict[str, Path] = {}
        if points_dir is not None:
            pd = Path(points_dir)
            for p in pd.rglob("*"):
                if p.suffix.lower() in (".bin", ".pcd", ".npy", ".ply"):
                    pts_by_stem[p.stem] = p

        frames: list[Frame] = []
        for i, img in enumerate(images):
            w = h = 0
            if probe_size:
                try:
                    w, h = read_image_size(img)
                except Exception:
                    w = h = 0
            pts = pts_by_stem.get(img.stem)
            frames.append(
                Frame(
                    index=i,
                    image_path=str(img.relative_to(root)).replace("\\", "/"),
                    points_path=(str(pts.relative_to(root)).replace("\\", "/")
                                 if pts and _is_relative(pts, root) else
                                 (str(pts) if pts else None)),
                    width=w,
                    height=h,
                    calib=calib or (Calibration.pinhole(w, h) if w and h else None),
                    scene_id=root.name,
                    timestamp=float(i),
                )
            )
        return cls(frames, root=root, name=name or root.name)

    # -- loading ------------------------------------------------------------

    def load_image(self, frame: Frame) -> np.ndarray | None:
        if frame.image_path is None:
            return None
        if self.shards is not None and frame.image_path in self.shards:
            return decode_image(self.shards.read(frame.image_path))
        return read_image(self.root / frame.image_path)

    def load_points(self, frame: Frame, n_features: int = 4) -> np.ndarray | None:
        if frame.points_path is None:
            return None
        if self.shards is not None and frame.points_path in self.shards:
            raw = self.shards.read(frame.points_path)
            suffix = Path(frame.points_path).suffix.lower()
            if suffix == ".bin":
                return decode_points_bin(raw, n_features)
            if suffix == ".pcd":
                return decode_pcd(raw)
            if suffix == ".ply":
                return decode_ply(raw)
            if suffix == ".npy":
                return np.load(io.BytesIO(bytes(raw))).astype(np.float32, copy=False)
            raise ValueError(f"cannot decode {frame.points_path!r} from a shard")
        p = Path(frame.points_path)
        if not p.is_absolute():
            p = self.root / p
        return read_points(p, n_features=n_features)

    def load_view_image(self, path: str) -> np.ndarray | None:
        """Decode one camera image by its dataset-relative (or absolute) path."""
        if self.shards is not None and path in self.shards:
            return decode_image(self.shards.read(path))
        p = Path(path)
        return read_image(p if p.is_absolute() else self.root / p)

    def context(self, frame: Frame, *, with_image: bool = True, with_points: bool = True) -> FrameContext:
        img = self.load_image(frame) if with_image else None
        pts = self.load_points(frame) if with_points else None
        if img is not None and (frame.width == 0 or frame.height == 0):
            frame.height, frame.width = int(img.shape[0]), int(img.shape[1])
            if frame.calib is None:
                frame.calib = Calibration.pinhole(frame.width, frame.height)
        extra = [self.load_view_image(c.image_path) for c in frame.cameras] if with_image else []
        return FrameContext(frame=frame, image=img, points=pts, extra_images=extra)

    def contexts(
        self,
        *,
        with_image: bool = True,
        with_points: bool = True,
        num_workers: int = 8,
        prefetch: int = 16,
        indices: Sequence[int] | None = None,
    ) -> Iterable[FrameContext]:
        """Frame contexts with IO/decode overlapped against pipeline compute."""
        frames = self.frames if indices is None else [self.frames[i] for i in indices]
        if num_workers <= 1:
            return (self.context(f, with_image=with_image, with_points=with_points) for f in frames)
        return Prefetcher(
            frames,
            lambda f: self.context(f, with_image=with_image, with_points=with_points),
            num_workers=num_workers,
            queue_size=prefetch,
            ordered=True,
        )

    # -- persistence --------------------------------------------------------

    def save(self, path: str | Path | None = None) -> Path:
        out = Path(path) if path else self.root / "frames.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps([f.to_dict() for f in self.frames], indent=2), encoding="utf-8"
        )
        return out

    def subset(self, indices: Sequence[int], name: str | None = None) -> Dataset:
        frames = [self.frames[i] for i in indices]
        gt = None
        if self.ground_truth is not None:
            keep = set(f.index for f in frames)
            mask = np.isin(self.ground_truth.frame_idx, list(keep))
            gt = self.ground_truth.where(mask)
        return Dataset(frames, root=self.root, shards=self.shards, ground_truth=gt,
                       name=name or f"{self.name}_subset")

    def pack_shards(self, out_dir: str | Path | None = None, max_bytes: int = 512 * 1024 * 1024) -> list[Path]:
        """Rewrite this dataset's files into shards and attach them.

        Worth doing once before any job that will read the data more than
        twice - the second pass is where sharding pays for itself.
        """
        from trafiq.io.shards import ShardWriter

        out = Path(out_dir) if out_dir else self.root / "shards"
        with ShardWriter(out, max_bytes=max_bytes) as w:
            for f in self.frames:
                for rel in (f.image_path, f.points_path):
                    if rel is None:
                        continue
                    src = Path(rel)
                    if not src.is_absolute():
                        src = self.root / src
                    if src.exists():
                        w.write_file(rel, src)
            paths = list(w.paths)
        self.shards = ShardSet(paths)
        return paths


def _is_relative(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False
