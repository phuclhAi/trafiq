"""Decoders and a prefetching loader.

Threading choice: PIL's JPEG/PNG decoders release the GIL, and so does numpy's
frombuffer path, so a ThreadPoolExecutor gives genuine parallel decode without
paying Windows' `spawn` process-start cost (~150 ms per worker, and every worker
re-imports torch). Work that stays in Python bytecode does not parallelize here;
that belongs in the process pool in `trafiq.engine.executor`.
"""

from __future__ import annotations

import contextlib
import io
import queue
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # traffic panoramas legitimately exceed the bomb limit

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
POINT_SUFFIXES = {".bin", ".pcd", ".npy", ".ply"}


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------


def decode_image(data: bytes | memoryview, mode: str = "RGB") -> np.ndarray:
    """Bytes -> HWC uint8 array."""
    with Image.open(io.BytesIO(bytes(data))) as im:
        if im.mode != mode:
            im = im.convert(mode)
        return np.asarray(im, dtype=np.uint8)


def read_image(path: str | Path, mode: str = "RGB") -> np.ndarray:
    with Image.open(path) as im:
        if im.mode != mode:
            im = im.convert(mode)
        return np.asarray(im, dtype=np.uint8)


def read_image_size(path: str | Path) -> tuple[int, int]:
    """(width, height) from the header only - does not decode pixels."""
    with Image.open(path) as im:
        return im.size


def decode_image_size(data: bytes | memoryview) -> tuple[int, int]:
    with Image.open(io.BytesIO(bytes(data))) as im:
        return im.size


def encode_image(arr: np.ndarray, fmt: str = "JPEG", quality: int = 92) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt, quality=quality)
    return buf.getvalue()


def resize_image(arr: np.ndarray, size: tuple[int, int], keep_aspect: bool = True) -> np.ndarray:
    """Resize to (W, H). With keep_aspect, pads bottom-right onto a zero canvas.

    Padding at bottom-right rather than centering keeps the inverse mapping a
    single division: source_xy == resized_xy / scale, with no offset term to
    carry around or get wrong.
    """
    target_w, target_h = size
    h, w = arr.shape[:2]
    im = Image.fromarray(arr)
    if not keep_aspect:
        return np.asarray(im.resize((target_w, target_h), Image.BILINEAR), dtype=np.uint8)
    scale = min(target_w / w, target_h / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = np.asarray(im.resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.zeros((target_h, target_w, arr.shape[2] if arr.ndim == 3 else 1), dtype=np.uint8)
    if arr.ndim == 2:
        canvas = np.zeros((target_h, target_w), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas


def resize_scale(src: tuple[int, int], dst: tuple[int, int]) -> float:
    """The scale `resize_image(..., keep_aspect=True)` applied, for inverting boxes."""
    sw, sh = src
    dw, dh = dst
    return min(dw / sw, dh / sh)


# ---------------------------------------------------------------------------
# Point clouds
# ---------------------------------------------------------------------------


def read_points(path: str | Path, n_features: int = 4) -> np.ndarray:
    """Load a point cloud as (N, F) float32. Supports .bin / .npy / .pcd / .ply."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".bin":
        return decode_points_bin(p.read_bytes(), n_features)
    if suffix == ".npy":
        return np.load(p).astype(np.float32, copy=False)
    if suffix == ".pcd":
        return decode_pcd(p.read_bytes())
    if suffix == ".ply":
        return decode_ply(p.read_bytes())
    raise ValueError(f"unsupported point cloud format: {suffix}")


def decode_points_bin(data: bytes | memoryview, n_features: int = 4) -> np.ndarray:
    """KITTI-style flat float32 buffer -> (N, n_features)."""
    arr = np.frombuffer(bytes(data), dtype=np.float32)
    if arr.size % n_features:
        raise ValueError(
            f"buffer of {arr.size} floats is not divisible by n_features={n_features}"
        )
    return arr.reshape(-1, n_features)



def _parse_ascii_floats(body: bytes) -> np.ndarray:
    """Whitespace-separated ASCII floats -> float32 array.

    np.fromstring(sep=...) was removed in numpy 2.0, and np.loadtxt is an order
    of magnitude slower on the multi-million-point clouds we see here.
    """
    return np.array(body.split(), dtype=np.float32)


def decode_pcd(data: bytes | memoryview) -> np.ndarray:
    """Minimal PCD reader: ascii and binary (uncompressed) layouts."""
    raw = bytes(data)
    header_end = raw.find(b"DATA ")
    if header_end < 0:
        raise ValueError("not a PCD file: no DATA field")
    line_end = raw.find(b"\n", header_end)
    header = raw[:line_end].decode("ascii", errors="replace")
    body = raw[line_end + 1 :]

    fields: list[str] = []
    sizes: list[int] = []
    types: list[str] = []
    counts: list[int] = []
    n_points = 0
    data_kind = "ascii"
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0].upper()
        if key == "FIELDS":
            fields = parts[1:]
        elif key == "SIZE":
            sizes = [int(v) for v in parts[1:]]
        elif key == "TYPE":
            types = parts[1:]
        elif key == "COUNT":
            counts = [int(v) for v in parts[1:]]
        elif key == "POINTS":
            n_points = int(parts[1])
        elif key == "DATA":
            data_kind = parts[1].lower()
    if not counts:
        counts = [1] * len(fields)

    if data_kind == "ascii":
        vals = _parse_ascii_floats(body)
        per = sum(counts)
        return vals.reshape(-1, per).astype(np.float32)
    if data_kind == "binary":
        np_types = {"F": "f", "U": "u", "I": "i"}
        dtype = np.dtype(
            [
                (f, f"{np_types.get(t, 'f')}{s}", (c,) if c > 1 else ())
                for f, t, s, c in zip(fields, types, sizes, counts)
            ]
        )
        rec = np.frombuffer(body[: n_points * dtype.itemsize], dtype=dtype)
        cols = [np.asarray(rec[f], dtype=np.float32).reshape(n_points, -1) for f in fields]
        return np.concatenate(cols, axis=1)
    raise ValueError(f"PCD DATA {data_kind!r} is not supported (compressed PCD needs lzf)")


def decode_ply(data: bytes | memoryview) -> np.ndarray:
    """Minimal binary/ascii PLY reader for xyz(+intensity) vertex data."""
    raw = bytes(data)
    end = raw.find(b"end_header")
    if end < 0:
        raise ValueError("not a PLY file")
    line_end = raw.find(b"\n", end)
    header = raw[:line_end].decode("ascii", errors="replace")
    body = raw[line_end + 1 :]
    fmt = "ascii"
    n = 0
    props: list[tuple[str, str]] = []
    in_vertex = False
    for line in header.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                n = int(parts[2])
        elif parts[0] == "property" and in_vertex and parts[1] != "list":
            props.append((parts[1], parts[2]))
    if fmt == "ascii":
        vals = _parse_ascii_floats(body)
        return vals.reshape(n, len(props)).astype(np.float32)
    ply_np = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4",
              "short": "i2", "ushort": "u2", "char": "i1"}
    endian = "<" if "little" in fmt else ">"
    dtype = np.dtype([(name, endian + ply_np.get(t, "f4")) for t, name in props])
    rec = np.frombuffer(body[: n * dtype.itemsize], dtype=dtype)
    return np.stack([rec[name].astype(np.float32) for _, name in props], axis=1)


def write_points_bin(path: str | Path, points: np.ndarray) -> None:
    np.asarray(points, dtype=np.float32).tofile(str(path))


# ---------------------------------------------------------------------------
# Prefetching
# ---------------------------------------------------------------------------


class Prefetcher:
    """Overlap IO/decode with compute.

    The consumer of a labeling pipeline is a model forward pass. Without
    prefetch, the GPU (or the numpy fallback) idles while the next image is read
    and decoded; with it, decode of batch N+1 overlaps compute of batch N. On a
    16-core box decoding 1080p JPEGs this is the difference between ~40 img/s
    and ~250 img/s.
    """

    def __init__(
        self,
        items: Sequence[Any],
        load_fn: Callable[[Any], Any],
        num_workers: int = 8,
        queue_size: int = 32,
        ordered: bool = True,
    ) -> None:
        self.items = list(items)
        self.load_fn = load_fn
        self.num_workers = max(1, num_workers)
        self.queue_size = max(1, queue_size)
        self.ordered = ordered
        self._error: BaseException | None = None

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Any]:
        if not self.items:
            return
        out_q: queue.Queue = queue.Queue(maxsize=self.queue_size)
        stop = threading.Event()

        def producer() -> None:
            try:
                with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                    if self.ordered:
                        # Bounded window keeps memory flat: never more than
                        # queue_size + workers decoded images alive at once.
                        futures: list = []
                        it = iter(self.items)
                        window = self.queue_size + self.num_workers
                        for _ in range(window):
                            try:
                                futures.append(ex.submit(self.load_fn, next(it)))
                            except StopIteration:
                                break
                        while futures:
                            if stop.is_set():
                                break
                            f = futures.pop(0)
                            out_q.put(f.result())
                            with contextlib.suppress(StopIteration):
                                futures.append(ex.submit(self.load_fn, next(it)))
                    else:
                        for res in ex.map(self.load_fn, self.items):
                            if stop.is_set():
                                break
                            out_q.put(res)
            except BaseException as e:  # surfaced on the consumer thread
                self._error = e
            finally:
                out_q.put(_SENTINEL)

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        try:
            while True:
                item = out_q.get()
                if item is _SENTINEL:
                    break
                yield item
            if self._error is not None:
                raise self._error
        finally:
            stop.set()


class _Sentinel:
    __slots__ = ()


_SENTINEL = _Sentinel()


def batched(iterable: Iterable[Any], size: int) -> Iterator[list[Any]]:
    """Group an iterable into lists of at most `size`."""
    batch: list[Any] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch
