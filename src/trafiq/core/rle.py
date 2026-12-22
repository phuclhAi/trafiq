"""Run-length encoded masks, COCO-compatible, pure numpy.

Masks dominate the memory budget of a segmentation dataset: a 1920x1080 boolean
mask is 2 MB, and a busy Vietnamese intersection has 60+ instances per frame.
Storing them column-major RLE (COCO's convention) drops that to a few hundred
bytes per instance and makes area/IoU O(runs) instead of O(pixels).

The `counts` list is kept as plain ints so a table serializes straight to JSON;
`to_coco` / `from_coco` convert to and from COCO's LEB128-ish ASCII string.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

Mask = dict[str, Any]  # {"size": [h, w], "counts": [int, ...]}


def encode(binary_mask: np.ndarray) -> Mask:
    """Boolean/uint8 (H,W) array -> RLE dict. Column-major, starts with a 0-run."""
    m = np.asarray(binary_mask)
    if m.ndim != 2:
        raise ValueError(f"expected 2D mask, got shape {m.shape}")
    h, w = m.shape
    flat = np.asfortranarray(m).ravel(order="F").astype(np.uint8)
    if flat.size == 0:
        return {"size": [h, w], "counts": []}
    # positions where the value changes
    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(bounds)
    counts = runs.tolist()
    if flat[0] != 0:
        counts = [0] + counts  # COCO always starts with a background run
    return {"size": [h, w], "counts": [int(c) for c in counts]}


def decode(rle: Mask) -> np.ndarray:
    """RLE dict -> boolean (H,W) array."""
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = _decode_coco_string(counts)
    total = h * w
    flat = np.zeros(total, dtype=bool)
    pos = 0
    val = False
    for c in counts:
        c = int(c)
        if c:
            end = min(pos + c, total)
            if val:
                flat[pos:end] = True
            pos = end
        val = not val
        if pos >= total:
            break
    return flat.reshape((h, w), order="F")


def area(rle: Mask) -> int:
    """Pixel count without decoding."""
    counts = rle["counts"]
    if isinstance(counts, str):
        counts = _decode_coco_string(counts)
    return int(sum(int(c) for c in counts[1::2]))


def bbox(rle: Mask) -> np.ndarray:
    """Tight xyxy box around the mask. Returns zeros for an empty mask."""
    m = decode(rle)
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return np.zeros(4, dtype=np.float32)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def mask_iou(a: Mask, b: Mask) -> float:
    if a["size"] != b["size"]:
        raise ValueError(f"size mismatch {a['size']} vs {b['size']}")
    ma, mb = decode(a), decode(b)
    inter = int(np.count_nonzero(ma & mb))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(ma | mb))
    return inter / union


def mask_iou_matrix(a: list[Mask], b: list[Mask]) -> np.ndarray:
    """Pairwise mask IoU via bit-packing.

    Decoding once into a packed uint64 matrix turns each pairwise IoU into a
    popcount over H*W/64 words, which is ~40x faster than repeated boolean
    decode for the cluster sizes we see in dense traffic.
    """
    if not a or not b:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    size = a[0]["size"]
    pa = _pack_many(a, size)
    pb = _pack_many(b, size)
    popa = _popcount(pa).sum(axis=1)
    popb = _popcount(pb).sum(axis=1)
    out = np.zeros((len(a), len(b)), dtype=np.float32)
    for i in range(len(a)):
        inter = _popcount(pa[i][None, :] & pb).sum(axis=1)
        union = popa[i] + popb - inter
        out[i] = inter / np.maximum(union, 1)
    return out


def _pack_many(masks: list[Mask], size: list[int]) -> np.ndarray:
    h, w = size
    n_bits = h * w
    n_words = (n_bits + 63) // 64
    out = np.zeros((len(masks), n_words), dtype=np.uint64)
    for i, m in enumerate(masks):
        if m["size"] != size:
            raise ValueError("all masks must share a size")
        flat = decode(m).ravel(order="F")
        padded = np.zeros(n_words * 64, dtype=bool)
        padded[:n_bits] = flat
        out[i] = np.packbits(padded.reshape(-1, 64), axis=1, bitorder="little").view(np.uint64).ravel()
    return out


_POP_TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
# numpy 2.0 added a vectorized popcount intrinsic; it is roughly 8x the
# byte-table lookup, which dominates mask IoU on a dense frame.
_HAS_BITWISE_COUNT = hasattr(np, "bitwise_count")


def _popcount(x: np.ndarray) -> np.ndarray:
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(x).astype(np.int64)
    return _POP_TABLE[x.view(np.uint8).reshape(*x.shape, 8)].sum(axis=-1)


def merge(masks: Iterable[Mask]) -> Mask | None:
    """Union of several masks."""
    acc: np.ndarray | None = None
    size: list[int] | None = None
    for m in masks:
        d = decode(m)
        if acc is None:
            acc, size = d.copy(), m["size"]
        else:
            acc |= d
    if acc is None or size is None:
        return None
    return encode(acc)


def crop_to_box(rle: Mask, box: np.ndarray) -> Mask:
    """Zero out everything outside `box` (xyxy). Used to keep a SAM mask inside
    the detector box it was prompted with."""
    m = decode(rle)
    h, w = m.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    out = np.zeros_like(m)
    if x2 > x1 and y2 > y1:
        out[y1:y2, x1:x2] = m[y1:y2, x1:x2]
    return encode(out)


def largest_component(rle: Mask) -> Mask:
    """Keep only the largest 4-connected blob.

    SAM routinely returns a mask with speckle far from the prompt; for traffic
    objects the correct answer is always one connected blob.
    """
    m = decode(rle)
    labels, n = _label_components(m)
    if n <= 1:
        return rle
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    keep = int(np.argmax(counts))
    return encode(labels == keep)


def _label_components(m: np.ndarray) -> tuple[np.ndarray, int]:
    """4-connected labeling via iterative union-find on run segments.

    Row-run based, so cost scales with the number of runs rather than pixels.
    """
    h, w = m.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    next_label = 1
    for y in range(h):
        row = m[y]
        if not row.any():
            continue
        padded = np.concatenate(([False], row, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        for s, e in zip(starts, ends):
            cur = 0
            if y > 0:
                above = labels[y - 1, s:e]
                nz = above[above > 0]
                if nz.size:
                    cur = int(nz.min())
                    for v in np.unique(nz):
                        union(cur, int(v))
            if cur == 0:
                cur = next_label
                parent.append(next_label)
                next_label += 1
            labels[y, s:e] = cur
    if next_label == 1:
        return labels, 0
    # flatten
    remap = np.zeros(next_label, dtype=np.int32)
    for i in range(1, next_label):
        remap[i] = find(i)
    uniq = np.unique(remap[1:])
    compact = np.zeros(next_label, dtype=np.int32)
    for new_id, old in enumerate(uniq, start=1):
        compact[remap == old] = new_id
    compact[0] = 0
    labels = compact[labels]
    return labels, len(uniq)


def to_polygons(rle: Mask, epsilon: float = 1.5, max_points: int = 200) -> list[list[float]]:
    """Mask -> simplified polygon(s) as flat [x0,y0,x1,y1,...] lists.

    CVAT and most human-facing tools want polygons, not RLE, so an annotator
    can grab a vertex and drag it.
    """
    m = decode(rle)
    labels, n = _label_components(m)
    polys: list[list[float]] = []
    for comp in range(1, max(n, 1) + 1):
        blob = labels == comp if n else m
        if not blob.any():
            continue
        contour = _trace_contour(blob)
        if len(contour) < 3:
            continue
        simple = _rdp(contour, epsilon)
        if len(simple) > max_points:
            step = len(simple) // max_points + 1
            simple = simple[::step]
        polys.append([float(v) for pt in simple for v in pt])
        if n == 0:
            break
    return polys


def _trace_contour(blob: np.ndarray) -> np.ndarray:
    """Moore-neighbor boundary tracing of the outer contour."""
    ys, xs = np.nonzero(blob)
    if xs.size == 0:
        return np.zeros((0, 2))
    start = (int(ys[0]), int(xs[0]))
    h, w = blob.shape
    # 8-neighbourhood, clockwise from west
    nbrs = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]
    contour = [start]
    cur = start
    back = 0
    for _ in range(4 * h * w):
        found = False
        for k in range(8):
            d = (back + 1 + k) % 8
            dy, dx = nbrs[d]
            ny, nx = cur[0] + dy, cur[1] + dx
            if 0 <= ny < h and 0 <= nx < w and blob[ny, nx]:
                back = (d + 4 + 1) % 8
                cur = (ny, nx)
                contour.append(cur)
                found = True
                break
        if not found:
            break
        if cur == start and len(contour) > 2:
            break
    return np.array([(x, y) for y, x in contour], dtype=np.float64)


def _rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification (iterative, no recursion
    limit surprises on long contours)."""
    n = len(points)
    if n < 3:
        return points
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = points[j] - points[i]
        norm = np.hypot(*seg)
        if norm < 1e-9:
            d = np.hypot(*(points[i + 1 : j] - points[i]).T)
        else:
            rel = points[i + 1 : j] - points[i]
            d = np.abs(rel[:, 0] * seg[1] - rel[:, 1] * seg[0]) / norm
        if d.size == 0:
            continue
        k = int(np.argmax(d))
        if d[k] > epsilon:
            idx = i + 1 + k
            keep[idx] = True
            stack.append((i, idx))
            stack.append((idx, j))
    return points[keep]


def from_polygons(polys: list[list[float]], height: int, width: int) -> Mask:
    """Rasterize polygon(s) back to RLE using an even-odd scanline fill."""
    canvas = np.zeros((height, width), dtype=bool)
    for flat in polys:
        pts = np.asarray(flat, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 3:
            continue
        _fill_polygon(canvas, pts)
    return encode(canvas)


def _fill_polygon(canvas: np.ndarray, pts: np.ndarray) -> None:
    h, w = canvas.shape
    y_min = max(0, int(np.floor(pts[:, 1].min())))
    y_max = min(h - 1, int(np.ceil(pts[:, 1].max())))
    xs_all = pts[:, 0]
    ys_all = pts[:, 1]
    xs_next = np.roll(xs_all, -1)
    ys_next = np.roll(ys_all, -1)
    for y in range(y_min, y_max + 1):
        yc = y + 0.5
        lower = np.minimum(ys_all, ys_next)
        upper = np.maximum(ys_all, ys_next)
        hit = (lower <= yc) & (yc < upper)
        if not hit.any():
            continue
        dy = ys_next[hit] - ys_all[hit]
        t = (yc - ys_all[hit]) / dy
        xints = np.sort(xs_all[hit] + t * (xs_next[hit] - xs_all[hit]))
        for a, b in zip(xints[0::2], xints[1::2]):
            x0 = max(0, int(np.ceil(a - 0.5)))
            x1 = min(w - 1, int(np.floor(b - 0.5)))
            if x1 >= x0:
                canvas[y, x0 : x1 + 1] = True


# ---------------------------------------------------------------------------
# COCO ASCII counts string
# ---------------------------------------------------------------------------


def to_coco(rle: Mask) -> dict:
    """Convert int-list counts to COCO's compressed ASCII string form."""
    counts = rle["counts"]
    if isinstance(counts, str):
        return dict(rle)
    return {"size": list(rle["size"]), "counts": _encode_coco_string(counts)}


def from_coco(rle: dict) -> Mask:
    counts = rle["counts"]
    if isinstance(counts, (bytes, bytearray)):
        counts = counts.decode("ascii")
    if isinstance(counts, str):
        counts = _decode_coco_string(counts)
    return {"size": list(rle["size"]), "counts": [int(c) for c in counts]}


def _encode_coco_string(counts: list[int]) -> str:
    out = []
    for i, c in enumerate(counts):
        x = int(c)
        if i > 2:
            x -= int(counts[i - 2])
        more = True
        while more:
            chunk = x & 0x1F
            x >>= 5
            if chunk & 0x10:  # noqa: SIM108 - mirrors the LEB128 sign rule
                more = x != -1
            else:
                more = x != 0
            if more:
                chunk |= 0x20
            out.append(chr(chunk + 48))
    return "".join(out)


def _decode_coco_string(s: str) -> list[int]:
    counts: list[int] = []
    p = 0
    n = len(s)
    while p < n:
        x = 0
        k = 0
        more = True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    return counts
