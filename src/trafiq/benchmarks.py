"""Throughput measurement for the data path.

The claim this project makes is that the *data* side, not the model, is usually
what makes labeling slow. That claim should be checkable, so `trafiq bench`
measures the stages that actually consume wall-clock time on a labeling run:
image decode, sharded vs loose reads, mask encode/decode, and the geometric 3D
pipeline. Numbers come from the machine in front of you rather than from a
README table.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def _time(fn: Callable[[], int], repeats: int = 1) -> tuple[int, float]:
    best = float("inf")
    items = 0
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        items = fn()
        best = min(best, time.perf_counter() - t0)
    return items, best


def _result(name: str, items: int, seconds: float, unit: str) -> dict[str, Any]:
    return {
        "name": name,
        "items": items,
        "seconds": round(seconds, 4),
        "rate": items / seconds if seconds > 0 else 0.0,
        "unit": unit,
    }


def run_bench(
    dataset: Path | None = None,
    *,
    workers: int = 8,
    repeats: int = 1,
    compare_shards: bool = False,
    n_synth_frames: int = 12,
) -> list[dict[str, Any]]:
    from trafiq.io.dataset import Dataset
    from trafiq.io.synthetic import make_demo_dataset

    results: list[dict[str, Any]] = []
    tmp: Path | None = None
    if dataset is None:
        tmp = Path(tempfile.mkdtemp(prefix="trafiq-bench-"))
        make_demo_dataset(tmp, n_frames=n_synth_frames, seed=1)
        dataset = tmp

    try:
        ds = Dataset.from_directory(dataset)
        results.extend(_bench_io(ds, workers, repeats, compare_shards))
        results.extend(_bench_masks(repeats))
        results.extend(_bench_geometry(repeats))
        results.extend(_bench_pointcloud(ds, repeats))
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    return results


def _bench_io(ds, workers: int, repeats: int, compare_shards: bool) -> list[dict[str, Any]]:
    out = []

    def decode_serial() -> int:
        n = 0
        for f in ds:
            if ds.load_image(f) is not None:
                n += 1
        return n

    items, secs = _time(decode_serial, repeats)
    out.append(_result("image decode (1 thread)", items, secs, "img/s"))

    def decode_parallel() -> int:
        n = 0
        for ctx in ds.contexts(with_points=False, num_workers=workers):
            if ctx.image is not None:
                n += 1
        return n

    items, secs = _time(decode_parallel, repeats)
    out.append(_result(f"image decode ({workers} threads)", items, secs, "img/s"))

    if compare_shards:
        from trafiq.io.dataset import Dataset

        tmp = Path(tempfile.mkdtemp(prefix="trafiq-shards-"))
        try:
            ds.pack_shards(tmp)
            sharded = Dataset(list(ds), root=ds.root, shards=ds.shards, name="sharded")

            def decode_shards() -> int:
                n = 0
                for ctx in sharded.contexts(with_points=False, num_workers=workers):
                    if ctx.image is not None:
                        n += 1
                return n

            items, secs = _time(decode_shards, repeats)
            out.append(_result(f"shard decode ({workers} threads)", items, secs, "img/s"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return out


def _bench_masks(repeats: int) -> list[dict[str, Any]]:
    from trafiq.core import rle

    rng = np.random.default_rng(0)
    masks_raw = []
    for _ in range(200):
        m = np.zeros((540, 960), dtype=bool)
        y, x = rng.integers(0, 400), rng.integers(0, 800)
        m[y : y + rng.integers(20, 130), x : x + rng.integers(20, 150)] = True
        masks_raw.append(m)

    encoded: list[dict] = []

    def do_encode() -> int:
        encoded.clear()
        encoded.extend(rle.encode(m) for m in masks_raw)
        return len(encoded)

    items, secs = _time(do_encode, repeats)
    out = [_result("RLE encode 960x540", items, secs, "mask/s")]

    def do_decode() -> int:
        for e in encoded:
            rle.decode(e)
        return len(encoded)

    items, secs = _time(do_decode, repeats)
    out.append(_result("RLE decode 960x540", items, secs, "mask/s"))

    def do_iou() -> int:
        rle.mask_iou_matrix(encoded[:60], encoded[60:120])
        return 60 * 60

    items, secs = _time(do_iou, repeats)
    out.append(_result("mask IoU pairs", items, secs, "pair/s"))
    return out


def _bench_geometry(repeats: int) -> list[dict[str, Any]]:
    from trafiq.core.geometry import batched_nms, bev_iou, box_iou

    rng = np.random.default_rng(1)
    boxes = rng.random((2000, 4)).astype(np.float32) * 900
    boxes[:, 2:] += boxes[:, :2] + 10
    scores = rng.random(2000).astype(np.float32)
    cls = rng.integers(0, 12, 2000)

    def iou_pairs() -> int:
        box_iou(boxes[:1000], boxes[1000:])
        return 1000 * 1000

    items, secs = _time(iou_pairs, repeats)
    out = [_result("box IoU pairs", items, secs, "pair/s")]

    def do_nms() -> int:
        batched_nms(boxes, scores, cls, 0.5)
        return len(boxes)

    items, secs = _time(do_nms, repeats)
    out.append(_result("class-aware NMS", items, secs, "box/s"))

    b3 = np.zeros((300, 7))
    b3[:, :2] = rng.random((300, 2)) * 60
    b3[:, 3:6] = rng.random((300, 3)) * 4 + 1
    b3[:, 6] = rng.random(300) * np.pi

    def do_bev() -> int:
        bev_iou(b3[:150], b3[150:])
        return 150 * 150

    items, secs = _time(do_bev, repeats)
    out.append(_result("rotated BEV IoU pairs", items, secs, "pair/s"))
    return out


def _bench_pointcloud(ds, repeats: int) -> list[dict[str, Any]]:
    from trafiq.labeling.pointcloud import (
        ClusterConfig,
        cluster_spherical,
        propose_boxes3d,
        remove_ground,
    )

    pts = None
    for f in ds:
        pts = ds.load_points(f)
        if pts is not None and len(pts):
            break
    if pts is None or len(pts) == 0:
        return []

    out = []

    def ground() -> int:
        remove_ground(pts, method="grid")
        return len(pts)

    items, secs = _time(ground, repeats)
    out.append(_result("ground removal", items, secs, "pt/s"))

    def cluster() -> int:
        nonground, _ = remove_ground(pts, method="grid")
        cluster_spherical(pts[nonground])
        return len(pts)

    items, secs = _time(cluster, repeats)
    out.append(_result("cluster (ground+spherical)", items, secs, "pt/s"))

    def full() -> int:
        propose_boxes3d(pts, ClusterConfig())
        return 1

    items, secs = _time(full, repeats)
    out.append(_result("3D proposals per frame", items, secs, "frame/s"))
    return out


def format_results(results: list[dict[str, Any]]) -> str:
    lines = [f"{'stage':<30}{'items':>10}{'seconds':>10}{'rate':>16}"]
    for r in results:
        lines.append(
            f"{r['name']:<30}{r['items']:>10}{r['seconds']:>10.3f}"
            f"{r['rate']:>10.1f} {r['unit']:<5}"
        )
    return "\n".join(lines)
