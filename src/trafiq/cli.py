"""trafiq command line.

Commands are the verbs of a labeling job:

    trafiq demo         make a synthetic dataset to try everything on
    trafiq info         what is in a dataset / which backends are installed
    trafiq pack         rewrite loose files into shards (the speed fix)
    trafiq label        run auto-labeling
    trafiq track        assign ids, vote classes, fill gaps
    trafiq check        run the guideline and domain rules
    trafiq triage       rank instances for human review
    trafiq eval         score labels against ground truth or another source
    trafiq convert      move labels between CVAT / COCO / YOLO / KITTI
    trafiq preview      render overlays to look at
    trafiq bench        measure throughput of the data path
    trafiq nuscenes     import nuScenes: six surround cameras, LiDAR, 360-degree labels
    trafiq kitti-raw    import a real KITTI raw drive with its 3D ground truth
    trafiq train-objectness  learn object-vs-background from labeled LiDAR
    trafiq calibrate-priors  fit the size priors to the fleet in your 3D labels
    trafiq cvat-push    create CVAT tasks with the auto-labels as pre-annotations
    trafiq cvat-pull    read a reviewed CVAT task back and measure the edits
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from trafiq.core.types import InstanceTable
from trafiq.taxonomy import load_taxonomy

# Windows consoles default to cp1252, which cannot encode Vietnamese class
# names. Every output path in this tool carries them, so force UTF-8 rather
# than making users set PYTHONIOENCODING.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        with contextlib.suppress(Exception):
            _stream.reconfigure(encoding="utf-8")

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Auto-labeling and data engine for 2D/3D traffic scenes (Vietnam-first).",
)
console = Console()


def _open_dataset(path: Path):
    """Load a dataset, turning expected failures into a clean CLI message.

    A wrong path is the most common first mistake with this tool; a rich
    traceback for it just buries the one line that matters.
    """
    from trafiq.io.dataset import Dataset

    if not Path(path).exists():
        raise typer.BadParameter(f"{path} does not exist")
    try:
        return Dataset.from_directory(path)
    except FileNotFoundError as e:
        raise typer.BadParameter(
            f"{e}. A dataset is a folder of images (optionally paired with "
            f"point clouds), or a folder containing frames.json"
        ) from None


def _load_labels(path: Path) -> InstanceTable:
    if path.suffix == ".npz":
        return InstanceTable.from_npz(path)
    raise typer.BadParameter(f"expected a .npz label file, got {path}")


def _print_kv(title: str, data: dict) -> None:
    t = Table(title=title, show_header=False, box=None, pad_edge=False)
    t.add_column(style="cyan", no_wrap=True)
    t.add_column()
    for k, v in data.items():
        t.add_row(str(k), str(v))
    console.print(t)


# ---------------------------------------------------------------------------


@app.command()
def demo(
    out: Path = typer.Argument(Path("demo_dataset"), help="output directory"),
    frames: int = typer.Option(20, help="number of frames"),
    vehicles: int = typer.Option(26, help="actors in the scene"),
    seed: int = typer.Option(0),
    night: bool = typer.Option(False, help="night-time lighting"),
    rain: bool = typer.Option(False, help="rain streaks and haze"),
    no_lidar: bool = typer.Option(False, "--no-lidar", help="skip point clouds"),
) -> None:
    """Generate a synthetic traffic dataset with exact 2D+3D ground truth."""
    from trafiq.io.synthetic import make_demo_dataset

    t0 = time.perf_counter()
    with console.status(f"rendering {frames} frames..."):
        root = make_demo_dataset(
            out, n_frames=frames, seed=seed, n_vehicles=vehicles,
            night=night, rain=rain, with_lidar=not no_lidar,
        )
    gt = InstanceTable.from_npz(root / "ground_truth.npz")
    _print_kv(
        f"demo dataset -> {root}",
        {
            "frames": frames,
            "instances": len(gt),
            "with 3D boxes": int((~np.isnan(gt.box3d[:, 0])).sum()),
            "with masks": sum(m is not None for m in gt.masks),
            "elapsed": f"{time.perf_counter() - t0:.1f}s",
        },
    )
    console.print(f"\nnext:  [bold]trafiq label {root}[/bold]")


@app.command()
def info(
    dataset: Path | None = typer.Argument(None, help="dataset directory"),
    labels: Path | None = typer.Option(None, help="a .npz label file to summarize"),
    taxonomy: str | None = typer.Option(None, help="taxonomy name or YAML path"),
) -> None:
    """Show dataset contents, label statistics and backend availability."""
    from trafiq.models import registry_report
    from trafiq.quality import summarize

    if dataset is None and labels is None:
        console.print(registry_report())
        return

    tax = load_taxonomy(taxonomy)
    if dataset is not None:
        ds = _open_dataset(dataset)
        _print_kv(
            f"dataset {ds.name}",
            {
                "frames": len(ds),
                "images": sum(f.image_path is not None for f in ds),
                "point clouds": sum(f.points_path is not None for f in ds),
                "sharded": ds.shards is not None,
                "has ground truth": ds.ground_truth is not None,
                "resolution": f"{ds[0].width}x{ds[0].height}" if len(ds) else "-",
            },
        )
        if labels is None and ds.ground_truth is not None:
            table = ds.ground_truth
        elif labels is None:
            return
        else:
            table = _load_labels(labels)
    else:
        table = _load_labels(labels)

    s = summarize(table, tax)
    counts = s.pop("class_counts", {})
    _print_kv("labels", s)
    if counts:
        t = Table(title="classes", box=None)
        t.add_column("class", style="cyan")
        t.add_column("vi")
        t.add_column("count", justify="right")
        for name, c in list(counts.items())[:25]:
            cdef = tax.get(name)
            t.add_row(name, cdef.vi if cdef else "", str(c))
        console.print(t)


@app.command()
def pack(
    dataset: Path = typer.Argument(..., help="dataset directory"),
    out: Path | None = typer.Option(None, help="shard output dir (default <dataset>/shards)"),
    max_mb: int = typer.Option(512, help="max shard size in MB"),
) -> None:
    """Pack a dataset's files into .tfq shards for sequential reads."""
    ds = _open_dataset(dataset)
    t0 = time.perf_counter()
    with console.status("packing..."):
        paths = ds.pack_shards(out, max_bytes=max_mb * 1024 * 1024)
    total = sum(p.stat().st_size for p in paths)
    _print_kv(
        "packed",
        {
            "shards": len(paths),
            "total size": f"{total / 1e6:.1f} MB",
            "records": len(ds.shards) if ds.shards else 0,
            "elapsed": f"{time.perf_counter() - t0:.1f}s",
        },
    )


@app.command()
def label(
    dataset: Path = typer.Argument(..., help="dataset directory"),
    out: Path | None = typer.Option(None, help="output .npz (default <dataset>/labels.npz)"),
    config: Path | None = typer.Option(None, help="pipeline YAML; CLI flags override it"),
    detector2d: str | None = typer.Option(None, help="2D backend, e.g. yolo / owl / torchvision"),
    detector3d: str | None = typer.Option("lidar_cluster", help="3D backend, or 'none'"),
    segmenter: str | None = typer.Option(None, help="segmenter backend, e.g. sam"),
    weights: str | None = typer.Option(None, help="weights path for the 2D backend"),
    sam_checkpoint: str | None = typer.Option(None, help="checkpoint for the segmenter"),
    taxonomy: str | None = typer.Option(None),
    min_score: float = typer.Option(0.15),
    nms: str = typer.Option("soft", help="soft | hard | none"),
    workers: int = typer.Option(8, help="IO/decode threads"),
    limit: int | None = typer.Option(None, help="only the first N frames"),
    scenes: str | None = typer.Option(None, help="only frames of these comma-separated scene ids"),
    do_track: bool = typer.Option(True, "--track/--no-track", help="assign track ids"),
    traffic: str | None = typer.Option(None, help="side of the road traffic keeps to, right "
                                       "(Vietnam) or left; default: what the importer recorded"),
    triage: bool = typer.Option(True, "--triage/--no-triage", help="score uncertainty"),
) -> None:
    """Run the auto-labeling pipeline over a dataset."""
    from trafiq.labeling.stages import PipelineSpec, build_pipeline

    tax = load_taxonomy(taxonomy)
    ds = _open_dataset(dataset)
    indices = None
    if scenes:
        wanted = set(scenes.split(","))
        indices = [i for i in range(len(ds)) if ds.frames[i].scene_id in wanted]
        if not indices:
            raise typer.BadParameter(f"no frames with scene ids {sorted(wanted)}")
    if limit:
        # the first N frames of the selection (of the scenes, when given)
        indices = (indices if indices is not None else list(range(len(ds))))[:limit]
    has_points = any(f.points_path for f in ds)

    if config:
        spec = PipelineSpec.from_yaml(config)
        # explicit flags win over the file, so a config is a starting point
        # rather than something you have to edit for a one-off run
        if detector2d is not None:
            spec.detector2d = detector2d
        if detector3d != "lidar_cluster":
            spec.detector3d = None if detector3d in (None, "none") else detector3d
        if segmenter is not None:
            spec.segmenter = segmenter
    else:
        spec = PipelineSpec(
            detector2d=detector2d,
            detector3d=None if (detector3d in (None, "none")) else detector3d,
            segmenter=segmenter,
            nms=None if nms == "none" else nms,
            min_score=min_score,
        )
    if weights:
        spec.detector2d_args = {**spec.detector2d_args, "weights": weights}
    if sam_checkpoint:
        spec.segmenter_args = {**spec.segmenter_args, "checkpoint": sam_checkpoint}
    if not spec.detector2d and not spec.detector3d:
        raise typer.BadParameter("need at least one of --detector2d / --detector3d")
    if spec.detector3d and not has_points:
        console.print("[yellow]dataset has no point clouds; disabling the 3D detector[/yellow]")
        spec.detector3d = None
        if not spec.detector2d:
            raise typer.BadParameter("no point clouds and no --detector2d given")

    try:
        pipe = build_pipeline(spec, tax, has_points=has_points)
    except ImportError as e:
        # the registry already names the missing package and the pip extra;
        # a traceback on top of that just hides it. markup=False because the
        # hint contains "trafiq[yolo]" and rich would eat the bracket as a tag.
        console.print(str(e), style="red", markup=False)
        raise typer.Exit(code=1) from None
    console.print(f"[dim]{pipe}[/dim]")

    t0 = time.perf_counter()
    contexts = ds.contexts(
        with_image=True, with_points=has_points, num_workers=workers, indices=indices
    )
    n_frames = len(indices) if indices else len(ds)
    with console.status("labeling..."):
        table = pipe.collect(contexts)
    elapsed = time.perf_counter() - t0

    if do_track and len(table):
        from trafiq.labeling.track import (
            refine_tracks_3d,
            resolve_headings,
            resolve_rider_tracks,
            track_table,
            track_table_3d,
            vote_classes,
            vouch_for_tracks,
        )

        used = [ds[i] for i in indices] if indices else list(ds)
        if used and all(f.ego_pose is not None for f in used) and                 (~np.isnan(table.box3d[:, 0])).any():
            # surround rigs and moving platforms: follow 3D boxes in the world
            poses = {f.index: f.ego_pose for f in used}
            times = {f.index: f.timestamp for f in used}
            track_table_3d(table, poses, times, taxonomy=tax)
            console.print("[dim]tracked in 3D (world frame, ego poses)[/dim]")
            sides = {f.index: (traffic or f.tags.get("traffic")) for f in used}
            hc = resolve_headings(table, poses, times, taxonomy=tax, traffic=sides)
            console.print(f"[dim]headings: {hc['moving']} from motion, {hc['propagated']} from "
                          f"their track, {hc['shape']} from the roof line, "
                          f"{hc['unsure']} flagged heading_unsure ({hc['side']} of them "
                          f"turned the way traffic on their side faces), {hc['axis']} box "
                          f"axes turned 90 degrees[/dim]")
            table, rc = refine_tracks_3d(table, poses, times, taxonomy=tax,
                                         sensor_origin=spec.cluster.sensor_origin)
            console.print(f"[dim]tracks: {rc['resized']} boxes given their track's size, "
                          f"{rc['filled']} missed frames filled[/dim]")
        else:
            track_table(table)
        riders = resolve_rider_tracks(table, tax)
        if riders:
            console.print(f"[dim]{riders} person labels resolved to riders by their track[/dim]")
        changed = vote_classes(table)
        console.print(f"[dim]track voting fixed {changed} class labels[/dim]")
        vouched = vouch_for_tracks(table)
        if vouched:
            console.print(f"[dim]{vouched} unconfirmed frames of camera-confirmed tracks "
                          f"raised to their track's score[/dim]")
    if triage and len(table):
        from trafiq.quality import score_uncertainty

        score_uncertainty(table, tax)
    stuff = getattr(pipe, "stuff", None)
    if stuff is not None and len(stuff):
        stuff_path = (out or Path(dataset) / "labels.npz")
        stuff_path = stuff_path.with_name(stuff_path.stem + "_stuff.npz")
        stuff.to_npz(stuff_path)
        console.print(f"[dim]{len(stuff)} stuff regions (road, sky, ...) -> {stuff_path}[/dim]")

    table.meta["taxonomy"] = tax.name
    table.meta["pipeline"] = pipe.report()
    dest = out or (Path(dataset) / "labels.npz")
    table.to_npz(dest)

    console.print()
    console.print(pipe.format_report())
    console.print()
    _print_kv(
        "done",
        {
            "instances": len(table),
            "frames": n_frames,
            "fps": f"{n_frames / elapsed:.2f}",
            "written": str(dest),
        },
    )


@app.command()
def track(
    labels: Path = typer.Argument(..., help="label .npz"),
    out: Path | None = typer.Option(None),
    interpolate: bool = typer.Option(True, "--interpolate/--no-interpolate"),
    max_gap: int = typer.Option(6, help="largest gap to fill, in frames"),
    drop_short: int = typer.Option(0, help="drop tracks shorter than N frames"),
) -> None:
    """Assign track ids, vote classes along tracks, and fill gaps."""
    from trafiq.labeling.track import (
        drop_short_tracks,
        interpolate_gaps,
        track_lengths,
        track_table,
        vote_classes,
    )

    table = _load_labels(labels)
    before = len(table)
    track_table(table)
    changed = vote_classes(table)
    if drop_short > 1:
        table = drop_short_tracks(table, drop_short)
    if interpolate:
        table = interpolate_gaps(table, max_gap=max_gap)
    lengths = track_lengths(table)
    dest = out or labels
    table.to_npz(dest)
    _print_kv(
        "tracked",
        {
            "instances": f"{before} -> {len(table)}",
            "tracks": len(lengths),
            "median track length": int(np.median(list(lengths.values()))) if lengths else 0,
            "class labels corrected": changed,
            "written": str(dest),
        },
    )


@app.command()
def check(
    labels: Path = typer.Argument(..., help="label .npz, or a CVAT XML file"),
    dataset: Path | None = typer.Option(None, help="dataset dir, for image sizes"),
    taxonomy: str | None = typer.Option(None),
    rules: str | None = typer.Option(None, help="comma-separated rule subset"),
    list_rules: bool = typer.Option(False, "--list", help="list available rules and exit"),
    json_out: Path | None = typer.Option(None, help="write findings as JSON"),
) -> None:
    """Run guideline and domain rules over a set of labels."""
    from trafiq.quality.rules import available_rules, format_violations
    from trafiq.quality.rules import check as run_check

    if list_rules:
        for r in available_rules():
            console.print(f"  {r}")
        return

    tax = load_taxonomy(taxonomy)
    frames: list = []
    if labels.suffix.lower() == ".xml":
        from trafiq.export.cvat import read_cvat_xml

        table, frames, tax = read_cvat_xml(labels, tax)
    else:
        table = _load_labels(labels)
        if dataset:
            frames = list(_open_dataset(dataset))

    only = [r.strip() for r in rules.split(",")] if rules else None
    violations = run_check(table, frames, tax, only=only)
    console.print(format_violations(violations, len(table)))

    if json_out:
        payload = [
            {"rule": v.rule, "severity": v.severity, "message": v.message,
             "count": len(v), "rows": v.rows.tolist()}
            for v in violations
        ]
        json_out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        console.print(f"[dim]wrote {json_out}[/dim]")
    if any(v.severity == "error" for v in violations):
        raise typer.Exit(code=1)


@app.command()
def triage(
    labels: Path = typer.Argument(..., help="label .npz"),
    out: Path | None = typer.Option(None, help="write the flagged table back"),
    fraction: float = typer.Option(0.15, help="share of instances to queue"),
    budget: int | None = typer.Option(None, help="absolute number to queue"),
    taxonomy: str | None = typer.Option(None),
    by_track: bool = typer.Option(True, "--by-track/--by-instance"),
    show: int = typer.Option(15, help="rows to print"),
) -> None:
    """Rank instances by how likely they are to need a human edit."""
    from trafiq.quality import flag_for_review, review_queue, score_uncertainty

    tax = load_taxonomy(taxonomy)
    table = _load_labels(labels)
    score_uncertainty(table, tax)
    queue = review_queue(table, budget=budget, fraction=fraction, by_track=by_track)
    flag_for_review(table, queue)

    t = Table(title=f"review queue: {len(queue)} of {len(table)} instances", box=None)
    for col, just in (("row", "right"), ("frame", "right"), ("class", "left"),
                      ("score", "right"), ("uncert", "right"), ("track", "right")):
        t.add_column(col, justify=just)
    for r in queue[:show]:
        cdef = tax.get(int(table.class_id[r]))
        t.add_row(
            str(int(r)), str(int(table.frame_idx[r])), cdef.name if cdef else "?",
            f"{float(table.score[r]):.2f}", f"{float(table.uncertainty[r]):.2f}",
            str(int(table.track_id[r])),
        )
    console.print(t)
    dest = out or labels
    table.to_npz(dest)
    console.print(f"[dim]flagged rows written to {dest}[/dim]")


@app.command()
def evaluate(
    pred: Path = typer.Argument(..., help="predicted labels (.npz or .xml)"),
    gt: Path = typer.Argument(..., help="ground-truth labels (.npz or .xml)"),
    kind: str = typer.Option("box2d", help="box2d | mask | bev | box3d"),
    taxonomy: str | None = typer.Option(None),
    confusion: bool = typer.Option(False, help="also print a confusion matrix"),
    class_agnostic: bool = typer.Option(False, "--class-agnostic",
        help="ignore class labels: measures localization only"),
    json_out: Path | None = typer.Option(None),
    top: int = typer.Option(15, help="classes to show"),
) -> None:
    """Score one set of labels against another."""
    from trafiq.evaluate import confusion_matrix, format_confusion
    from trafiq.evaluate import evaluate as run_eval

    tax = load_taxonomy(taxonomy)

    def load(p: Path):
        if p.suffix.lower() == ".xml":
            from trafiq.export.cvat import read_cvat_xml

            t, _, _ = read_cvat_xml(p, tax)
            return t
        return _load_labels(p)

    p_table, g_table = load(pred), load(gt)
    res = run_eval(p_table, g_table, tax, kind=kind, class_agnostic=class_agnostic)
    console.print(res.format(top=top))
    if confusion:
        cm, names = confusion_matrix(p_table, g_table, tax, kind=kind)
        console.print()
        console.print(format_confusion(cm, names))
    if json_out:
        json_out.write_text(json.dumps(res.to_dict(), indent=1), encoding="utf-8")
        console.print(f"[dim]wrote {json_out}[/dim]")


@app.command()
def convert(
    src: Path = typer.Argument(..., help="source labels (.npz / .xml / COCO .json / YOLO dir)"),
    dst: Path = typer.Argument(..., help="destination path or directory"),
    to: str = typer.Option(..., help="cvat | coco | yolo | kitti | npz"),
    dataset: Path | None = typer.Option(None, help="dataset dir, for frame metadata"),
    taxonomy: str | None = typer.Option(None),
    classes: str | None = typer.Option(None, help="comma-separated class subset, e.g. car,truck,bus,van"),
    masks: bool = typer.Option(True, "--masks/--no-masks"),
    tracks: bool = typer.Option(False, help="CVAT interpolation mode"),
) -> None:
    """Convert labels between annotation formats."""
    tax = load_taxonomy(taxonomy)
    frames: list = []
    suffix = src.suffix.lower()
    if suffix == ".xml":
        from trafiq.export.cvat import read_cvat_xml

        table, frames, tax = read_cvat_xml(src, tax)
    elif suffix == ".json":
        from trafiq.export.coco import read_coco

        table, frames, tax = read_coco(src, tax)
    elif suffix == ".npz":
        table = _load_labels(src)
    elif src.is_dir():
        from trafiq.export.yolo import read_yolo

        table, frames, tax = read_yolo(src, tax)
    else:
        raise typer.BadParameter(f"cannot read labels from {src}")

    if dataset:
        frames = list(_open_dataset(dataset))
    if not frames:
        raise typer.BadParameter(
            "frame sizes are unknown; pass --dataset so boxes can be normalized correctly"
        )

    subset = [c.strip() for c in classes.split(",")] if classes else None
    if to == "cvat":
        from trafiq.export.cvat import write_cvat_xml

        write_cvat_xml(dst, table, frames, tax, with_polygons=masks,
                       mode="interpolation" if tracks else "annotation")
    elif to == "coco":
        from trafiq.export.coco import write_coco

        write_coco(dst, table, frames, tax, with_masks=masks)
    elif to == "yolo":
        from trafiq.export.yolo import write_yolo

        write_yolo(dst, table, frames, tax, segmentation=masks, class_subset=subset)
    elif to == "kitti":
        from trafiq.export.kitti import write_kitti

        write_kitti(dst, table, frames, tax)
    elif to == "npz":
        table.to_npz(dst)
    else:
        raise typer.BadParameter(f"unknown target format {to!r}")
    _print_kv("converted", {"instances": len(table), "frames": len(frames),
                            "format": to, "written": str(dst)})


@app.command()
def preview(
    dataset: Path = typer.Argument(..., help="dataset directory"),
    labels: Path | None = typer.Option(None, help="labels .npz (default: ground truth)"),
    out: Path = typer.Option(Path("preview"), help="output directory"),
    frames: int = typer.Option(6, help="how many frames to render"),
    taxonomy: str | None = typer.Option(None),
    bev: bool = typer.Option(False, help="also render a bird's-eye view"),
    boxes3d: bool = typer.Option(False, help="draw projected 3D boxes"),
    vietnamese: bool = typer.Option(False, "--vi", help="Vietnamese class names"),
) -> None:
    """Render annotated frames to images you can actually look at."""
    from trafiq import viz

    tax = load_taxonomy(taxonomy)
    ds = _open_dataset(dataset)
    table = _load_labels(labels) if labels else ds.ground_truth
    if table is None:
        raise typer.BadParameter("no labels given and the dataset has no ground truth")

    groups = table.frame_slices()
    out.mkdir(parents=True, exist_ok=True)
    n = min(frames, len(ds))
    written = []
    for f in list(ds)[:n]:
        img = ds.load_image(f)
        if img is None:
            continue
        rows = groups.get(f.index, np.empty(0, dtype=np.int64))
        vis = viz.draw_instances(img, table, tax, rows=rows, show_track=True,
                                 vietnamese=vietnamese)
        if boxes3d and f.calib is not None and len(rows):
            b3 = table.box3d[rows]
            keep = ~np.isnan(b3[:, 0])
            if keep.any():
                vis = viz.draw_boxes3d(vis, b3[keep].astype(np.float64), f.calib)
        p = out / f"{f.index:06d}.jpg"
        viz.save_image(vis, p)
        written.append(p)
        if bev:
            pts = ds.load_points(f)
            b = viz.render_bev(table, pts, tax, rows=rows)
            viz.save_image(b, out / f"{f.index:06d}_bev.jpg")
    _print_kv("preview", {"frames": len(written), "directory": str(out)})


@app.command()
def bench(
    dataset: Path | None = typer.Argument(None, help="dataset to read (default: synthetic)"),
    workers: int = typer.Option(8),
    repeats: int = typer.Option(1),
    shards: bool = typer.Option(False, help="compare loose files against shards"),
) -> None:
    """Measure data-path throughput: decode, shard reads, and the 3D pipeline."""
    from trafiq.benchmarks import run_bench

    results = run_bench(dataset, workers=workers, repeats=repeats, compare_shards=shards)
    t = Table(title="throughput", box=None)
    t.add_column("stage", style="cyan")
    t.add_column("items", justify="right")
    t.add_column("seconds", justify="right")
    t.add_column("rate", justify="right")
    for r in results:
        t.add_row(r["name"], str(r["items"]), f"{r['seconds']:.2f}", f"{r['rate']:.1f} {r['unit']}")
    console.print(t)


@app.command()
def review(
    dataset: Path = typer.Argument(..., help="dataset directory"),
    labels: Path | None = typer.Option(None, help="labels .npz"),
    port: int = typer.Option(8777),
    host: str = typer.Option("127.0.0.1"),
    taxonomy: str | None = typer.Option(None),
) -> None:
    """Serve a local review UI for the highest-uncertainty instances."""
    from trafiq.review.server import serve

    tax = load_taxonomy(taxonomy)
    serve(dataset, labels, host=host, port=port, taxonomy=tax)


def _cvat_client(url: str, token: str | None, user: str | None, password: str | None):
    from trafiq.export.cvat_api import CvatClient

    if not token and not user:
        raise typer.BadParameter(
            "give --token (or CVAT_ACCESS_TOKEN), or --user (or CVAT_USER) with a password"
        )
    if user and not token and password is None:
        password = typer.prompt(f"CVAT password for {user}", hide_input=True)
    return CvatClient(url, token=token, username=user, password=password)


_CVAT_URL = typer.Option("http://localhost:8080", envvar="CVAT_URL", help="CVAT server")
_CVAT_TOKEN = typer.Option(None, envvar="CVAT_ACCESS_TOKEN", help="CVAT access token")
_CVAT_USER = typer.Option(None, envvar="CVAT_USER", help="CVAT username")
_CVAT_PASSWORD = typer.Option(None, envvar="CVAT_PASSWORD", help="prompted when omitted")


@app.command("kitti-raw")
def kitti_raw(
    drive: Path = typer.Argument(..., help="a KITTI raw drive folder, e.g. 2011_09_26/2011_09_26_drive_0005_sync"),
    out: Path = typer.Argument(..., help="dataset folder to write (frames.json + ground_truth.npz)"),
    calib: Path | None = typer.Option(None, help="folder with calib_*.txt (default: the drive's parent)"),
    camera: int = typer.Option(2, help="camera index; 2 is the left colour camera"),
) -> None:
    """Import a KITTI raw drive: real camera + LiDAR, with tracklets as ground truth."""
    from trafiq.io.kitti_raw import import_kitti_raw

    ds = import_kitti_raw(drive, out, calib_dir=calib, camera=camera)
    gt = ds.ground_truth
    _print_kv("KITTI raw import", {
        "frames": len(ds), "ground truth": len(gt) if gt is not None else 0,
        "written": out / "frames.json",
        "next": f"trafiq label {out} --config configs/kitti_raw.yaml",
    })


@app.command("nuscenes")
def nuscenes(
    root: Path = typer.Argument(..., help="nuScenes root (holds samples/, sweeps/, v1.0-*)"),
    out: Path = typer.Argument(..., help="dataset folder to write"),
    version: str = typer.Option("v1.0-mini", help="table version folder"),
    scenes: str | None = typer.Option(None, help="comma-separated scene names (default: all)"),
) -> None:
    """Import nuScenes keyframes: six surround cameras, LiDAR, 360-degree ground truth."""
    from trafiq.io.nuscenes import import_nuscenes

    ds = import_nuscenes(root, out, version=version,
                         scenes=scenes.split(",") if scenes else None)
    gt = ds.ground_truth
    _print_kv("nuScenes import", {
        "frames": len(ds), "cameras per frame": len(ds[0].views()) if len(ds) else 0,
        "ground truth": len(gt) if gt is not None else 0, "written": out / "frames.json",
        "next": f"trafiq label {out} --config configs/nuscenes_fusion.yaml",
    })


@app.command("calibrate-priors")
def calibrate_priors(
    labels: list[Path] = typer.Argument(..., help="human 3D labels: datasets (ground_truth.npz) "
                                        "or .npz/.xml label files, e.g. a reviewed cvat-pull"),
    out: Path = typer.Option(Path("taxonomy_calibrated.yaml"), help="taxonomy YAML to write"),
    taxonomy: str | None = typer.Option(None, help="taxonomy to start from"),
    min_count: int = typer.Option(20, help="labeled boxes a class needs before its prior moves"),
) -> None:
    """Fit the size priors to the fleet in your labels; use the result with --taxonomy."""
    from trafiq.taxonomy import calibrate_size_priors

    tax = load_taxonomy(taxonomy)
    tables = []
    for p in labels:
        if Path(p).is_dir():
            ds = _open_dataset(p)
            if ds.ground_truth is None:
                raise typer.BadParameter(f"{p} has no ground_truth.npz")
            tables.append(ds.ground_truth)
        else:
            tables.append(_load_labels(Path(p)))
    new, report = calibrate_size_priors(tax, tables, min_count=min_count)
    new.to_yaml(out)
    tbl = Table(title=f"size priors from {sum(len(t) for t in tables)} labeled boxes")
    for col in ("class", "boxes", "before (l w h)", "after (l w h)"):
        tbl.add_column(col)
    for name, n, old, newp in report:
        tbl.add_row(name, str(n), str(old), str(newp))
    console.print(tbl)
    console.print(f"written {out}  ->  trafiq label ... --taxonomy {out}")


@app.command("train-objectness")
def train_objectness(
    datasets: list[Path] = typer.Argument(..., help="labeled datasets (with ground_truth.npz)"),
    out: Path = typer.Option(Path("objectness.json"), help="model file to write"),
    config: Path | None = typer.Option(None, help="pipeline YAML whose cluster block to use"),
    validate: list[Path] = typer.Option([], help="held-out dataset(s) to report AUROC on"),
    all_around: bool = typer.Option(False, help="ground truth covers 360 degrees (e.g. nuScenes)"),
    hidden: int = typer.Option(32),
    epochs: int = typer.Option(300),
) -> None:
    """Learn which LiDAR clusters are road users and which are background."""
    from trafiq.labeling.pointcloud import FEATURE_NAMES
    from trafiq.labeling.stages import PipelineSpec
    from trafiq.models.objectness import auroc, collect, train

    cfg = PipelineSpec.from_yaml(config).cluster if config else None
    xs, ys = [], []
    for d in datasets:
        with console.status(f"collecting clusters from {d}..."):
            x, y = collect(_open_dataset(d), cfg, all_around=all_around)
        console.print(f"{d}: {len(y)} clusters, {int(y.sum())} objects")
        xs.append(x)
        ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    with console.status(f"training on {len(y)} clusters..."):
        model = train(x, y, FEATURE_NAMES, hidden=hidden, epochs=epochs,
                      meta={"trained_on": [str(d) for d in datasets], "n": int(len(y)),
                            "positives": int(y.sum())})
    report = {"train AUROC": f"{auroc(model.predict(x), y):.3f}"}
    for d in validate:
        xv, yv = collect(_open_dataset(d), cfg, all_around=all_around)
        report[f"held-out AUROC ({Path(d).name})"] = f"{auroc(model.predict(xv), yv):.3f}"
    model.meta.update(report)
    model.save(out)
    _print_kv("objectness model", {**report, "written": out})


@app.command("cvat-push")
def cvat_push(
    dataset: Path = typer.Argument(..., help="dataset directory"),
    labels: Path | None = typer.Option(None, help="labels .npz (default: <dataset>/labels.npz)"),
    kind: str = typer.Option("2d", help="2d | 3d | both"),
    name: str | None = typer.Option(None, help="task name (default: dataset folder name)"),
    review_fraction: float = typer.Option(0.2, help="share of labels flagged needs_review"),
    tracks: bool = typer.Option(True, "--tracks/--no-tracks", help="push 2D boxes as tracks"),
    project_id: int | None = typer.Option(None, help="add to an existing CVAT project"),
    task_id: int | None = typer.Option(None, help="replace the labels of this existing task instead"),
    camera: str | None = typer.Option(None, help="camera for the 2D task, e.g. CAM_BACK, "
                                      "or 'all' for every camera in one task (default: primary)"),
    scene: str | None = typer.Option(None, help="only frames of this scene id (e.g. scene-0916)"),
    limit: int | None = typer.Option(None, help="only the first N frames (of the scene, when given)"),
    shape: str = typer.Option("box", help="2D objects as box | mask | polygon | auto "
                              "(auto: mask where one exists, box otherwise)"),
    classes: str | None = typer.Option(None, help="only these classes, e.g. 'car,motorbike,pedestrian'; "
                                       "'src=dst' renames or merges, '@stuff' adds a group"),
    stuff: Path | None = typer.Option(None, help="panoptic stuff regions .npz "
                                      "(default: <labels>_stuff.npz when it exists)"),
    min_score: float = typer.Option(0.3, help="leave out labels scored below this; LiDAR "
                                    "clusters no camera confirmed sit under 0.3"),
    camera_min_score: float = typer.Option(0.1, help="lower floor for labels a camera detection "
                                           "backs (lifted from 2D, or a track's filled frame)"),
    taxonomy: str | None = typer.Option(None),
    url: str = _CVAT_URL,
    token: str | None = _CVAT_TOKEN,
    user: str | None = _CVAT_USER,
    password: str | None = _CVAT_PASSWORD,
) -> None:
    """Create CVAT task(s) with the auto-labels loaded as pre-annotations."""
    from trafiq.export.cvat_api import push, write_labels

    ds = _open_dataset(dataset)
    labels_path = labels or Path(dataset) / "labels.npz"
    table = _load_labels(labels_path)
    stuff_path = stuff or labels_path.with_name(labels_path.stem + "_stuff.npz")
    stuff_table = InstanceTable.from_npz(stuff_path) if stuff_path.exists() else None
    if scene or limit:
        keep = [i for i, f in enumerate(ds.frames) if not scene or f.scene_id == scene]
        if not keep:
            raise typer.BadParameter(f"no frames with scene id {scene!r}")
        ds = ds.subset(keep[:limit] if limit else keep, name=scene or ds.name)
        table = table.where(np.isin(table.frame_idx, [f.index for f in ds.frames]))
        if stuff_table is not None:
            stuff_table = stuff_table.where(np.isin(stuff_table.frame_idx,
                                                    [f.index for f in ds.frames]))
    if min_score > 0 and len(table):
        # a box a camera vouches for is worth a reviewer's glance at a lower
        # score: deleting a wrong cuboid is a click, drawing a missed one is not
        from trafiq.core.types import FLAG_CAMERA

        seen = (table.flags & FLAG_CAMERA) != 0
        low = (table.score < min_score) & ~(seen & (table.score >= camera_min_score))
        if low.any():
            console.print(f"[dim]{int(low.sum())} labels below --min-score {min_score} "
                          f"(--camera-min-score {camera_min_score} for camera-backed) left out[/dim]")
            table = table.where(~low)
    tax = load_taxonomy(taxonomy)
    from trafiq.export.cvat_api import SHAPES, parse_class_map

    if shape not in SHAPES:
        raise typer.BadParameter(f"--shape must be one of {', '.join(SHAPES)}")
    try:
        class_map = parse_class_map(classes, tax)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from None
    client = _cvat_client(url, token, user, password)
    cam_idx = 0
    if camera == "all":
        cam_idx = -1
    elif camera:
        names = [v.name for v in ds[0].views()] if len(ds) else []
        if camera not in names:
            raise typer.BadParameter(f"camera {camera!r} not in {names}")
        cam_idx = names.index(camera)
    if task_id is not None:
        res = write_labels(client, task_id, table, taxonomy=tax, use_tracks=tracks,
                           review_fraction=review_fraction, camera=cam_idx, shape=shape,
                           stuff=stuff_table, class_map=class_map)
        _print_kv(f"CVAT task {task_id} relabeled", {
            "shapes": res.n_shapes, "tracks": res.n_tracks,
            "needs_review": res.n_flagged, "open": res.url,
        })
        return
    kinds = ["2d", "3d"] if kind == "both" else [kind]
    base = name or (f"{Path(dataset).resolve().name} {scene}" if scene else Path(dataset).resolve().name)
    for k in kinds:
        with console.status(f"creating {k} task in {url}..."):
            suffix = f" {camera}" if (camera and k == "2d") else ""
            res = push(client, ds, table, name=f"{base} [trafiq {k}{suffix}]", kind=k,
                       taxonomy=tax, use_tracks=tracks, review_fraction=review_fraction,
                       project_id=project_id, camera=cam_idx, shape=shape, stuff=stuff_table,
                       class_map=class_map)
        info = {"task": res.task_id, "frames": res.n_frames, "shapes": res.n_shapes,
                "tracks": res.n_tracks, "needs_review": res.n_flagged,
                "labels": ", ".join(res.labels or []), "open": res.url}
        if res.n_skipped:
            info["left out"] = f"{res.n_skipped} detections without a mask (use --shape auto to keep them as boxes)"
        _print_kv(f"CVAT {k} task", info)


@app.command("cvat-pull")
def cvat_pull(
    task_id: int = typer.Argument(..., help="CVAT task id"),
    out: Path = typer.Option(Path("reviewed.npz"), help="where to write the reviewed labels"),
    against: Path | None = typer.Option(None, help="auto-labels .npz to measure the edits against"),
    taxonomy: str | None = typer.Option(None),
    url: str = _CVAT_URL,
    token: str | None = _CVAT_TOKEN,
    user: str | None = _CVAT_USER,
    password: str | None = _CVAT_PASSWORD,
) -> None:
    """Read a reviewed CVAT task back, optionally scoring how much review changed."""
    from trafiq.export.cvat_api import pull

    tax = load_taxonomy(taxonomy)
    client = _cvat_client(url, token, user, password)
    with console.status(f"reading task {task_id}..."):
        table = pull(client, task_id, tax)
    table.to_npz(out)
    console.print(f"{len(table)} reviewed instances -> {out}")
    if against:
        from trafiq.evaluate import evaluate as run_eval

        auto = _load_labels(against)
        # a 3D task comes back with cuboids only, a 2D task with boxes only
        kind = "bev" if len(table) and not np.isnan(table.box3d[:, 0]).any() else "box2d"
        res = run_eval(auto, table, tax, kind=kind)
        _print_kv(f"review effort ({kind}, IoU 0.5, class must match)", {
            "auto labels the reviewer kept": f"{res.micro_precision:.1%} of {res.n_pred}",
            "final labels that came from auto": f"{res.micro_recall:.1%} of {res.n_gt}",
        })


def main() -> None:
    app()


if __name__ == "__main__":
    main()
