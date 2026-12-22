"""Ultralytics YOLO layout: one .txt per image plus a data.yaml.

Detection lines:   `cls cx cy w h`            (normalized)
Segmentation lines: `cls x1 y1 x2 y2 ...`     (normalized polygon)

YOLO carries no attributes. That is not a limitation to work around - it is the
reason the Day-2 guideline asks for a CVAT export alongside it. `write_yolo`
therefore also drops a sidecar `attributes.json` so `visibility`, `boundary`,
`review_state` and track ids survive the trip, and `read_yolo` picks it back up
if it is there.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import yaml

from trafiq.core import rle
from trafiq.core.types import Frame, InstanceTable, flags_to_names, names_to_flags
from trafiq.taxonomy import Taxonomy, default_taxonomy


def write_yolo(
    out_dir: str | Path,
    table: InstanceTable,
    frames: Sequence[Frame],
    taxonomy: Taxonomy | None = None,
    *,
    segmentation: bool = False,
    split: str = "train",
    polygon_epsilon: float = 1.5,
    write_attributes: bool = True,
    class_subset: Sequence[str] | None = None,
) -> Path:
    """Write a YOLO dataset directory. Returns the root.

    `class_subset` renumbers the output to a smaller class list - pass
    `["car","truck","bus","van"]` to emit exactly the 4-class indexing the
    course guideline fixes.
    """
    tax = taxonomy or default_taxonomy()
    root = Path(out_dir)
    labels_dir = root / "labels" / split
    labels_dir.mkdir(parents=True, exist_ok=True)

    if class_subset is not None:
        names = list(class_subset)
        remap = {tax[n].id: i for i, n in enumerate(names) if n in tax}
    else:
        names = tax.names
        remap = {c.id: i for i, c in enumerate(tax)}

    groups = table.frame_slices()
    frame_by_index = {f.index: f for f in frames}
    attributes: dict[str, list[dict]] = {}
    n_written = 0

    for fi, rows in groups.items():
        f = frame_by_index.get(fi)
        if f is None:
            continue
        w = float(f.width or 0)
        h = float(f.height or 0)
        if w <= 0 or h <= 0:
            continue
        stem = Path(f.image_path or f"{fi:06d}.jpg").stem
        lines: list[str] = []
        attr_rows: list[dict] = []
        for r in rows:
            cls = remap.get(int(table.class_id[r]))
            if cls is None:
                continue
            box = table.box[r]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            m = table.masks[r]
            if segmentation and m is not None:
                polys = rle.to_polygons(m, epsilon=polygon_epsilon)
                if not polys:
                    continue
                pts = max(polys, key=len)
                coords = []
                for i in range(0, len(pts) - 1, 2):
                    coords.append(f"{_clip01(pts[i] / w):.6f}")
                    coords.append(f"{_clip01(pts[i + 1] / h):.6f}")
                lines.append(f"{cls} " + " ".join(coords))
            else:
                cx = (box[0] + box[2]) / 2 / w
                cy = (box[1] + box[3]) / 2 / h
                bw = (box[2] - box[0]) / w
                bh = (box[3] - box[1]) / h
                lines.append(
                    f"{cls} {_clip01(cx):.6f} {_clip01(cy):.6f} "
                    f"{_clip01(bw):.6f} {_clip01(bh):.6f}"
                )
            attr_rows.append(
                {
                    "attributes": flags_to_names(int(table.flags[r])),
                    "track_id": int(table.track_id[r]),
                    "score": round(float(table.score[r]), 4),
                    "uncertainty": round(float(table.uncertainty[r]), 4),
                }
            )
        (labels_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        if attr_rows:
            attributes[stem] = attr_rows
        n_written += len(lines)

    data = {
        "path": str(root.resolve()),
        "train": f"images/{split}",
        "val": f"images/{split}",
        "nc": len(names),
        "names": {i: n for i, n in enumerate(names)},
    }
    (root / "data.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    if write_attributes and attributes:
        (root / "attributes.json").write_text(
            json.dumps(attributes, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    return root


def _clip01(v: float) -> float:
    return float(min(max(v, 0.0), 1.0))


def read_yolo(
    root: str | Path,
    taxonomy: Taxonomy | None = None,
    *,
    split: str = "train",
    image_size: tuple[int, int] | None = None,
) -> tuple[InstanceTable, list[Frame], Taxonomy]:
    """Read a YOLO directory back into a table.

    Needs image sizes to undo the normalization: taken from the images on disk
    when they are there, otherwise from `image_size`.
    """
    from trafiq.io.readers import IMAGE_SUFFIXES, read_image_size

    base = Path(root)
    tax = taxonomy or default_taxonomy()
    data_yaml = base / "data.yaml"
    names: list[str] = []
    if data_yaml.exists():
        d = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        raw = d.get("names", {})
        names = [raw[k] for k in sorted(raw)] if isinstance(raw, dict) else list(raw)
    idx_to_class = {i: (tax[n].id if n in tax else -1) for i, n in enumerate(names)}

    labels_dir = base / "labels" / split
    images_dir = base / "images" / split
    label_files = sorted(labels_dir.glob("*.txt"))

    attributes: dict[str, list[dict]] = {}
    attr_path = base / "attributes.json"
    if attr_path.exists():
        attributes = json.loads(attr_path.read_text(encoding="utf-8"))

    frames: list[Frame] = []
    table = InstanceTable()
    for fi, lf in enumerate(label_files):
        stem = lf.stem
        img_path = None
        w = h = 0
        if images_dir.is_dir():
            for suf in IMAGE_SUFFIXES:
                cand = images_dir / f"{stem}{suf}"
                if cand.exists():
                    img_path = f"images/{split}/{cand.name}"
                    # a corrupt header should not abort the whole read; the
                    # caller's `image_size` fallback covers it
                    with contextlib.suppress(Exception):
                        w, h = read_image_size(cand)
                    break
        if (not w or not h) and image_size:
            w, h = image_size
        frames.append(Frame(index=fi, image_path=img_path or f"{stem}.jpg", width=w, height=h))
        if not w or not h:
            continue
        attrs = attributes.get(stem, [])
        for li, line in enumerate(lf.read_text(encoding="utf-8").splitlines()):
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = idx_to_class.get(int(parts[0]), -1)
            if cls < 0:
                continue
            vals = [float(v) for v in parts[1:]]
            mask = None
            if len(vals) == 4:
                cx, cy, bw, bh = vals
                box = [
                    (cx - bw / 2) * w, (cy - bh / 2) * h,
                    (cx + bw / 2) * w, (cy + bh / 2) * h,
                ]
            else:
                pts = np.array(vals, dtype=np.float64).reshape(-1, 2)
                pts[:, 0] *= w
                pts[:, 1] *= h
                box = [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]
                mask = rle.from_polygons([[float(v) for p in pts for v in p]], h, w)
            meta = attrs[li] if li < len(attrs) else {}
            table.append(
                frame_idx=fi,
                class_id=cls,
                box=box,
                score=float(meta.get("score", 1.0)),
                track_id=int(meta.get("track_id", -1)),
                flags=names_to_flags(meta.get("attributes", [])),
                mask=mask,
                uncertainty=float(meta.get("uncertainty", 0.0)),
            )
    table.meta["source"] = "yolo"
    return table, frames, tax
