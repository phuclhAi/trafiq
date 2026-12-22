"""COCO detection / instance-segmentation JSON, read and write.

COCO is the lingua franca for 2D training code, so this is the export that
feeds a detector. Masks are written as compressed RLE (the `counts` string
form) rather than polygons, because polygon simplification is lossy and the
whole point of keeping masks is that they are more precise than boxes.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from trafiq.core import rle
from trafiq.core.types import FLAG_CROWD, FLAG_OCCLUDED, Frame, InstanceTable
from trafiq.taxonomy import Taxonomy, default_taxonomy


def write_coco(
    path: str | Path,
    table: InstanceTable,
    frames: Sequence[Frame],
    taxonomy: Taxonomy | None = None,
    *,
    with_masks: bool = True,
    description: str = "trafiq auto-labels",
    min_area: float = 1.0,
) -> Path:
    tax = taxonomy or default_taxonomy()
    images = []
    for f in frames:
        images.append(
            {
                "id": int(f.index),
                "file_name": f.image_path or f"{f.index:06d}.jpg",
                "width": int(f.width),
                "height": int(f.height),
                "date_captured": "",
            }
        )
    categories = [
        {"id": int(c.id), "name": c.name, "supercategory": c.group, "name_vi": c.vi}
        for c in tax
    ]

    annotations = []
    ann_id = 1
    for r in range(len(table)):
        box = table.box[r]
        w = float(box[2] - box[0])
        h = float(box[3] - box[1])
        if w <= 0 or h <= 0 or w * h < min_area:
            continue
        flags = int(table.flags[r])
        ann = {
            "id": ann_id,
            "image_id": int(table.frame_idx[r]),
            "category_id": int(table.class_id[r]),
            "bbox": [float(box[0]), float(box[1]), w, h],
            "area": w * h,
            "iscrowd": 1 if flags & FLAG_CROWD else 0,
            "score": float(table.score[r]),
            "attributes": {
                "occluded": bool(flags & FLAG_OCCLUDED),
                "track_id": int(table.track_id[r]),
                "uncertainty": float(table.uncertainty[r]),
            },
        }
        m = table.masks[r]
        if with_masks and m is not None:
            coco_rle = rle.to_coco(m)
            ann["segmentation"] = {"size": coco_rle["size"], "counts": coco_rle["counts"]}
            ann["area"] = float(rle.area(m))
        b3 = table.box3d[r]
        if not np.isnan(b3[0]):
            ann["box3d"] = [float(v) for v in b3]
        annotations.append(ann)
        ann_id += 1

    doc = {
        "info": {
            "description": description,
            "version": "1.0",
            "date_created": datetime.now(timezone.utc).isoformat(),
            "taxonomy": tax.name,
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def read_coco(
    path: str | Path, taxonomy: Taxonomy | None = None
) -> tuple[InstanceTable, list[Frame], Taxonomy]:
    """Read COCO JSON. Categories are matched to the taxonomy by name.

    Category *ids* are deliberately not trusted: every public COCO variant
    numbers them differently, and a silent id mismatch turns every car into a
    traffic light with no error anywhere.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    tax = taxonomy or default_taxonomy()

    cat_to_class: dict[int, int] = {}
    unknown: list[str] = []
    for c in doc.get("categories", []):
        name = c.get("name", "")
        cdef = tax.get(name)
        if cdef is not None:
            cat_to_class[int(c["id"])] = cdef.id
        else:
            unknown.append(name)
    if unknown:
        mapping = tax.mapping_from("coco")
        for c in doc.get("categories", []):
            name = c.get("name", "")
            if int(c["id"]) not in cat_to_class and name in mapping:
                cat_to_class[int(c["id"])] = mapping[name]

    frames = [
        Frame(
            index=int(im["id"]),
            image_path=im.get("file_name"),
            width=int(im.get("width", 0)),
            height=int(im.get("height", 0)),
        )
        for im in doc.get("images", [])
    ]

    table = InstanceTable(capacity=len(doc.get("annotations", [])) + 8)
    for a in doc.get("annotations", []):
        cid = cat_to_class.get(int(a["category_id"]))
        if cid is None:
            continue
        x, y, w, h = a["bbox"]
        mask = None
        seg = a.get("segmentation")
        if isinstance(seg, dict) and "counts" in seg:
            mask = rle.from_coco(seg)
        elif isinstance(seg, list) and seg:
            img = next((f for f in frames if f.index == int(a["image_id"])), None)
            if img is not None and img.width and img.height:
                mask = rle.from_polygons([list(map(float, p)) for p in seg], img.height, img.width)
        attrs = a.get("attributes", {}) or {}
        flags = FLAG_OCCLUDED if attrs.get("occluded") else 0
        if a.get("iscrowd"):
            flags |= FLAG_CROWD
        table.append(
            frame_idx=int(a["image_id"]),
            class_id=cid,
            box=[x, y, x + w, y + h],
            score=float(a.get("score", 1.0)),
            track_id=int(attrs.get("track_id", -1)),
            flags=flags,
            mask=mask,
            box3d=a.get("box3d"),
        )
    table.meta["source"] = "coco"
    return table, frames, tax
