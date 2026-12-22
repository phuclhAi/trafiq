"""CVAT interop: read and write "CVAT for images 1.1" XML.

CVAT is where the human correction happens, so this is the format that matters
most. Both directions are supported deliberately:

* **Write** puts auto-labels in front of an annotator as a pre-annotated task,
  which is the whole point of auto-labeling.
* **Read** pulls human work back in, so corrections become ground truth, and so
  auto-labels can be *scored* against what an annotator actually drew.

The three attributes from the Day-2 labeling guideline - `visibility`,
`boundary`, `review_state` - round-trip through the flag bits on InstanceTable.
YOLO export drops them, which is exactly why the guideline asks for a second
export in this format.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from xml.dom import minidom

import numpy as np

from trafiq.core import rle
from trafiq.core.types import (
    FLAG_CLEAR,
    FLAG_CONFIDENT,
    FLAG_HUMAN,
    FLAG_INSIDE,
    FLAG_NEEDS_REVIEW,
    FLAG_OCCLUDED,
    FLAG_TRUNCATED,
    FLAG_UNCLEAR,
    Frame,
    InstanceTable,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy

# guideline attribute vocabulary <-> flag bits
_VISIBILITY = [("clear", FLAG_CLEAR), ("occluded", FLAG_OCCLUDED), ("unclear", FLAG_UNCLEAR)]
_BOUNDARY = [("inside", FLAG_INSIDE), ("truncated", FLAG_TRUNCATED)]
_REVIEW = [("confident", FLAG_CONFIDENT), ("needs_review", FLAG_NEEDS_REVIEW)]


def _attr_value(flags: int, table: list[tuple[str, int]], default: str) -> str:
    for name, bit in table:
        if flags & bit:
            return name
    return default


def _flags_from_attrs(attrs: dict[str, str]) -> int:
    out = 0
    for group in (_VISIBILITY, _BOUNDARY, _REVIEW):
        for name, bit in group:
            if attrs.get(_group_key(group)) == name:
                out |= bit
    return out


def _group_key(group: list[tuple[str, int]]) -> str:
    if group is _VISIBILITY:
        return "visibility"
    if group is _BOUNDARY:
        return "boundary"
    return "review_state"


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------


def write_cvat_xml(
    path: str | Path,
    table: InstanceTable,
    frames: Sequence[Frame],
    taxonomy: Taxonomy | None = None,
    *,
    task_name: str = "trafiq-autolabel",
    mode: str = "annotation",       # annotation | interpolation
    with_polygons: bool = False,
    polygon_epsilon: float = 1.5,
    source: str = "auto",
) -> Path:
    """Write annotations as CVAT for images 1.1.

    `mode="interpolation"` emits <track> elements instead of per-image shapes,
    which is what makes a sequence reviewable as tracks: the annotator fixes one
    object once and CVAT propagates it, instead of correcting the same vehicle
    on sixty frames.
    """
    tax = taxonomy or default_taxonomy()
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    _write_meta(root, frames, tax, task_name, mode)

    if mode == "interpolation":
        _write_tracks(root, table, frames, tax, with_polygons, polygon_epsilon, source)
    else:
        _write_images(root, table, frames, tax, with_polygons, polygon_epsilon, source)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pretty = minidom.parseString(ET.tostring(root, encoding="utf-8")).toprettyxml(indent="  ")
    out.write_text(pretty, encoding="utf-8")
    return out


def _write_meta(root, frames, tax: Taxonomy, task_name: str, mode: str) -> None:
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "1"
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(frames))
    ET.SubElement(task, "mode").text = mode
    ET.SubElement(task, "overlap").text = "0"
    labels = ET.SubElement(task, "labels")
    for c in tax:
        lab = ET.SubElement(labels, "label")
        ET.SubElement(lab, "name").text = c.name
        ET.SubElement(lab, "color").text = "#{:02x}{:02x}{:02x}".format(*c.color)
        attrs = ET.SubElement(lab, "attributes")
        _declare_attr(attrs, "visibility", ["clear", "occluded", "unclear"], "clear")
        _declare_attr(attrs, "boundary", ["inside", "truncated"], "inside")
        _declare_attr(attrs, "review_state", ["confident", "needs_review"], "needs_review")
        _declare_attr(attrs, "auto_score", None, "0.0")


def _declare_attr(parent, name: str, values: list[str] | None, default: str) -> None:
    a = ET.SubElement(parent, "attribute")
    ET.SubElement(a, "name").text = name
    ET.SubElement(a, "mutable").text = "True"
    ET.SubElement(a, "input_type").text = "select" if values else "text"
    ET.SubElement(a, "default_value").text = default
    ET.SubElement(a, "values").text = "\n".join(values) if values else ""


def _shape_attrs(el, flags: int, score: float) -> None:
    for key, group, default in (
        ("visibility", _VISIBILITY, "clear"),
        ("boundary", _BOUNDARY, "inside"),
        ("review_state", _REVIEW, "needs_review"),
    ):
        a = ET.SubElement(el, "attribute", {"name": key})
        a.text = _attr_value(flags, group, default)
    a = ET.SubElement(el, "attribute", {"name": "auto_score"})
    a.text = f"{score:.4f}"


def _write_images(root, table, frames, tax, with_polygons, eps, source) -> None:
    groups = table.frame_slices()
    for f in frames:
        img = ET.SubElement(
            root,
            "image",
            {
                "id": str(f.index),
                "name": Path(f.image_path or f"{f.index:06d}.jpg").name,
                "width": str(f.width),
                "height": str(f.height),
            },
        )
        for r in groups.get(f.index, []):
            _emit_shape(img, table, int(r), tax, with_polygons, eps, source)


def _emit_shape(parent, table, r: int, tax, with_polygons, eps, source, extra: dict | None = None):
    cdef = tax.get(int(table.class_id[r]))
    label = cdef.name if cdef else str(int(table.class_id[r]))
    flags = int(table.flags[r])
    occluded = "1" if flags & FLAG_OCCLUDED else "0"
    box = table.box[r]
    common = {"label": label, "occluded": occluded, "source": source, "z_order": "0"}
    if extra:
        common.update(extra)

    mask = table.masks[r]
    if with_polygons and mask is not None:
        polys = rle.to_polygons(mask, epsilon=eps)
        if polys:
            biggest = max(polys, key=len)
            pts = ";".join(
                f"{biggest[i]:.2f},{biggest[i + 1]:.2f}" for i in range(0, len(biggest) - 1, 2)
            )
            el = ET.SubElement(parent, "polygon", {**common, "points": pts})
            _shape_attrs(el, flags, float(table.score[r]))
            return el

    el = ET.SubElement(
        parent,
        "box",
        {
            **common,
            "xtl": f"{box[0]:.2f}",
            "ytl": f"{box[1]:.2f}",
            "xbr": f"{box[2]:.2f}",
            "ybr": f"{box[3]:.2f}",
        },
    )
    _shape_attrs(el, flags, float(table.score[r]))
    return el


def _write_tracks(root, table, frames, tax, with_polygons, eps, source) -> None:
    tids = table.track_id
    known = np.unique(tids[tids >= 0])
    frame_of = {f.index: f for f in frames}
    for tid in known:
        rows = np.flatnonzero(tids == tid)
        rows = rows[np.argsort(table.frame_idx[rows])]
        cdef = tax.get(int(table.class_id[rows[0]]))
        trk = ET.SubElement(
            root,
            "track",
            {"id": str(int(tid)), "label": cdef.name if cdef else "object", "source": source},
        )
        last_frame = -1
        for r in rows:
            fi = int(table.frame_idx[r])
            if fi not in frame_of:
                continue
            _emit_shape(
                trk, table, int(r), tax, with_polygons, eps, source,
                extra={"frame": str(fi), "outside": "0", "keyframe": "1"},
            )
            last_frame = fi
        # CVAT needs an explicit `outside` shape to terminate a track, otherwise
        # the object is interpolated to the end of the sequence
        if last_frame >= 0:
            el = _emit_shape(
                trk, table, int(rows[-1]), tax, False, eps, source,
                extra={"frame": str(last_frame + 1), "outside": "1", "keyframe": "1"},
            )
            _ = el

    untracked = np.flatnonzero(tids < 0)
    if len(untracked):
        # Objects seen in a single frame still need somewhere to live.
        for r in untracked:
            fi = int(table.frame_idx[r])
            cdef = tax.get(int(table.class_id[r]))
            trk = ET.SubElement(
                root,
                "track",
                {"id": str(10_000_000 + int(r)),
                 "label": cdef.name if cdef else "object", "source": source},
            )
            _emit_shape(trk, table, int(r), tax, with_polygons, eps, source,
                        extra={"frame": str(fi), "outside": "0", "keyframe": "1"})
            _emit_shape(trk, table, int(r), tax, False, eps, source,
                        extra={"frame": str(fi + 1), "outside": "1", "keyframe": "1"})


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------


def read_cvat_xml(
    path: str | Path,
    taxonomy: Taxonomy | None = None,
    *,
    rasterize_polygons: bool = True,
    strict_labels: bool = False,
) -> tuple[InstanceTable, list[Frame], Taxonomy]:
    """Parse CVAT XML into a table + frames.

    Labels not present in `taxonomy` are appended to a copy of it rather than
    dropped, because a human annotator inventing a class that the ontology is
    missing is a signal worth keeping, not an error to swallow.
    """
    tree = ET.parse(Path(path))
    root = tree.getroot()
    tax = taxonomy or default_taxonomy()

    # CVAT writes <meta><task> for a task export and <meta><job> for a job
    # export; the label block is identical inside either, so match on depth
    # rather than on the wrapper element.
    declared = [
        lab.findtext("name", default="").strip()
        for lab in root.findall("./meta//labels/label")
    ]
    unknown = [n for n in declared if n and n not in tax]
    if unknown:
        if strict_labels:
            raise KeyError(f"CVAT labels not in taxonomy {tax.name!r}: {unknown}")
        tax = _extend_taxonomy(tax, unknown)

    frames: list[Frame] = []
    table = InstanceTable()
    name_to_index: dict[str, int] = {}

    for img in root.findall("image"):
        idx = int(img.get("id", len(frames)))
        name = img.get("name", f"{idx:06d}.jpg")
        w, h = int(img.get("width", 0)), int(img.get("height", 0))
        frames.append(Frame(index=idx, image_path=name, width=w, height=h))
        name_to_index[name] = idx
        for shape in list(img):
            _read_shape(shape, table, idx, w, h, tax, rasterize_polygons, track_id=-1)

    # interpolation-mode files carry <track> instead of per-image shapes
    sizes: dict[int, tuple[int, int]] = {f.index: (f.width, f.height) for f in frames}
    for trk in root.findall("track"):
        tid = int(trk.get("id", -1))
        for shape in list(trk):
            if shape.get("outside") == "1":
                continue
            fi = int(shape.get("frame", 0))
            w, h = sizes.get(fi, (0, 0))
            if fi not in sizes:
                frames.append(Frame(index=fi, image_path=f"{fi:06d}.jpg"))
                sizes[fi] = (0, 0)
            _read_shape(shape, table, fi, w, h, tax, rasterize_polygons, track_id=tid)

    frames.sort(key=lambda f: f.index)
    table.meta["source"] = "cvat"
    table.meta["taxonomy"] = tax.name
    return table, frames, tax


def _read_shape(shape, table, frame_idx, w, h, tax, rasterize, track_id) -> None:
    kind = shape.tag
    label = shape.get("label", "")
    cdef = tax.get(label)
    if cdef is None:
        return
    attrs = {a.get("name", ""): (a.text or "").strip() for a in shape.findall("attribute")}
    flags = _flags_from_attrs(attrs) | FLAG_HUMAN
    if shape.get("occluded") == "1":
        flags |= FLAG_OCCLUDED
    try:
        score = float(attrs.get("auto_score", "1.0"))
    except ValueError:
        score = 1.0

    mask = None
    if kind == "box":
        box = np.array(
            [float(shape.get("xtl", 0)), float(shape.get("ytl", 0)),
             float(shape.get("xbr", 0)), float(shape.get("ybr", 0))],
            dtype=np.float32,
        )
    elif kind in ("polygon", "polyline"):
        pts = _parse_points(shape.get("points", ""))
        if len(pts) < 3:
            return
        box = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()],
                       dtype=np.float32)
        if rasterize and w and h:
            mask = rle.from_polygons([[float(v) for p in pts for v in p]], h, w)
    elif kind == "points":
        pts = _parse_points(shape.get("points", ""))
        if len(pts) == 0:
            return
        box = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max() + 1,
                        pts[:, 1].max() + 1], dtype=np.float32)
    else:
        return

    table.append(
        frame_idx=frame_idx,
        class_id=cdef.id,
        box=box,
        score=score,
        track_id=track_id,
        flags=flags,
        mask=mask,
    )


def _parse_points(s: str) -> np.ndarray:
    if not s:
        return np.zeros((0, 2))
    pairs = [p for p in s.replace(" ", ";").split(";") if p]
    out = []
    for p in pairs:
        if "," not in p:
            continue
        x, y = p.split(",")[:2]
        out.append((float(x), float(y)))
    return np.array(out, dtype=np.float64) if out else np.zeros((0, 2))


def _extend_taxonomy(tax: Taxonomy, names: list[str]) -> Taxonomy:
    from trafiq.taxonomy import ClassDef

    next_id = max((c.id for c in tax), default=-1) + 1
    extra = []
    for i, n in enumerate(names):
        extra.append(ClassDef(id=next_id + i, name=n, vi=n, group="other",
                              color=(180, 180, 180), maps={"cvat": n}))
    return Taxonomy(list(tax.classes) + extra, name=f"{tax.name}+cvat")
