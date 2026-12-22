"""Push auto-labels into a running CVAT server, and pull reviewed labels back.

`write_cvat_xml` produces a file a person uploads by hand. This module does
the whole round trip over CVAT's REST API instead: create a task, upload the
frames, write the pre-labels, and later read the reviewed result, so the edits
a reviewer made can be measured against what the labeler proposed.

Two task kinds are supported, matching what trafiq produces:

* **2D** - an image task. Boxes are pushed as CVAT tracks when they carry a
  track id, so a reviewer fixes a vehicle once rather than frame by frame.
* **3D** - a point-cloud task in the KITTI-raw layout CVAT accepts
  (``velodyne_points/data/*.bin`` with ``IMAGE_00/data/*`` as the related
  camera view), with one cuboid per instance.

Every label carries two mutable attributes: ``review_score`` (uncertainty as
0-100) and ``needs_review`` (set on the highest-uncertainty fraction), so the
reviewer can filter to the instances most likely to be wrong.

Only ``requests`` is needed (``pip install trafiq[cvat]``); it is imported
lazily so the rest of trafiq keeps its numpy+pillow footprint.
"""

from __future__ import annotations

import io
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from trafiq.core import rle
from trafiq.core.types import FLAG_HEADING_UNSURE, FLAG_OCCLUDED, InstanceTable
from trafiq.taxonomy import Taxonomy, default_taxonomy

REVIEW_ATTRS = ("review_score", "needs_review")


class CvatError(RuntimeError):
    """A CVAT request failed; the message carries the server's response body."""


@dataclass
class CvatClient:
    """Minimal REST client. Authenticates with an access token or a password.

    Access tokens (CVAT > Profile > Access tokens) are preferred: they can be
    scoped and revoked without touching the account password.
    """

    url: str
    token: str | None = None
    username: str | None = None
    password: str | None = None
    timeout: float = 120.0

    def __post_init__(self) -> None:
        try:
            import requests
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("talking to CVAT needs requests: pip install 'trafiq[cvat]'") from e
        self.url = self.url.rstrip("/")
        self._s = requests.Session()
        self._s.headers["Accept"] = "application/vnd.cvat+json"
        if self.token:
            self._s.headers["Authorization"] = f"Bearer {self.token}"
        elif self.username and self.password is not None:
            self._s.auth = (self.username, self.password)
        else:
            raise ValueError("CVAT needs an access token or a username and password")

    def request(self, method: str, path: str, **kw: Any):
        kw.setdefault("timeout", self.timeout)
        r = self._s.request(method, f"{self.url}/api/{path.lstrip('/')}", **kw)
        if r.status_code >= 400:
            raise CvatError(f"{method} /api/{path} -> {r.status_code}: {r.text[:800]}")
        return r

    def about(self) -> dict:
        return self.request("GET", "server/about").json()

    def wait(self, rq_id: str, *, poll: float = 1.0, timeout: float = 900.0) -> dict:
        """Block until a background request finishes; raise if it failed."""
        deadline = time.monotonic() + timeout
        while True:
            info = self.request("GET", f"requests/{rq_id}").json()
            status = info.get("status")
            if status == "finished":
                return info
            if status == "failed":
                raise CvatError(f"request {rq_id} failed: {info.get('message')}")
            if time.monotonic() > deadline:
                raise CvatError(f"request {rq_id} still {status} after {timeout:.0f}s")
            time.sleep(poll)

    def create_task(self, name: str, labels: list[dict], project_id: int | None = None) -> int:
        spec: dict[str, Any] = {"name": name}
        if project_id is not None:
            spec["project_id"] = project_id
        else:
            spec["labels"] = labels
        return int(self.request("POST", "tasks", json=spec).json()["id"])

    def upload_archive(self, task_id: int, archive: bytes, filename: str = "data.zip") -> None:
        files = {"client_files[0]": (filename, archive, "application/zip")}
        form = {"image_quality": "95", "sorting_method": "natural"}
        rq = self.request("POST", f"tasks/{task_id}/data", files=files, data=form).json()
        if "rq_id" in rq:
            self.wait(rq["rq_id"])

    def frame_names(self, task_id: int) -> list[str]:
        meta = self.request("GET", f"tasks/{task_id}/data/meta").json()
        return [f["name"] for f in meta["frames"]]

    def labels(self, task_id: int) -> list[dict]:
        out, page = [], 1
        while True:
            r = self.request("GET", "labels", params={"task_id": task_id, "page": page,
                                                     "page_size": 100}).json()
            out.extend(r["results"])
            if not r.get("next"):
                return out
            page += 1

    def put_annotations(self, task_id: int, payload: dict) -> dict:
        return self.request("PUT", f"tasks/{task_id}/annotations", json=payload).json()

    def get_annotations(self, task_id: int) -> dict:
        return self.request("GET", f"tasks/{task_id}/annotations").json()

    def export_annotations(self, task_id: int, fmt: str = "CVAT for images 1.1") -> bytes:
        rq = self.request("POST", f"tasks/{task_id}/dataset/export",
                          params={"format": fmt, "save_images": False}).json()
        info = self.wait(rq["rq_id"])
        return self.request("GET", info["result_url"].split("/api/", 1)[1]).content


# ---------------------------------------------------------------------------
# Payload construction (pure functions, testable without a server)
# ---------------------------------------------------------------------------


SHAPES = ("box", "mask", "polygon", "auto")
# the CVAT label type that gives an annotator the matching drawing tool
_LABEL_TYPE = {"box": "rectangle", "mask": "mask", "polygon": "polygon", "auto": "any"}


def parse_class_map(spec: str | None, tax: Taxonomy) -> dict[int, str] | None:
    """`car,motorbike=xe_may,taxi=car,@stuff` -> {trafiq class id: CVAT label name}.

    A plain name keeps the class under its own name, `src=dst` renames it (two
    sources with one destination merge into one CVAT label), and `@group`
    pulls in a whole taxonomy group (vehicle, vru, static, stuff, other).
    None means every class under its own name.
    """
    if not spec:
        return None
    out: dict[int, str] = {}
    for entry in (e.strip() for e in spec.split(",")):
        if not entry:
            continue
        if entry.startswith("@"):
            members = [c for c in tax if c.group == entry[1:]]
            if not members:
                groups = sorted({c.group for c in tax})
                raise ValueError(f"unknown class group {entry!r}; groups: {groups}")
            for c in members:
                out.setdefault(c.id, c.name)
            continue
        src, _, dst = entry.partition("=")
        src, dst = src.strip(), dst.strip() or src.strip()
        if src not in tax:
            raise ValueError(f"unknown class {src!r}; known: {tax.names}")
        out[tax[src].id] = dst
    return out


def label_specs(tax: Taxonomy, class_map: dict[int, str] | None = None, shape: str = "auto",
                kind: str = "2d") -> list[dict]:
    """CVAT label definitions with the two review attributes.

    One label per destination name of `class_map` (every class when None),
    coloured after its first source class. The label type follows `shape`, so
    a box task offers the rectangle tool and a segmentation task the brush or
    polygon tool. Panoptic stuff has no boxes, so a box task without an
    explicit class list leaves the stuff labels out.
    """
    targets: dict[str, object] = {}
    for c in tax:
        if class_map is None:
            if shape == "box" and kind == "2d" and c.group == "stuff":
                continue
            name = c.name
        elif c.id in class_map:
            name = class_map[c.id]
        else:
            continue
        targets.setdefault(name, c)
    label_type = "any" if kind == "3d" else _LABEL_TYPE[shape]
    specs = []
    for name, c in targets.items():
        r, g, b = (int(v) for v in c.color)
        attributes = [
            {"name": "review_score", "mutable": True, "input_type": "number",
             "default_value": "0", "values": ["0", "100", "1"]},
            {"name": "needs_review", "mutable": True, "input_type": "checkbox",
             "default_value": "false", "values": ["false"]},
        ]
        if kind == "3d":
            # the box axis is measured; whether its red arrow points at the
            # front is only known for objects that moved
            attributes.append({"name": "heading_unsure", "mutable": True, "input_type": "checkbox",
                               "default_value": "false", "values": ["false"]})
        specs.append({
            "name": name,
            "color": f"#{r:02x}{g:02x}{b:02x}",
            "type": label_type,
            "attributes": attributes,
        })
    return specs


def review_marks(uncertainty: np.ndarray, fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """(review_score 0-100, needs_review) per row; the top `fraction` is flagged."""
    u = np.nan_to_num(np.asarray(uncertainty, dtype=np.float64), nan=1.0)
    score = np.clip(np.rint(u * 100.0), 0, 100).astype(int)
    flag = np.zeros(len(u), dtype=bool)
    k = int(np.ceil(fraction * len(u)))
    if k > 0:
        flag[np.argsort(-u, kind="stable")[:k]] = True
    return score, flag


def cuboid_points(box3d: np.ndarray) -> list[float]:
    """trafiq (x, y, z_bottom, dx, dy, dz, yaw) -> CVAT's 16-value cuboid.

    CVAT stores the cuboid centre, an XYZ rotation and the size, padded with
    seven zeros; trafiq stores the bottom face height, so z moves up by dz/2.
    """
    x, y, z, dx, dy, dz, yaw = (float(v) for v in box3d)
    return [x, y, z + dz / 2.0, 0.0, 0.0, yaw, dx, dy, dz] + [0.0] * 7


def cvat_mask_points(mask: dict) -> list[float] | None:
    """trafiq RLE (column-major, whole image) -> CVAT mask points.

    CVAT stores a mask as run lengths over its tight bounding box, read
    row-major and starting with a run of zeros, followed by the box as
    [left, top, right, bottom] (inclusive).
    """
    from trafiq.core import rle

    m = rle.decode(mask)
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return None
    left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    flat = m[top:bottom + 1, left:right + 1].reshape(-1).astype(np.uint8)
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    runs = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    if flat[0]:
        runs = [0] + runs
    return [float(v) for v in runs] + [float(left), float(top), float(right), float(bottom)]


def build_payload(
    table: InstanceTable,
    frame_of_row: np.ndarray,
    label_ids: dict[int, int],
    attr_ids: dict[int, dict[str, int]],
    n_frames: int,
    *,
    kind: str = "2d",
    use_tracks: bool = True,
    review_fraction: float = 0.2,
    camera: int = 0,
    shape: str = "box",
    stuff: InstanceTable | None = None,
    stuff_frames: np.ndarray | None = None,
) -> dict:
    """CVAT annotation JSON for `table`.

    `shape` picks how 2D objects are drawn: "box" rectangles (as tracks when
    rows carry track ids), "mask" brush masks or "polygon" outlines - both one
    object per instance, rows without a mask left out - or "auto", a mask
    where the row has one and a box where it does not. `stuff` (with its rows'
    CVAT frames in `stuff_frames`) adds panoptic regions in the segmentation
    modes: one region per class per image, beneath the instances.

    `frame_of_row` gives each row's CVAT frame number (-1 to skip the row),
    `label_ids` maps trafiq class ids to CVAT label ids, `attr_ids` maps a
    CVAT label id to its attribute spec ids by name.
    """
    score, flag = review_marks(table.uncertainty, review_fraction)
    shapes: list[dict] = []
    tracks: list[dict] = []

    def attrs(r: int, lid: int) -> list[dict]:
        ids = attr_ids.get(lid, {})
        out = []
        if "review_score" in ids:
            out.append({"spec_id": ids["review_score"], "value": str(int(score[r]))})
        if "needs_review" in ids:
            out.append({"spec_id": ids["needs_review"], "value": "true" if flag[r] else "false"})
        if "heading_unsure" in ids:
            unsure = bool(table.flags[r] & FLAG_HEADING_UNSURE)
            out.append({"spec_id": ids["heading_unsure"], "value": "true" if unsure else "false"})
        return out

    def geometry(r: int) -> tuple[str, list[float]] | None:
        if kind == "3d":
            b = table.box3d[r]
            return None if np.isnan(b[0]) else ("cuboid", cuboid_points(b))
        b = table.box[r].astype(float)
        if b[2] <= b[0] or b[3] <= b[1]:
            return None
        return "rectangle", [float(v) for v in b]

    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}, got {shape!r}")
    segment = kind == "2d" and shape != "box"
    rows = np.flatnonzero((frame_of_row >= 0) & np.isin(table.class_id, list(label_ids)))
    if kind == "2d" and camera >= 0:
        # a 2D box belongs to one camera's image; this task shows `camera`
        rows = rows[table.camera_id[rows] == camera]
    has_mask = np.array([table.masks[r] is not None for r in rows], dtype=bool)
    if segment and shape in ("mask", "polygon"):
        # a segmentation task has no use for a box it cannot outline
        rows, has_mask = rows[has_mask], has_mask[has_mask]
    as_box = ~has_mask if segment else np.ones(len(rows), dtype=bool)
    tids = table.track_id[rows]
    # consecutive frames of an all-camera task are different cameras, so a
    # track would jump between images: shapes only there; masks never track
    can_track = use_tracks and kind == "2d" and camera >= 0
    tracked = rows[(tids >= 0) & as_box] if can_track else rows[:0]
    single = np.setdiff1d(rows, tracked)
    group = [0]

    def region(mask: dict) -> list[tuple[str, list[float], int]]:
        """(type, points, group) for one mask in the current shape mode."""
        if shape == "polygon":
            polys = [p for p in rle.to_polygons(mask) if len(p) >= 6]
            if len(polys) > 1:
                # several outlines of one object stay one object in CVAT
                group[0] += 1
                return [("polygon", p, group[0]) for p in polys]
            return [("polygon", p, 0) for p in polys]
        pts = cvat_mask_points(mask)
        return [] if pts is None else [("mask", pts, 0)]

    for r in single:
        lid = label_ids[int(table.class_id[r])]
        if segment and table.masks[r] is not None:
            parts = region(table.masks[r])
        else:
            g = geometry(int(r))
            parts = [] if g is None else [(g[0], g[1], 0)]
        for typ, pts, grp in parts:
            shapes.append({
                "type": typ, "frame": int(frame_of_row[r]), "label_id": lid, "points": pts,
                "occluded": bool(table.flags[r] & FLAG_OCCLUDED), "z_order": 1, "rotation": 0.0,
                "source": "auto", "group": grp, "attributes": attrs(int(r), lid),
            })

    if stuff is not None and segment and stuff_frames is not None:
        for r in range(len(stuff)):
            cid = int(stuff.class_id[r])
            if stuff_frames[r] < 0 or (camera >= 0 and int(stuff.camera_id[r]) != camera) \
                    or cid not in label_ids or stuff.masks[r] is None:
                continue
            lid = label_ids[cid]
            ids = attr_ids.get(lid, {})
            attributes = [{"spec_id": ids["needs_review"], "value": "false"}] if "needs_review" in ids else []
            for typ, pts, grp in region(stuff.masks[r]):
                shapes.append({
                    "type": typ, "frame": int(stuff_frames[r]), "label_id": lid, "points": pts,
                    "occluded": False, "z_order": 0, "rotation": 0.0, "source": "auto",
                    "group": grp, "attributes": attributes,
                })

    for tid in np.unique(table.track_id[tracked]):
        rr = tracked[table.track_id[tracked] == tid]
        rr = rr[np.argsort(frame_of_row[rr], kind="stable")]
        # one vehicle, one label: the track's majority class after voting
        cls = np.bincount(table.class_id[rr].astype(np.int64) - table.class_id[rr].min())
        cid = int(table.class_id[rr].min() + np.argmax(cls))
        lid = label_ids[cid]
        tshapes, last = [], -1
        for r in rr:
            f = int(frame_of_row[r])
            g = geometry(int(r))
            if g is None or f == last:
                continue
            if tshapes and f > last + 1:
                # a gap in the track: CVAT would interpolate boxes the labeler
                # never produced, so hide the object until it comes back
                tshapes.append(dict(tshapes[-1], frame=last + 1, outside=True))
            tshapes.append({
                "type": g[0], "frame": f, "points": g[1], "outside": False,
                "occluded": bool(table.flags[r] & FLAG_OCCLUDED), "keyframe": True,
                "z_order": 0, "rotation": 0.0, "attributes": attrs(int(r), lid),
            })
            last = f
        if not tshapes:
            continue
        if last + 1 < n_frames:
            # without a closing outside keyframe CVAT extends the last box to
            # the end of the task
            end = dict(tshapes[-1], frame=last + 1, outside=True)
            tshapes.append(end)
        tracks.append({"frame": tshapes[0]["frame"], "label_id": lid, "group": 0,
                       "source": "auto", "shapes": tshapes, "attributes": []})

    return {"version": 0, "tags": [], "shapes": shapes, "tracks": tracks}


# ---------------------------------------------------------------------------
# Data packaging
# ---------------------------------------------------------------------------


def build_archive(dataset, kind: str, camera: int = 0) -> tuple[bytes, dict[str, int]]:
    """Zip the dataset for upload. Returns (archive, {file stem -> trafiq frame index}).

    2D: the images of one camera (`camera` indexes Frame.views(), 0 = primary).
    3D: the point cloud plus *every* camera of the frame as a related image,
    so a reviewer of a surround rig sees all around the vehicle. One camera
    uses the KITTI-raw layout; several use CVAT's per-scene folder layout
    (<stem>/<stem>.bin with <stem>/0_CAM_FRONT.jpg, 1_CAM_FRONT_LEFT.jpg, ...),
    which lets each image keep its camera's name as the panel title in CVAT,
    numbered so they sort front cameras first.
    Names are the trafiq frame index zero-padded, so CVAT's natural sort keeps
    trafiq's frame order and the stem maps a CVAT frame back unambiguously.
    """
    import re

    buf = io.BytesIO()
    stems: dict[str, int] = {}
    root = Path(dataset.root)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for fr in dataset:
            stem = f"{fr.index:06d}"
            views = fr.views()
            if kind == "2d":
                if camera < 0:
                    # every camera in one task: <frame>_<camera index>_<name>
                    for k, v in enumerate(views):
                        img = root / v.image_path
                        if img.exists():
                            cam = re.sub(r"[^A-Za-z0-9]+", "_", v.name)
                            zf.write(img, f"{stem}_{k}_{cam}{img.suffix.lower()}")
                    stems[stem] = fr.index
                    continue
                if camera >= len(views):
                    continue
                img = root / views[camera].image_path
                if not img.exists():
                    continue
                zf.write(img, f"{stem}{img.suffix.lower()}")
            else:
                pts = root / fr.points_path if fr.points_path else None
                if pts is None or not pts.exists():
                    continue
                if pts.suffix.lower() != ".bin":
                    raise ValueError(f"3D upload expects KITTI .bin point clouds, got {pts.name}")
                if len(views) <= 1:
                    zf.write(pts, f"velodyne_points/data/{stem}.bin")
                    for v in views:
                        img = root / v.image_path
                        if img.exists():
                            zf.write(img, f"IMAGE_00/data/{stem}{img.suffix.lower()}")
                else:
                    zf.write(pts, f"{stem}/{stem}.bin")
                    for k, v in enumerate(views):
                        img = root / v.image_path
                        if img.exists():
                            cam = re.sub(r"[^A-Za-z0-9]+", "_", v.name)
                            zf.write(img, f"{stem}/{k}_{cam}{img.suffix.lower()}")
            stems[stem] = fr.index
    return buf.getvalue(), stems


@dataclass
class PushResult:
    task_id: int
    kind: str
    n_frames: int
    n_shapes: int
    n_tracks: int
    n_flagged: int
    url: str
    n_skipped: int = 0          # rows left out because the shape mode needs a mask
    labels: list[str] | None = None


def push(
    client: CvatClient,
    dataset,
    table: InstanceTable,
    *,
    name: str,
    kind: str = "2d",
    taxonomy: Taxonomy | None = None,
    use_tracks: bool = True,
    review_fraction: float = 0.2,
    project_id: int | None = None,
    camera: int = 0,
    shape: str = "box",
    stuff: InstanceTable | None = None,
    class_map: dict[int, str] | None = None,
) -> PushResult:
    """Create a CVAT task for `dataset` and write `table` into it as pre-labels.

    `class_map` (see parse_class_map) limits the task to some classes and can
    rename or merge them; `shape` picks boxes, masks, polygons or "auto".
    """
    if kind not in ("2d", "3d"):
        raise ValueError("kind must be '2d' or '3d'")
    tax = taxonomy or default_taxonomy()
    archive, stems = build_archive(dataset, kind, camera=camera)
    if not stems:
        raise ValueError(f"no {'images' if kind == '2d' else 'point clouds'} to upload")

    task_id = client.create_task(name, label_specs(tax, class_map, shape, kind),
                                 project_id=project_id)
    client.upload_archive(task_id, archive)
    return write_labels(client, task_id, table, kind=kind, taxonomy=tax,
                        use_tracks=use_tracks, review_fraction=review_fraction, camera=camera,
                        shape=shape, stuff=stuff, class_map=class_map)


def write_labels(
    client: CvatClient,
    task_id: int,
    table: InstanceTable,
    *,
    kind: str | None = None,
    taxonomy: Taxonomy | None = None,
    use_tracks: bool = True,
    review_fraction: float = 0.2,
    camera: int = 0,
    shape: str = "box",
    stuff: InstanceTable | None = None,
    class_map: dict[int, str] | None = None,
) -> PushResult:
    """Replace the annotations of an existing task with `table`.

    Frames are matched by file stem, which `build_archive` names after the
    trafiq frame index, so re-labeling a dataset and writing again lands every
    box on the frame it came from without re-uploading the data.
    """
    tax = taxonomy or default_taxonomy()
    if kind is None:
        kind = "3d" if client.request("GET", f"tasks/{task_id}").json().get("dimension") == "3d" else "2d"
    names = client.frame_names(task_id)
    if kind == "2d" and camera < 0:
        # all-camera task: frames are named <frame>_<camera index>_<name>
        index_to_frame = {}
        for i, n in enumerate(names):
            parts = Path(n).stem.split("_")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                index_to_frame[(int(parts[0]), int(parts[1]))] = i
        frame_of_row = np.array([index_to_frame.get((int(f), int(c)), -1)
                                 for f, c in zip(table.frame_idx, table.camera_id)], dtype=np.int64)
    else:
        index_to_frame = {_stem_index(n, -1): i for i, n in enumerate(names)}
        frame_of_row = np.array([index_to_frame.get(int(f), -1) for f in table.frame_idx],
                                dtype=np.int64)

    by_name = {lab["name"]: lab for lab in client.labels(task_id)}
    label_ids, attr_ids = {}, {}
    for c in tax:
        target = c.name if class_map is None else class_map.get(c.id)
        lab = by_name.get(target) if target else None
        if lab is None:
            continue
        label_ids[c.id] = int(lab["id"])
        attr_ids[int(lab["id"])] = {a["name"]: int(a["id"]) for a in lab.get("attributes", [])}

    stuff_frames = None
    if stuff is not None and len(stuff):
        if kind == "2d" and camera < 0:
            stuff_frames = np.array([index_to_frame.get((int(f), int(c)), -1)
                                     for f, c in zip(stuff.frame_idx, stuff.camera_id)],
                                    dtype=np.int64)
        else:
            stuff_frames = np.array([index_to_frame.get(int(f), -1) for f in stuff.frame_idx],
                                    dtype=np.int64)
    payload = build_payload(table, frame_of_row, label_ids, attr_ids, len(names),
                            kind=kind, use_tracks=use_tracks, review_fraction=review_fraction,
                            camera=camera, shape=shape, stuff=stuff, stuff_frames=stuff_frames)
    client.put_annotations(task_id, payload)
    _, flag = review_marks(table.uncertainty, review_fraction)
    if kind == "2d":
        flag &= (table.camera_id == camera) if camera >= 0 else (table.camera_id >= 0)
    in_task = (frame_of_row >= 0) & np.isin(table.class_id, list(label_ids))
    if kind == "2d" and camera >= 0:
        in_task &= table.camera_id == camera
    no_mask = np.array([m is None for m in table.masks], dtype=bool)
    skipped = int((in_task & no_mask).sum()) if (kind == "2d" and shape in ("mask", "polygon")) else 0
    flag &= np.isin(table.class_id, list(label_ids))
    return PushResult(
        task_id=task_id, kind=kind, n_frames=len(names),
        n_shapes=len(payload["shapes"]), n_tracks=len(payload["tracks"]),
        n_flagged=int(flag[frame_of_row >= 0].sum()),
        url=f"{client.url}/tasks/{task_id}",
        n_skipped=skipped,
        labels=sorted(by_name),
    )


def pull(client: CvatClient, task_id: int, taxonomy: Taxonomy | None = None) -> InstanceTable:
    """Read a task's current (reviewed) annotations back into an InstanceTable.

    2D tasks go through CVAT's own XML export, so track interpolation is
    resolved by the server exactly as the reviewer saw it. 3D cuboids, which
    CVAT XML cannot carry, are read from the annotation JSON.
    """
    tax = taxonomy or default_taxonomy()
    task = client.request("GET", f"tasks/{task_id}").json()
    names = client.frame_names(task_id)
    frame_index = np.array([_stem_index(n, i) for i, n in enumerate(names)])

    if task.get("dimension") == "3d":
        labels = {int(lab["id"]): lab["name"] for lab in client.labels(task_id)}
        ann = client.get_annotations(task_id)
        out = InstanceTable()
        for s in ann.get("shapes", []):
            if s.get("type") != "cuboid":
                continue
            p = s["points"]
            cdef = tax.get(labels.get(int(s["label_id"]), ""))
            box3d = [p[0], p[1], p[2] - p[8] / 2.0, p[6], p[7], p[8], p[5]]
            out.append(frame_idx=int(frame_index[int(s["frame"])]),
                       class_id=cdef.id if cdef else -1, box=np.zeros(4, np.float32),
                       score=1.0, box3d=box3d)
        out.meta["source"] = "cvat"
        return out

    import tempfile

    from trafiq.export.cvat import read_cvat_xml

    blob = client.export_annotations(task_id)
    with tempfile.TemporaryDirectory() as d:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            zf.extractall(d)
        xml = next(Path(d).rglob("*.xml"))
        table, _, _ = read_cvat_xml(xml, tax, rasterize_polygons=False)
    # CVAT numbers frames from 0 in upload order; map back to trafiq indices
    table.frame_idx[:] = frame_index[table.frame_idx]
    return table


def _stem_index(name: str, fallback: int) -> int:
    stem = Path(name).stem
    return int(stem) if stem.isdigit() else fallback
