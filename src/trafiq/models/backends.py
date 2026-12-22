"""Concrete backends.

`lidar_cluster` is the only one with no third-party requirement, and it is the
default for that reason: the tool must produce labels on a laptop with nothing
installed. The rest are thin adapters whose job is to translate a library's
output into taxonomy class ids - which is where the real work is, because every
checkpoint speaks its own class vocabulary and getting that mapping wrong
silently mislabels the dataset rather than raising.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from trafiq.models.base import (
    Detections2D,
    Detections3D,
    register,
)
from trafiq.taxonomy import Taxonomy, default_taxonomy

# ---------------------------------------------------------------------------
# Geometric 3D detector - always available
# ---------------------------------------------------------------------------


class LidarClusterDetector:
    """Ground removal + spherical clustering + oriented box fit.

    No weights, no GPU, no training data. Quality is modest (see the benchmark
    numbers in the README) but it is real geometry, and it gives a first pass of
    3D boxes on a dataset where no pretrained 3D detector knows the classes.
    """

    name = "lidar_cluster"

    def __init__(self, taxonomy: Taxonomy | None = None, **cfg: Any) -> None:
        from trafiq.labeling.pointcloud import ClusterConfig

        self.tax = taxonomy or default_taxonomy()
        valid = {f for f in ClusterConfig.__dataclass_fields__}
        self.cfg = ClusterConfig(**{k: v for k, v in cfg.items() if k in valid})

    def detect3d(self, points: np.ndarray, **kwargs: Any) -> Detections3D:
        from trafiq.labeling.pointcloud import propose_boxes3d

        props = propose_boxes3d(points, self.cfg, self.tax)
        if not props:
            return Detections3D.empty()
        return Detections3D(
            boxes3d=np.stack([p.box3d for p in props]),
            scores=np.array([p.score for p in props], dtype=np.float32),
            class_ids=np.array([p.class_id for p in props], dtype=np.int16),
            class_scores=np.array([p.class_score for p in props], dtype=np.float32),
            n_points=np.array([p.n_points for p in props], dtype=np.int64),
            visible_boxes3d=np.stack([p.observed_box3d for p in props]),
            front_hints=np.array([p.front_hint for p in props], dtype=np.int8),
        )


@register("lidar_cluster", "detector3d",
          description="geometric LiDAR clustering; no weights required")
def _build_lidar_cluster(**kwargs: Any) -> LidarClusterDetector:
    return LidarClusterDetector(**kwargs)


# ---------------------------------------------------------------------------
# Ultralytics YOLO
# ---------------------------------------------------------------------------


class UltralyticsDetector:
    """YOLOv8/v11 detection or segmentation via the ultralytics package."""

    name = "yolo"

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        taxonomy: Taxonomy | None = None,
        conf: float = 0.25,
        iou: float = 0.6,
        device: str | None = None,
        imgsz: int = 960,
        class_map: str = "coco",
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights)
        self.tax = taxonomy or default_taxonomy()
        self.conf = conf
        self.iou = iou
        self.device = device
        self.imgsz = imgsz
        self._lut = self._build_lut(class_map)

    def _build_lut(self, class_map: str) -> dict[int, int]:
        """Model class index -> taxonomy id, matched by name.

        Names are resolved first against our own taxonomy, then through the
        named dataset mapping. A model class that matches neither maps to -1 and
        its detections are dropped, which is safer than assigning them to
        whatever id happens to be numerically equal.
        """
        names = getattr(self.model, "names", {}) or {}
        dataset_map = self.tax.mapping_from(class_map)
        lut: dict[int, int] = {}
        for idx, name in names.items():
            cdef = self.tax.get(name)
            if cdef is not None:
                lut[int(idx)] = cdef.id
            elif name in dataset_map:
                lut[int(idx)] = dataset_map[name]
            else:
                lut[int(idx)] = -1
        return lut

    def detect(self, images: Sequence[np.ndarray], **kwargs: Any) -> list[Detections2D]:
        from trafiq.core import rle

        results = self.model.predict(
            list(images), conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, verbose=False, **kwargs
        )
        out: list[Detections2D] = []
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                out.append(Detections2D.empty())
                continue
            boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            scores = res.boxes.conf.cpu().numpy().astype(np.float32)
            raw_cls = res.boxes.cls.cpu().numpy().astype(int)
            cls = np.array([self._lut.get(int(c), -1) for c in raw_cls], dtype=np.int16)
            masks: list[dict | None] = []
            if getattr(res, "masks", None) is not None:
                data = res.masks.data.cpu().numpy()
                h, w = res.orig_shape
                for m in data:
                    mm = m.astype(bool)
                    if mm.shape != (h, w):
                        mm = _resize_mask(mm, h, w)
                    masks.append(rle.encode(mm))
            else:
                masks = [None] * len(boxes)
            det = Detections2D(boxes=boxes, scores=scores, class_ids=cls, masks=masks)
            out.append(det.filter(cls >= 0))
        return out


def _resize_mask(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    from PIL import Image

    im = Image.fromarray(mask.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
    return np.asarray(im) > 127


@register("yolo", "detector2d", requires=("ultralytics",), extra="yolo",
          description="Ultralytics YOLO detection/segmentation")
def _build_yolo(**kwargs: Any) -> UltralyticsDetector:
    return UltralyticsDetector(**kwargs)


# ---------------------------------------------------------------------------
# Torchvision detection
# ---------------------------------------------------------------------------


class TorchvisionDetector:
    """A COCO-pretrained torchvision detector (Faster R-CNN, RetinaNet, FCOS)."""

    name = "torchvision"

    COCO_NAMES = [
        "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
        "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    ]

    def __init__(
        self,
        arch: str = "fasterrcnn_mobilenet_v3_large_fpn",
        taxonomy: Taxonomy | None = None,
        conf: float = 0.3,
        device: str = "cpu",
        weights: str = "DEFAULT",
    ) -> None:
        import torch
        import torchvision

        self.torch = torch
        self.tax = taxonomy or default_taxonomy()
        self.conf = conf
        self.device = device
        ctor = getattr(torchvision.models.detection, arch)
        self.model = ctor(weights=weights).eval().to(device)
        mapping = self.tax.mapping_from("coco")
        self._lut = {
            i: (self.tax[n].id if n in self.tax else mapping.get(n, -1))
            for i, n in enumerate(self.COCO_NAMES)
        }

    def detect(self, images: Sequence[np.ndarray], **kwargs: Any) -> list[Detections2D]:
        torch = self.torch
        tensors = [
            torch.from_numpy(im).permute(2, 0, 1).float().div_(255).to(self.device)
            for im in images
        ]
        with torch.inference_mode():
            preds = self.model(tensors)
        out: list[Detections2D] = []
        for p in preds:
            boxes = p["boxes"].cpu().numpy().astype(np.float32)
            scores = p["scores"].cpu().numpy().astype(np.float32)
            labels = p["labels"].cpu().numpy().astype(int)
            cls = np.array([self._lut.get(int(x), -1) for x in labels], dtype=np.int16)
            keep = (scores >= self.conf) & (cls >= 0)
            det = Detections2D(
                boxes=boxes, scores=scores, class_ids=cls, masks=[None] * len(boxes)
            )
            out.append(det.filter(keep))
        return out


@register("torchvision", "detector2d", requires=("torch", "torchvision"), extra="torch",
          description="COCO-pretrained torchvision detector")
def _build_torchvision(**kwargs: Any) -> TorchvisionDetector:
    return TorchvisionDetector(**kwargs)


class NuclioDetector:
    """Any detector already deployed as a CVAT serverless (nuclio) function.

    A team that runs CVAT usually has its detectors there already; calling the
    function over HTTP reuses that exact model - same weights, same runtime -
    without installing a deep-learning stack next to trafiq. The request and
    response are CVAT's own detector contract: a base64 image and threshold in,
    a list of ``{"label", "points", "confidence", "type"}`` out. Label names
    are matched against the taxonomy, then through its `vocabulary` mapping
    (COCO by default, which covers YOLO-family models).
    """

    name = "nuclio"

    def __init__(
        self,
        url: str,
        taxonomy: Taxonomy | None = None,
        conf: float = 0.3,
        vocabulary: str = "coco",
        timeout: float = 60.0,
        cache_dir: str | None = None,
        retries: int = 3,
    ) -> None:
        import requests

        self._s = requests.Session()
        self.url = url
        # responses keyed by image content: re-running a pipeline (another
        # fusion setting, another camera subset) costs no model calls
        self.cache = None
        if cache_dir:
            from pathlib import Path

            self.cache = Path(cache_dir)
            self.cache.mkdir(parents=True, exist_ok=True)
        self.conf = conf
        self.timeout = timeout
        self.retries = retries
        self.tax = taxonomy or default_taxonomy()
        self._vocab = self.tax.mapping_from(vocabulary)

    def _class_id(self, label: str) -> int:
        if label in self.tax:
            return self.tax[label].id
        return self._vocab.get(label, -1)

    def _call(self, im: np.ndarray) -> list:
        """One image through the function, through the cache when enabled."""
        import base64
        import gzip
        import hashlib
        import io
        import json

        from PIL import Image

        key = None
        if self.cache is not None:
            h = hashlib.sha1(np.ascontiguousarray(im).tobytes())
            h.update(f"{self.url}|{self.conf}".encode())
            key = self.cache / f"{h.hexdigest()}.json.gz"
            plain = key.with_suffix("")  # caches written before compression
            if key.exists():
                return json.loads(gzip.decompress(key.read_bytes()).decode("utf-8"))
            if plain.exists():
                return json.loads(plain.read_text(encoding="utf-8"))
        import time

        import requests

        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=95)
        body = {"image": base64.b64encode(buf.getvalue()).decode(), "threshold": self.conf}
        # a long labeling run should survive a function that stalls or restarts
        # for a moment; a function that stays down still fails the run
        for attempt in range(self.retries + 1):
            try:
                r = self._s.post(self.url, timeout=self.timeout, json=body)
                if r.status_code < 500:
                    break
            except (requests.ConnectionError, requests.Timeout):
                if attempt == self.retries:
                    raise
            time.sleep(2.0 * 2**attempt)
        r.raise_for_status()
        payload = r.json()
        if key is not None:
            # segmentation responses carry dense masks; they compress ~50x
            key.write_bytes(gzip.compress(json.dumps(payload).encode("utf-8"), compresslevel=6))
        return payload

    def detect(self, images: Sequence[np.ndarray], **kwargs: Any) -> list[Detections2D]:
        from trafiq.core import rle

        out: list[Detections2D] = []
        for im in images:
            height, width = im.shape[:2]
            payload = self._call(im)
            boxes, scores, cls, masks, stuff = [], [], [], [], []
            for d in payload:
                cid = self._class_id(str(d.get("label", "")))
                if cid < 0:
                    continue
                score = float(d.get("confidence", 1.0))
                mask = None
                if d.get("type") == "mask" and d.get("mask"):
                    full = decode_cvat_dense_mask(d["mask"], height, width)
                    if full is None or not full.any():
                        continue
                    ys, xs = np.nonzero(full)
                    box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                    mask = rle.encode(full)
                else:
                    pts = [float(v) for v in d.get("points", [])]
                    if len(pts) < 4:
                        continue
                    if d.get("type", "rectangle") != "rectangle":
                        xs, ys = pts[0::2], pts[1::2]  # polygon -> its bounding box
                        pts = [min(xs), min(ys), max(xs), max(ys)]
                    box = pts[:4]
                if self.tax[cid].group == "stuff":
                    # one region per class: road and sky are never instances
                    if mask is not None:
                        stuff.append((cid, mask, score))
                    continue
                boxes.append(box)
                scores.append(score)
                cls.append(cid)
                masks.append(mask)
            boxes_a = np.asarray(boxes, np.float32).reshape(-1, 4)
            cls_a = np.asarray(cls, np.int16)
            out.append(Detections2D(
                boxes=boxes_a,
                scores=np.asarray(scores, np.float32),
                class_ids=resolve_person_role(boxes_a, cls_a, self.tax),
                masks=masks,
                stuff=merge_stuff(stuff),
            ))
        return out


def merge_stuff(stuff: list[tuple[int, dict, float]]) -> list[tuple[int, dict, float]]:
    """One region per stuff class: union the segments that map to the same class.

    Several source classes fold into one taxonomy class (COCO's house, roof and
    building-other are all `building`), so a frame can carry two building
    segments; panoptic stuff has exactly one id per class.
    """
    from trafiq.core import rle

    by_class: dict[int, list[tuple[dict, float]]] = {}
    for cid, mask, score in stuff:
        by_class.setdefault(cid, []).append((mask, score))
    out = []
    for cid, parts in by_class.items():
        masks = [m for m, _ in parts]
        merged = masks[0] if len(masks) == 1 else rle.merge(masks)
        areas = np.array([rle.area(m) for m in masks], dtype=np.float64)
        score = float(np.average([s for _, s in parts], weights=np.maximum(areas, 1)))
        out.append((cid, merged, score))
    return out


def decode_cvat_dense_mask(values, height: int, width: int) -> np.ndarray | None:
    """CVAT serverless mask -> full-image boolean array.

    Detector functions return a mask as its bounding-box crop flattened
    row-major (0/255 per pixel) followed by [x1, y1, x2, y2], inclusive.
    Returns None when the payload does not fit that shape.
    """
    if len(values) < 5:
        return None
    x1, y1, x2, y2 = (int(round(float(v))) for v in values[-4:])
    h, w = y2 - y1 + 1, x2 - x1 + 1
    crop = np.asarray(values[:-4], dtype=np.float32)
    if h <= 0 or w <= 0 or crop.size != h * w:
        return None
    crop = crop.reshape(h, w) > 0
    full = np.zeros((height, width), dtype=bool)
    ys, xs = max(y1, 0), max(x1, 0)
    ye, xe = min(y2 + 1, height), min(x2 + 1, width)
    if ye <= ys or xe <= xs:
        return None
    full[ys:ye, xs:xe] = crop[ys - y1:ye - y1, xs - x1:xe - x1]
    return full


def resolve_person_role(boxes: np.ndarray, class_ids: np.ndarray, tax: Taxonomy) -> np.ndarray:
    """Split a detector's generic `person` into rider or pedestrian by context.

    COCO has one person class; the taxonomy has two, and the mapping can only
    pick one of them blindly. A person whose box mostly sits on a two-wheeler
    (motorbike, bicycle, cyclo) is riding it; anyone else is on foot.
    """
    names = {c.id: c.name for c in tax}
    rider = tax.get("motorbike_rider")
    walker = tax.get("pedestrian")
    if rider is None or walker is None or len(class_ids) == 0:
        return class_ids
    out = class_ids.copy()
    people = np.flatnonzero(np.isin(out, [rider.id, walker.id]))
    wheels = np.flatnonzero([names.get(int(c)) in ("motorbike", "bicycle", "cyclo") for c in out])
    if len(people) == 0:
        return out
    out[people] = walker.id
    if len(wheels):
        from trafiq.core.geometry import box_ioa

        ioa = box_ioa(boxes[people], boxes[wheels])  # share of the person on a vehicle
        out[people[(ioa > 0.2).any(axis=1)]] = rider.id
    return out


@register("nuclio", "detector2d", requires=("requests",), extra="cvat",
          description="a detector deployed in CVAT as a nuclio function, called over HTTP")
def _build_nuclio(**kwargs: Any) -> NuclioDetector:
    return NuclioDetector(**kwargs)


# ---------------------------------------------------------------------------
# Open-vocabulary detection
# ---------------------------------------------------------------------------


class OwlDetector:
    """OWLv2 open-vocabulary detection driven by the taxonomy's prompts.

    The reason to care: `xe ba gac` and `xich lo` appear in no public class
    vocabulary, so a closed-set detector can never label them. An open-vocab
    model takes the phrasings stored on each ClassDef and can.
    """

    name = "owl"

    def __init__(
        self,
        model_id: str = "google/owlv2-base-patch16-ensemble",
        taxonomy: Taxonomy | None = None,
        conf: float = 0.12,
        device: str = "cpu",
        classes: Sequence[str] | None = None,
    ) -> None:
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        self.tax = taxonomy or default_taxonomy()
        self.conf = conf
        self.device = device
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).eval().to(device)
        self.prompts, self.owners = self.tax.prompt_list(classes)

    def detect(self, images: Sequence[np.ndarray], **kwargs: Any) -> list[Detections2D]:
        from PIL import Image

        torch = self.torch
        pil = [Image.fromarray(im) for im in images]
        inputs = self.processor(
            text=[self.prompts] * len(pil), images=pil, return_tensors="pt"
        ).to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        sizes = torch.tensor([[im.shape[0], im.shape[1]] for im in images]).to(self.device)
        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=sizes, threshold=self.conf
        )
        owners = np.array(self.owners, dtype=np.int16)
        out: list[Detections2D] = []
        for r in results:
            boxes = r["boxes"].cpu().numpy().astype(np.float32)
            scores = r["scores"].cpu().numpy().astype(np.float32)
            labels = r["labels"].cpu().numpy().astype(int)
            cls = owners[np.clip(labels, 0, len(owners) - 1)] if len(owners) else labels
            out.append(
                Detections2D(
                    boxes=boxes, scores=scores,
                    class_ids=np.asarray(cls, dtype=np.int16),
                    masks=[None] * len(boxes),
                )
            )
        return out


@register("owl", "detector2d", requires=("torch", "transformers"), extra="owl",
          description="OWLv2 open-vocabulary detector driven by taxonomy prompts")
def _build_owl(**kwargs: Any) -> OwlDetector:
    return OwlDetector(**kwargs)


# ---------------------------------------------------------------------------
# Segment Anything
# ---------------------------------------------------------------------------


class SamSegmenter:
    """SAM / SAM2 box-prompted segmentation.

    Boxes come from whatever detector ran first; SAM turns each into a mask.
    Masks are post-processed with `largest_component` because SAM regularly
    returns speckle outside the prompt, and a stray blob 200 px away is worse
    than no mask for an annotator who then has to erase it.
    """

    name = "sam"

    def __init__(
        self,
        checkpoint: str,
        model_type: str = "vit_b",
        device: str = "cpu",
        multimask: bool = False,
        keep_largest: bool = True,
    ) -> None:
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        self.torch = torch
        sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device)
        self.predictor = SamPredictor(sam)
        self.device = device
        self.multimask = multimask
        self.keep_largest = keep_largest

    def segment(self, image: np.ndarray, boxes: np.ndarray, **kwargs: Any) -> list[dict | None]:
        from trafiq.core import rle

        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if len(boxes) == 0:
            return []
        torch = self.torch
        self.predictor.set_image(image)
        tb = self.predictor.transform.apply_boxes_torch(
            torch.as_tensor(boxes, device=self.device), image.shape[:2]
        )
        with torch.inference_mode():
            masks, scores, _ = self.predictor.predict_torch(
                point_coords=None, point_labels=None,
                boxes=tb, multimask_output=self.multimask,
            )
        masks = masks.cpu().numpy()
        out: list[dict | None] = []
        for i in range(len(boxes)):
            m = masks[i]
            if m.ndim == 3:
                best = int(np.argmax(scores[i].cpu().numpy())) if self.multimask else 0
                m = m[best]
            if not m.any():
                out.append(None)
                continue
            enc = rle.encode(m.astype(bool))
            out.append(rle.largest_component(enc) if self.keep_largest else enc)
        return out


@register("sam", "segmenter", requires=("torch", "segment_anything"), extra="sam",
          description="Segment Anything box-prompted masks")
def _build_sam(**kwargs: Any) -> SamSegmenter:
    return SamSegmenter(**kwargs)


# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------


class OnnxDetector:
    """A YOLO-family ONNX graph, for deployment without the training stack.

    Expects the common export layout: input NCHW float32 in [0,1], output
    (1, 4+C, A) or (1, A, 4+C) with xywh boxes in input-image pixels.
    """

    name = "onnx"

    def __init__(
        self,
        model_path: str,
        class_names: Sequence[str],
        taxonomy: Taxonomy | None = None,
        conf: float = 0.25,
        iou: float = 0.6,
        providers: Sequence[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            model_path, providers=list(providers or ort.get_available_providers())
        )
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.imgsz = int(shape[2]) if isinstance(shape[2], int) else 640
        self.tax = taxonomy or default_taxonomy()
        self.conf = conf
        self.iou = iou
        mapping = self.tax.mapping_from("coco")
        self._lut = {
            i: (self.tax[n].id if n in self.tax else mapping.get(n, -1))
            for i, n in enumerate(class_names)
        }

    def detect(self, images: Sequence[np.ndarray], **kwargs: Any) -> list[Detections2D]:
        from trafiq.core.geometry import batched_nms, cxcywh_to_xyxy
        from trafiq.io.readers import resize_image, resize_scale

        out: list[Detections2D] = []
        for im in images:
            h, w = im.shape[:2]
            scale = resize_scale((w, h), (self.imgsz, self.imgsz))
            letter = resize_image(im, (self.imgsz, self.imgsz), keep_aspect=True)
            x = letter.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
            raw = self.session.run(None, {self.input_name: x})[0]
            pred = np.squeeze(raw, axis=0)
            if pred.shape[0] < pred.shape[1]:
                pred = pred.T                      # (A, 4+C)
            boxes_xywh = pred[:, :4]
            cls_scores = pred[:, 4:]
            scores = cls_scores.max(axis=1)
            cls_idx = cls_scores.argmax(axis=1)
            keep = scores >= self.conf
            boxes = cxcywh_to_xyxy(boxes_xywh[keep]) / scale
            scores = scores[keep].astype(np.float32)
            cls = np.array([self._lut.get(int(c), -1) for c in cls_idx[keep]], dtype=np.int16)
            ok = cls >= 0
            boxes, scores, cls = boxes[ok], scores[ok], cls[ok]
            if len(boxes):
                k = batched_nms(boxes, scores, cls, self.iou)
                boxes, scores, cls = boxes[k], scores[k], cls[k]
            out.append(
                Detections2D(
                    boxes=boxes.astype(np.float32), scores=scores,
                    class_ids=cls, masks=[None] * len(boxes),
                )
            )
        return out


@register("onnx", "detector2d", requires=("onnxruntime",), extra="onnx",
          description="YOLO-family ONNX graph")
def _build_onnx(**kwargs: Any) -> OnnxDetector:
    return OnnxDetector(**kwargs)
