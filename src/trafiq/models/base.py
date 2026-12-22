"""Model protocols and a lazy registry.

Every backend is optional. The registry stores *constructors*, never imported
modules, so `import trafiq` costs nothing even when torch, transformers and
ultralytics are all installed, and a missing backend fails at the point of use
with a message naming the extra to install rather than at import time.

Four roles:

* `Detector2D`  - image -> boxes + classes + scores
* `Segmenter`   - image + box/point prompts -> masks
* `Detector3D`  - point cloud -> oriented 3D boxes
* `Classifier`  - image crops -> class scores (for attribute heads)

A backend only has to satisfy the protocol; it does not have to subclass
anything.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(slots=True)
class Detections2D:
    boxes: np.ndarray                      # (N,4) xyxy in source pixels
    scores: np.ndarray                     # (N,)
    class_ids: np.ndarray                  # (N,) taxonomy ids, -1 if unmapped
    masks: list[dict | None] = field(default_factory=list)
    logits: np.ndarray | None = None       # (N,C) when the backend exposes them
    # panoptic "stuff" regions (road, sky, ...): (class_id, rle mask, score),
    # one per class, never instances - they bypass NMS, fusion and tracking
    stuff: list[tuple[int, dict, float]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.boxes)

    @classmethod
    def empty(cls) -> Detections2D:
        return cls(
            boxes=np.zeros((0, 4), np.float32),
            scores=np.zeros(0, np.float32),
            class_ids=np.zeros(0, np.int16),
            masks=[],
        )

    def filter(self, keep: np.ndarray) -> Detections2D:
        keep = np.asarray(keep)
        if keep.dtype == bool:
            keep = np.flatnonzero(keep)
        return Detections2D(
            boxes=self.boxes[keep],
            scores=self.scores[keep],
            class_ids=self.class_ids[keep],
            masks=[self.masks[i] for i in keep] if self.masks else [],
            logits=None if self.logits is None else self.logits[keep],
            stuff=list(self.stuff),
        )


@dataclass(slots=True)
class Detections3D:
    boxes3d: np.ndarray                    # (N,7) x y z dx dy dz yaw
    scores: np.ndarray                     # confidence an object is here
    class_ids: np.ndarray
    class_scores: np.ndarray | None = None  # confidence in the class, if separable
    n_points: np.ndarray | None = None
    # the measured part of each object, before any completion to a size prior;
    # its projection is the *visible* 2D box, which is what 2D labels want
    visible_boxes3d: np.ndarray | None = None
    # 1 where the detector oriented the box from the object's shape (front known)
    front_hints: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.boxes3d)

    @classmethod
    def empty(cls) -> Detections3D:
        return cls(
            boxes3d=np.zeros((0, 7), np.float64),
            scores=np.zeros(0, np.float32),
            class_ids=np.zeros(0, np.int16),
        )


@runtime_checkable
class Detector2D(Protocol):
    name: str

    def detect(self, images: Sequence[np.ndarray], **kwargs: Any) -> list[Detections2D]: ...


@runtime_checkable
class Segmenter(Protocol):
    name: str

    def segment(
        self, image: np.ndarray, boxes: np.ndarray, **kwargs: Any
    ) -> list[dict | None]: ...


@runtime_checkable
class Detector3D(Protocol):
    name: str

    def detect3d(self, points: np.ndarray, **kwargs: Any) -> Detections3D: ...


@runtime_checkable
class Classifier(Protocol):
    name: str

    def classify(self, crops: Sequence[np.ndarray], **kwargs: Any) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BackendSpec:
    name: str
    role: str                     # detector2d | segmenter | detector3d | classifier
    factory: Callable[..., Any]
    requires: tuple[str, ...] = ()
    extra: str = ""               # pip extra that provides `requires`
    description: str = ""


_REGISTRY: dict[str, BackendSpec] = {}


def register(
    name: str,
    role: str,
    *,
    requires: Sequence[str] = (),
    extra: str = "",
    description: str = "",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(factory: Callable[..., Any]) -> Callable[..., Any]:
        _REGISTRY[name] = BackendSpec(
            name=name,
            role=role,
            factory=factory,
            requires=tuple(requires),
            extra=extra,
            description=description,
        )
        return factory

    return deco


def is_available(name: str) -> bool:
    spec = _REGISTRY.get(name)
    if spec is None:
        return False
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in spec.requires)


def missing_requirements(name: str) -> list[str]:
    spec = _REGISTRY.get(name)
    if spec is None:
        return []
    import importlib.util

    return [m for m in spec.requires if importlib.util.find_spec(m) is None]


def build(name: str, **kwargs: Any) -> Any:
    spec = _REGISTRY.get(name)
    if spec is None:
        raise KeyError(f"unknown backend {name!r}; available: {sorted(_REGISTRY)}")
    missing = missing_requirements(name)
    if missing:
        hint = f"pip install 'trafiq[{spec.extra}]'" if spec.extra else f"pip install {' '.join(missing)}"
        raise ImportError(
            f"backend {name!r} needs {missing} which are not installed.\n  try: {hint}"
        )
    return spec.factory(**kwargs)


def list_backends(role: str | None = None) -> list[BackendSpec]:
    out = [s for s in _REGISTRY.values() if role is None or s.role == role]
    return sorted(out, key=lambda s: (s.role, s.name))


def registry_report() -> str:
    lines = [f"{'backend':<16}{'role':<13}{'status':<22}description"]
    for s in list_backends():
        if is_available(s.name):
            status = "ready"
        else:
            missing = missing_requirements(s.name)
            status = f"needs {missing[0]}" if missing else "unavailable"
        lines.append(f"{s.name:<16}{s.role:<13}{status:<22}{s.description}")
    return "\n".join(lines)
