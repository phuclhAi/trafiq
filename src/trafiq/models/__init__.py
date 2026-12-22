from trafiq.models import backends as _backends  # noqa: F401  (registers builtins)
from trafiq.models.base import (
    BackendSpec,
    Classifier,
    Detections2D,
    Detections3D,
    Detector2D,
    Detector3D,
    Segmenter,
    build,
    is_available,
    list_backends,
    missing_requirements,
    register,
    registry_report,
)

__all__ = [
    "BackendSpec", "Classifier", "Detections2D", "Detections3D",
    "Detector2D", "Detector3D", "Segmenter",
    "build", "is_available", "list_backends", "missing_requirements",
    "register", "registry_report",
]
