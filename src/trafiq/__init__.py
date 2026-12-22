"""trafiq - auto-labeling and data engine for 2D/3D traffic scenes."""

__version__ = "0.1.0"

from trafiq.core.types import Calibration, Frame, Instance, InstanceTable
from trafiq.taxonomy import Taxonomy, course4_taxonomy, default_taxonomy, load_taxonomy

__all__ = [
    "Calibration",
    "Frame",
    "Instance",
    "InstanceTable",
    "Taxonomy",
    "__version__",
    "course4_taxonomy",
    "default_taxonomy",
    "load_taxonomy",
]
