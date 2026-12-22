"""Class ontology for traffic scenes, Vietnam-first.

Why this is its own module rather than a flat list of strings:

1. **Vietnamese traffic is motorbike-dominated.** Public datasets (COCO, KITTI,
   nuScenes, Cityscapes) were collected in Europe/US/China and treat
   `motorcycle` as a rare class. Here it is 60-80% of instances, riders are
   frequently carrying passengers or cargo, and there are vehicle types
   (xe ba gac, xich lo, xe day hang) that simply do not exist in those label
   sets. A taxonomy that cannot express them forces the annotator to lie.

2. **Auto-labeling needs prompts, not just names.** Open-vocabulary detectors
   are driven by text. `prompts` carries the phrasings that actually fire on
   these objects, which is domain knowledge that belongs next to the class.

3. **Everything must round-trip.** Training runs on public checkpoints, so each
   class carries its mapping into and out of COCO / KITTI / nuScenes / BDD100K
   and the 4-class set used in the course labeling guideline.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Rigid-body priors in metres (length, width, height), used to seed 3D box
# fitting when a cluster is partially observed. Numbers are medians measured
# from Vietnamese road vehicles, not from KITTI.
VN_SIZE_PRIORS: dict[str, tuple[float, float, float]] = {
    "motorbike": (1.90, 0.70, 1.30),
    "motorbike_rider": (1.90, 0.70, 1.70),
    "bicycle": (1.70, 0.60, 1.20),
    "cyclo": (2.40, 1.00, 1.60),
    "xe_ba_gac": (3.00, 1.20, 1.60),
    "car": (4.40, 1.78, 1.50),
    "taxi": (4.40, 1.78, 1.50),
    "van": (5.00, 1.90, 2.10),
    "pickup": (5.30, 1.85, 1.85),
    "minibus": (6.00, 2.10, 2.60),
    "bus": (11.00, 2.55, 3.30),
    "truck": (7.50, 2.40, 3.00),
    "trailer_truck": (16.00, 2.55, 4.00),
    "construction_vehicle": (7.00, 2.60, 3.20),
    "pedestrian": (0.60, 0.60, 1.62),
    "street_vendor_cart": (1.60, 0.80, 1.40),
    "animal": (1.20, 0.40, 0.90),
    "traffic_cone": (0.35, 0.35, 0.70),
    "barrier": (2.00, 0.30, 1.00),
    "traffic_sign": (0.70, 0.10, 0.70),
    "traffic_light": (0.40, 0.30, 1.00),
}

# Rough relative instance frequency in Vietnamese urban traffic. Geometry alone
# cannot tell a motorbike from a vendor cart of the same size; without a prior
# the size classifier splits such ties evenly and hands rare classes a large
# share of the most common object on the road. Only ratios matter.
VN_CLASS_FREQUENCY: dict[str, float] = {
    "motorbike": 40.0,
    "motorbike_rider": 4.0,
    "bicycle": 3.0,
    "cyclo": 0.5,
    "xe_ba_gac": 1.0,
    "car": 10.0,
    "taxi": 2.0,
    "van": 1.5,
    "pickup": 1.0,
    "minibus": 1.0,
    "bus": 1.0,
    "truck": 2.0,
    "trailer_truck": 0.3,
    "construction_vehicle": 0.2,
    "pedestrian": 5.0,
    "street_vendor_cart": 0.5,
    "animal": 0.2,
    "traffic_cone": 2.0,
    "barrier": 2.0,
    "traffic_sign": 3.0,
    "traffic_light": 1.0,
}


@dataclass(slots=True)
class ClassDef:
    """One class in the ontology."""

    id: int
    name: str
    vi: str = ""                        # Vietnamese display name
    group: str = "other"                # vehicle | vru | static | stuff | other
    prompts: list[str] = field(default_factory=list)
    color: tuple[int, int, int] = (200, 200, 200)
    size_prior: tuple[float, float, float] | None = None
    min_area: float = 16.0              # px^2 below which a 2D box is noise
    rider_class: str | None = None      # e.g. motorbike -> motorbike_rider
    maps: dict[str, str] = field(default_factory=dict)  # dataset -> their name
    frequency: float = 1.0              # relative prior, used to break size ties

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "vi": self.vi,
            "group": self.group,
            "prompts": self.prompts,
            "color": list(self.color),
            "size_prior": list(self.size_prior) if self.size_prior else None,
            "min_area": self.min_area,
            "rider_class": self.rider_class,
            "maps": self.maps,
            "frequency": self.frequency,
        }


def _c(
    id: int,
    name: str,
    vi: str,
    group: str,
    color: tuple[int, int, int],
    prompts: Sequence[str],
    maps: dict[str, str] | None = None,
    min_area: float = 16.0,
    rider_class: str | None = None,
) -> ClassDef:
    return ClassDef(
        id=id,
        name=name,
        vi=vi,
        group=group,
        color=color,
        prompts=list(prompts),
        size_prior=VN_SIZE_PRIORS.get(name),
        min_area=min_area,
        rider_class=rider_class,
        maps=dict(maps or {}),
        frequency=VN_CLASS_FREQUENCY.get(name, 1.0),
    )


# ---------------------------------------------------------------------------
# The default Vietnam traffic ontology
# ---------------------------------------------------------------------------

VN_TRAFFIC_CLASSES: list[ClassDef] = [
    _c(0, "motorbike", "xe máy", "vehicle", (255, 87, 34),
       ["a motorbike", "a motorcycle", "a scooter", "a moped"],
       {"coco": "motorcycle", "kitti": "Cyclist", "nuscenes": "vehicle.motorcycle",
        "bdd100k": "motor", "course4": ""},
       min_area=64.0, rider_class="motorbike_rider"),

    _c(1, "motorbike_rider", "người lái xe máy", "vru", (255, 152, 0),
       ["a person riding a motorbike", "a motorcyclist", "a scooter rider"],
       {"coco": "person", "kitti": "Cyclist", "nuscenes": "human.pedestrian.adult",
        "bdd100k": "rider"},
       min_area=64.0),

    _c(2, "bicycle", "xe đạp", "vehicle", (255, 235, 59),
       ["a bicycle", "a bike", "a pushbike"],
       {"coco": "bicycle", "kitti": "Cyclist", "nuscenes": "vehicle.bicycle",
        "bdd100k": "bike"}),

    _c(3, "cyclo", "xích lô", "vehicle", (205, 220, 57),
       ["a cyclo", "a pedicab", "a three wheeled bicycle taxi", "a rickshaw"],
       {"coco": "bicycle", "nuscenes": "vehicle.bicycle"}),

    _c(4, "xe_ba_gac", "xe ba gác", "vehicle", (139, 195, 74),
       ["a three wheeled cargo motorbike", "a motorized tricycle carrying goods",
        "a cargo trike"],
       {"coco": "motorcycle", "nuscenes": "vehicle.motorcycle"}),

    _c(5, "car", "ô tô con", "vehicle", (33, 150, 243),
       ["a car", "a sedan", "a hatchback", "an SUV"],
       {"coco": "car", "kitti": "Car", "nuscenes": "vehicle.car",
        "bdd100k": "car", "course4": "car"}),

    _c(6, "taxi", "taxi", "vehicle", (3, 169, 244),
       ["a taxi", "a taxi cab with a roof sign"],
       {"coco": "car", "kitti": "Car", "nuscenes": "vehicle.car",
        "bdd100k": "car", "course4": "car"}),

    _c(7, "van", "xe van", "vehicle", (0, 188, 212),
       ["a van", "a minivan", "a boxy delivery van"],
       {"coco": "car", "kitti": "Van", "nuscenes": "vehicle.car",
        "bdd100k": "car", "course4": "van"}),

    _c(8, "pickup", "xe bán tải", "vehicle", (0, 150, 136),
       ["a pickup truck", "a ute with an open cargo bed"],
       {"coco": "truck", "kitti": "Truck", "nuscenes": "vehicle.truck",
        "bdd100k": "truck", "course4": "truck"}),

    _c(9, "minibus", "xe khách nhỏ", "vehicle", (76, 175, 80),
       ["a minibus", "a small passenger bus", "a shuttle bus"],
       {"coco": "bus", "kitti": "Van", "nuscenes": "vehicle.bus.rigid",
        "bdd100k": "bus", "course4": "bus"}),

    _c(10, "bus", "xe buýt", "vehicle", (156, 39, 176),
        ["a bus", "a city bus", "a coach"],
        {"coco": "bus", "kitti": "Tram", "nuscenes": "vehicle.bus.rigid",
         "bdd100k": "bus", "course4": "bus"}),

    _c(11, "truck", "xe tải", "vehicle", (103, 58, 183),
        ["a truck", "a lorry", "a box truck", "a dump truck"],
        {"coco": "truck", "kitti": "Truck", "nuscenes": "vehicle.truck",
         "bdd100k": "truck", "course4": "truck"}),

    _c(12, "trailer_truck", "xe đầu kéo", "vehicle", (63, 81, 181),
        ["a semi truck with a trailer", "an articulated lorry", "a container truck"],
        {"coco": "truck", "kitti": "Truck", "nuscenes": "vehicle.trailer",
         "bdd100k": "truck", "course4": "truck"}),

    _c(13, "construction_vehicle", "xe công trình", "vehicle", (121, 85, 72),
        ["an excavator", "a construction vehicle", "a cement mixer truck", "a bulldozer"],
        {"coco": "truck", "nuscenes": "vehicle.construction", "bdd100k": "truck",
         "course4": "truck"}),

    _c(14, "pedestrian", "người đi bộ", "vru", (244, 67, 54),
        ["a pedestrian", "a person walking", "a person standing on the street"],
        {"coco": "person", "kitti": "Pedestrian", "nuscenes": "human.pedestrian.adult",
         "bdd100k": "person"},
        min_area=32.0),

    _c(15, "street_vendor_cart", "xe đẩy hàng rong", "vehicle", (255, 193, 7),
        ["a street vendor cart", "a food cart on the street", "a hand push cart"],
        {"coco": "", "nuscenes": "movable_object.pushable_pullable"}),

    _c(16, "animal", "động vật", "other", (121, 134, 203),
        ["a dog on the road", "a cow", "an animal on the street"],
        {"coco": "dog", "nuscenes": "animal"}),

    _c(17, "traffic_cone", "cọc tiêu", "static", (255, 112, 67),
        ["a traffic cone", "an orange road cone"],
        {"coco": "", "nuscenes": "movable_object.trafficcone"},
        min_area=9.0),

    _c(18, "barrier", "rào chắn", "static", (144, 164, 174),
        ["a road barrier", "a guard rail", "a construction barrier"],
        {"coco": "", "nuscenes": "movable_object.barrier"}),

    _c(19, "traffic_sign", "biển báo", "static", (0, 121, 107),
        ["a traffic sign", "a road sign"],
        {"coco": "stop sign", "bdd100k": "traffic sign"},
        min_area=9.0),

    _c(20, "traffic_light", "đèn giao thông", "static", (255, 241, 118),
        ["a traffic light", "a traffic signal"],
        {"coco": "traffic light", "bdd100k": "traffic light"},
        min_area=9.0),

    # Panoptic "stuff": amorphous regions labeled once per class per image,
    # never per instance - one road, one sky, but every car its own id. The
    # "coco" names are COCO-panoptic's, several merged into one class each.
    _c(21, "road", "mặt đường", "stuff", (128, 64, 128), ["a road"],
       {"coco": "road|railroad"}, min_area=64.0),
    _c(22, "sidewalk", "vỉa hè", "stuff", (244, 35, 232), ["a sidewalk"],
       {"coco": "pavement-merged|platform|playingfield"}, min_area=64.0),
    _c(23, "building", "nhà cửa", "stuff", (70, 70, 70), ["a building"],
       {"coco": "building-other-merged|house|roof|bridge|tent|wall-brick|wall-stone"
                "|wall-tile|wall-wood|wall-other-merged"}, min_area=64.0),
    _c(24, "sky", "bầu trời", "stuff", (70, 130, 180), ["the sky"],
       {"coco": "sky-other-merged"}, min_area=64.0),
    _c(25, "vegetation", "cây cối", "stuff", (107, 142, 35), ["trees", "grass"],
       {"coco": "tree-merged|grass-merged|flower"}, min_area=64.0),
    _c(26, "terrain", "đất, đồi núi", "stuff", (152, 251, 152), ["a hill", "bare ground"],
       {"coco": "mountain-merged|dirt-merged|sand|gravel|rock-merged|snow"}, min_area=64.0),
    _c(27, "fence", "hàng rào", "stuff", (190, 153, 153), ["a fence"],
       {"coco": "fence-merged"}, min_area=64.0),
    _c(28, "water", "mặt nước", "stuff", (0, 0, 230), ["water"],
       {"coco": "river|sea|water-other"}, min_area=64.0),
]


class Taxonomy:
    """An ordered, queryable set of ClassDefs with dataset mappings."""

    def __init__(self, classes: Sequence[ClassDef], name: str = "vn_traffic") -> None:
        self.name = name
        self.classes: list[ClassDef] = list(classes)
        self._by_name = {c.name: c for c in self.classes}
        self._by_id = {c.id: c for c in self.classes}
        if len(self._by_name) != len(self.classes):
            raise ValueError("duplicate class name in taxonomy")
        if len(self._by_id) != len(self.classes):
            raise ValueError("duplicate class id in taxonomy")

    # -- lookups ------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.classes)

    def __iter__(self) -> Iterable[ClassDef]:
        return iter(self.classes)

    def __contains__(self, key: str | int) -> bool:
        return key in self._by_name or key in self._by_id

    def __getitem__(self, key: str | int) -> ClassDef:
        if isinstance(key, str):
            try:
                return self._by_name[key]
            except KeyError:
                raise KeyError(f"no class named {key!r} in taxonomy {self.name!r}") from None
        try:
            return self._by_id[int(key)]
        except KeyError:
            raise KeyError(f"no class id {key} in taxonomy {self.name!r}") from None

    def get(self, key: str | int, default: ClassDef | None = None) -> ClassDef | None:
        try:
            return self[key]
        except KeyError:
            return default

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.classes]

    @property
    def vi_names(self) -> list[str]:
        return [c.vi or c.name for c in self.classes]

    def ids_in_group(self, group: str) -> list[int]:
        return [c.id for c in self.classes if c.group == group]

    def color_array(self) -> list[tuple[int, int, int]]:
        return [c.color for c in self.classes]

    # -- open-vocabulary support -------------------------------------------

    def prompt_list(self, classes: Sequence[str] | None = None) -> tuple[list[str], list[int]]:
        """Flatten prompts for an open-vocab detector.

        Returns (prompts, class_id_per_prompt) so a detection on prompt k maps
        straight back to a taxonomy class.
        """
        prompts: list[str] = []
        owners: list[int] = []
        pool = self.classes if classes is None else [self[n] for n in classes]
        for c in pool:
            for p in c.prompts:
                prompts.append(p)
                owners.append(c.id)
        return prompts, owners

    # -- dataset interop ----------------------------------------------------

    def mapping_to(self, dataset: str) -> dict[int, str]:
        """our class id -> their class name (empty string = no equivalent)."""
        return {c.id: c.maps.get(dataset, "") for c in self.classes}

    def mapping_from(self, dataset: str) -> dict[str, int]:
        """their class name -> our class id.

        Many-to-one is expected (COCO `car` covers our car/taxi/van). The first
        class listed wins, so ontology order encodes the default collapse.
        """
        out: dict[str, int] = {}
        for c in self.classes:
            # "a|b|c" maps several of their names onto this one class
            for other in c.maps.get(dataset, "").split("|"):
                if other and other not in out:
                    out[other] = c.id
        return out

    def remap_ids(self, class_ids, dataset: str, *, unmapped: int = -1):
        """Vectorized id remap through a dataset's name space."""
        import numpy as np

        to_name = self.mapping_to(dataset)
        # build a target taxonomy-like index over the foreign names
        foreign_names = sorted({n for n in to_name.values() if n})
        name_to_idx = {n: i for i, n in enumerate(foreign_names)}
        lut = np.full(max(self._by_id) + 1, unmapped, dtype=np.int32)
        for cid, n in to_name.items():
            lut[cid] = name_to_idx.get(n, unmapped)
        ids = np.asarray(class_ids)
        safe = np.clip(ids, 0, len(lut) - 1)
        out = np.where((ids >= 0) & (ids < len(lut)), lut[safe], unmapped)
        return out, foreign_names

    def collapse(self, target: Sequence[str], via: str | None = None) -> dict[int, int]:
        """Map this taxonomy onto a coarser one.

        `collapse(["car","truck","bus","van"], via="course4")` produces exactly
        the 4-class set from the Day-2 labeling guideline, so auto-labels can be
        graded against hand-drawn student annotations.
        """
        target_index = {n: i for i, n in enumerate(target)}
        out: dict[int, int] = {}
        for c in self.classes:
            key = c.maps.get(via, "") if via else c.name
            if key in target_index:
                out[c.id] = target_index[key]
        return out

    # -- serialization ------------------------------------------------------

    def to_yaml(self, path: str | Path) -> None:
        payload = {"name": self.name, "classes": [c.to_dict() for c in self.classes]}
        Path(path).write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> Taxonomy:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        classes = [
            ClassDef(
                id=c["id"],
                name=c["name"],
                vi=c.get("vi", ""),
                group=c.get("group", "other"),
                prompts=c.get("prompts", []),
                color=tuple(c.get("color", (200, 200, 200))),
                size_prior=tuple(c["size_prior"]) if c.get("size_prior") else None,
                min_area=c.get("min_area", 16.0),
                rider_class=c.get("rider_class"),
                maps=c.get("maps", {}),
                frequency=float(c.get("frequency", 1.0)),
            )
            for c in data["classes"]
        ]
        return cls(classes, name=data.get("name", "custom"))

    def subset(self, names: Sequence[str], *, reindex: bool = True) -> Taxonomy:
        """A smaller taxonomy, optionally renumbered from 0."""
        picked = [self[n] for n in names]
        if not reindex:
            return Taxonomy(picked, name=f"{self.name}_subset")
        out = []
        for i, c in enumerate(picked):
            out.append(
                ClassDef(
                    id=i, name=c.name, vi=c.vi, group=c.group, prompts=list(c.prompts),
                    color=c.color, size_prior=c.size_prior, min_area=c.min_area,
                    rider_class=c.rider_class, maps=dict(c.maps), frequency=c.frequency,
                )
            )
        return Taxonomy(out, name=f"{self.name}_subset")


def default_taxonomy() -> Taxonomy:
    return Taxonomy(VN_TRAFFIC_CLASSES, name="vn_traffic")


def course4_taxonomy() -> Taxonomy:
    """The fixed 4-class set from the Day-2 guideline: 0 car, 1 truck, 2 bus, 3 van."""
    spec = [("car", "ô tô con"), ("truck", "xe tải"), ("bus", "xe buýt"), ("van", "xe van")]
    base = default_taxonomy()
    out = []
    for i, (name, vi) in enumerate(spec):
        src = base[name]
        out.append(
            ClassDef(
                id=i, name=name, vi=vi, group="vehicle", prompts=list(src.prompts),
                color=src.color, size_prior=src.size_prior, min_area=src.min_area,
                maps={"course4": name, "coco": src.maps.get("coco", "")},
                frequency=src.frequency,
            )
        )
    return Taxonomy(out, name="course4")


def calibrate_size_priors(
    tax: Taxonomy, tables, *, min_count: int = 20
) -> tuple[Taxonomy, list[tuple[str, int, tuple | None, tuple]]]:
    """A copy of `tax` whose size priors are the median sizes of labeled boxes.

    The priors drive both the size classifier and the completion of partly
    seen boxes, so a prior that is 20 cm short on every car makes every car
    box 20 cm short. Fleets differ: Vietnamese cars run smaller than
    Singapore's, a construction site's trucks bigger than a city's. Human 3D
    labels (ground truth, or a reviewed CVAT task pulled back) say what the
    fleet actually is. Classes with fewer than `min_count` labeled boxes keep
    their prior. Length is stored as the longer footprint side, the trafiq
    convention, whatever the source's heading convention.

    Returns (taxonomy, [(class, n, old prior, new prior)]).
    """
    import dataclasses

    import numpy as np

    dims: dict[int, list] = {}
    for t in tables:
        ok = ~np.isnan(t.box3d[:, 0])
        for cid, d in zip(t.class_id[ok], t.box3d[ok, 3:6]):
            dims.setdefault(int(cid), []).append(d)
    classes, report = [], []
    for c in tax:
        rows = np.asarray(dims.get(c.id, []), dtype=np.float64).reshape(-1, 3)
        if len(rows) >= min_count:
            footprint = np.sort(rows[:, :2], axis=1)[:, ::-1]  # longer side first
            med = np.median(np.c_[footprint, rows[:, 2]], axis=0)
            new = tuple(round(float(v), 2) for v in med)
            report.append((c.name, len(rows), c.size_prior, new))
            c = dataclasses.replace(c, size_prior=new)
        classes.append(c)
    return Taxonomy(classes, name=f"{tax.name}_calibrated"), report


def load_taxonomy(spec: str | Path | None) -> Taxonomy:
    """Resolve a taxonomy from a name or a YAML path."""
    if spec is None or spec == "vn_traffic":
        return default_taxonomy()
    if spec == "course4":
        return course4_taxonomy()
    p = Path(spec)
    if p.exists():
        return Taxonomy.from_yaml(p)
    raise FileNotFoundError(f"taxonomy {spec!r} is not a builtin name or an existing file")
