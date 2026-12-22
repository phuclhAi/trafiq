"""CVAT push/pull payloads, checked without a server."""

import io
import zipfile

import numpy as np
import pytest

from trafiq.core.types import InstanceTable
from trafiq.export.cvat_api import (
    build_archive,
    build_payload,
    cuboid_points,
    label_specs,
    review_marks,
)
from trafiq.taxonomy import default_taxonomy


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from trafiq.io.dataset import Dataset
    from trafiq.io.synthetic import SceneConfig, SyntheticScene

    root = tmp_path_factory.mktemp("cvat_ds")
    SyntheticScene(SceneConfig(n_frames=2, n_vehicles=6, seed=3)).write(root)
    return Dataset.from_directory(root)


def _table():
    t = InstanceTable()
    # one track over frames 0-2, one untracked box on frame 1
    for f in range(3):
        t.append(frame_idx=f, class_id=0, box=[10 + f, 20, 50 + f, 80], score=0.9,
                 track_id=7, box3d=[5.0 + f, 1.0, -1.8, 1.9, 0.7, 1.3, 0.1], uncertainty=0.1 * f)
    t.append(frame_idx=1, class_id=5, box=[100, 100, 200, 160], score=0.8,
             box3d=[12.0, -3.0, -1.8, 4.4, 1.8, 1.5, 0.0], uncertainty=0.95)
    return t


def test_cuboid_points_use_the_centre_and_cvat_layout():
    p = cuboid_points(np.array([1.0, 2.0, -1.8, 4.0, 2.0, 1.5, 0.3]))
    assert len(p) == 16
    assert p[:3] == pytest.approx([1.0, 2.0, -1.8 + 0.75])
    assert p[3:6] == pytest.approx([0.0, 0.0, 0.3])
    assert p[6:9] == pytest.approx([4.0, 2.0, 1.5])
    assert p[9:] == [0.0] * 7


def test_review_marks_flag_the_most_uncertain_fraction():
    score, flag = review_marks(np.array([0.1, 0.9, 0.5, 0.2, np.nan]), 0.4)
    assert score.tolist() == [10, 90, 50, 20, 100]
    assert flag.tolist() == [False, True, False, False, True]


def test_label_specs_cover_the_taxonomy_with_review_attributes():
    tax = default_taxonomy()
    specs = label_specs(tax)
    assert [s["name"] for s in specs] == tax.names
    assert {a["name"] for a in specs[0]["attributes"]} == {"review_score", "needs_review"}


def test_2d_payload_turns_track_ids_into_closed_cvat_tracks():
    t = _table()
    label_ids = {0: 100, 5: 105}
    attr_ids = {100: {"review_score": 1, "needs_review": 2}, 105: {"review_score": 3, "needs_review": 4}}
    pay = build_payload(t, np.array([0, 1, 2, 1]), label_ids, attr_ids, n_frames=5, kind="2d",
                        review_fraction=0.25)
    assert len(pay["tracks"]) == 1 and len(pay["shapes"]) == 1
    trk = pay["tracks"][0]
    assert trk["label_id"] == 100
    assert [s["frame"] for s in trk["shapes"]] == [0, 1, 2, 3]
    assert trk["shapes"][-1]["outside"] and not any(s["outside"] for s in trk["shapes"][:-1])
    box = pay["shapes"][0]
    assert box["type"] == "rectangle" and box["points"] == [100, 100, 200, 160]
    # the 0.95-uncertainty box is the flagged quarter
    assert {"spec_id": 4, "value": "true"} in box["attributes"]
    assert {"spec_id": 3, "value": "95"} in box["attributes"]


def test_gaps_in_a_track_are_hidden_not_interpolated():
    t = _table()
    # frames 0, 3, 4: CVAT must not invent boxes on frames 1-2
    pay = build_payload(t, np.array([0, 3, 4, -1]), {0: 1, 5: 2}, {}, n_frames=6, kind="2d")
    shapes = pay["tracks"][0]["shapes"]
    assert [(s["frame"], s["outside"]) for s in shapes] == [
        (0, False), (1, True), (3, False), (4, False), (5, True)
    ]


def test_track_reaching_the_last_frame_gets_no_outside_keyframe():
    t = _table()
    pay = build_payload(t, np.array([0, 1, 2, 1]), {0: 1, 5: 2}, {}, n_frames=3, kind="2d")
    assert not pay["tracks"][0]["shapes"][-1]["outside"]


def test_3d_payload_is_one_cuboid_per_instance():
    t = _table()
    pay = build_payload(t, np.array([0, 1, 2, -1]), {0: 1, 5: 2}, {}, n_frames=3, kind="3d")
    assert pay["tracks"] == []
    assert len(pay["shapes"]) == 3  # the row mapped to -1 is skipped
    assert all(s["type"] == "cuboid" and len(s["points"]) == 16 for s in pay["shapes"])


def test_archive_layouts(dataset):
    blob, stems = build_archive(dataset, "2d")
    names = zipfile.ZipFile(io.BytesIO(blob)).namelist()
    assert sorted(names) == sorted(f"{s}.jpg" for s in stems)
    blob3, stems3 = build_archive(dataset, "3d")
    names3 = zipfile.ZipFile(io.BytesIO(blob3)).namelist()
    assert {f"velodyne_points/data/{s}.bin" for s in stems3} <= set(names3)
    assert {f"IMAGE_00/data/{s}.jpg" for s in stems3} <= set(names3)


def test_cvat_mask_points_match_cvats_decoder():
    from trafiq.core import rle
    from trafiq.export.cvat_api import cvat_mask_points

    m = np.zeros((6, 8), bool)
    m[1, 2:5] = True
    m[3, 4] = True
    pts = cvat_mask_points(rle.encode(m))
    left, top, right, bottom = (int(v) for v in pts[-4:])
    assert (left, top, right, bottom) == (2, 1, 4, 3)
    runs = [int(v) for v in pts[:-4]]
    flat = np.concatenate([np.full(n, i % 2) for i, n in enumerate(runs)]).astype(bool)
    assert (flat.reshape(3, 3) == m[1:4, 2:5]).all()


def test_2d_payload_writes_instance_masks_and_one_region_per_stuff_class():
    from trafiq.core import rle

    t = _table()
    m = np.zeros((200, 300), bool)
    m[100:160, 100:200] = True
    t.set_mask(3, rle.encode(m))
    stuff = InstanceTable()
    road = np.zeros((200, 300), bool)
    road[150:] = True
    ROAD = default_taxonomy()["road"].id
    stuff.append(frame_idx=1, class_id=ROAD, box=[0, 150, 300, 200], mask=rle.encode(road))
    label_ids = {0: 100, 5: 105, ROAD: 121}
    pay = build_payload(t, np.array([0, 1, 2, 1]), label_ids, {}, n_frames=3, kind="2d",
                        shape="auto", stuff=stuff, stuff_frames=np.array([1]))
    kinds = sorted((s["type"], s["label_id"]) for s in pay["shapes"])
    assert kinds == [("mask", 105), ("mask", 121)]
    road_shape = next(s for s in pay["shapes"] if s["label_id"] == 121)
    assert road_shape["z_order"] < next(s for s in pay["shapes"] if s["label_id"] == 105)["z_order"]
    assert len(pay["tracks"]) == 1  # the maskless track stays a box track


def test_class_map_subsets_renames_merges_and_expands_groups():
    from trafiq.export.cvat_api import parse_class_map

    tax = default_taxonomy()
    cm = parse_class_map("car,taxi=car,motorbike=xe_may,@stuff", tax)
    assert cm[tax["car"].id] == "car" and cm[tax["taxi"].id] == "car"
    assert cm[tax["motorbike"].id] == "xe_may"
    assert cm[tax["road"].id] == "road" and cm[tax["sky"].id] == "sky"
    assert tax["truck"].id not in cm
    assert parse_class_map(None, tax) is None
    with pytest.raises(ValueError, match="unknown class"):
        parse_class_map("spaceship", tax)
    with pytest.raises(ValueError, match="unknown class group"):
        parse_class_map("@boats", tax)


def test_label_specs_follow_the_class_map_and_shape():
    from trafiq.export.cvat_api import label_specs, parse_class_map

    tax = default_taxonomy()
    specs = label_specs(tax, parse_class_map("car,taxi=car,motorbike=xe_may", tax), "box")
    assert [s["name"] for s in specs] == ["xe_may", "car"] or [s["name"] for s in specs] == ["car", "xe_may"]
    assert {s["type"] for s in specs} == {"rectangle"}
    assert {s["type"] for s in label_specs(tax, None, "mask")} == {"mask"}
    # a box task does not offer stuff labels it can never fill
    assert "road" not in {s["name"] for s in label_specs(tax, None, "box")}


def _mask(h, w, *rects):
    from trafiq.core import rle

    m = np.zeros((h, w), bool)
    for y0, y1, x0, x1 in rects:
        m[y0:y1, x0:x1] = True
    return rle.encode(m)


def test_shape_modes():
    t = InstanceTable()
    t.append(frame_idx=0, class_id=0, box=[10, 10, 40, 40], score=0.9,
             mask=_mask(100, 100, (10, 40, 10, 40)))
    # one object seen in two parts (a person behind a pole)
    t.append(frame_idx=0, class_id=0, box=[50, 10, 90, 60], score=0.8,
             mask=_mask(100, 100, (10, 60, 50, 65), (10, 60, 75, 90)))
    t.append(frame_idx=0, class_id=0, box=[5, 70, 25, 95], score=0.5)   # no mask
    fr, ids = np.zeros(3, np.int64), {0: 7}

    def run(shape):
        return build_payload(t, fr, ids, {}, n_frames=1, kind="2d", shape=shape, use_tracks=False)

    assert sorted(s["type"] for s in run("box")["shapes"]) == ["rectangle"] * 3
    assert sorted(s["type"] for s in run("mask")["shapes"]) == ["mask", "mask"]
    assert sorted(s["type"] for s in run("auto")["shapes"]) == ["mask", "mask", "rectangle"]
    poly = run("polygon")["shapes"]
    assert [s["type"] for s in poly] == ["polygon"] * 3
    groups = [s["group"] for s in poly]
    assert groups.count(0) == 1 and len({g for g in groups if g}) == 1  # two parts, one object
