import numpy as np
import pytest

from trafiq.core import geometry as G
from trafiq.core import rle as R
from trafiq.core.types import (
    FLAG_HAS_MASK,
    FLAG_NEEDS_REVIEW,
    FLAG_OCCLUDED,
    Calibration,
    InstanceTable,
    flags_to_names,
    names_to_flags,
)

# --------------------------------------------------------------------------
# InstanceTable
# --------------------------------------------------------------------------


def test_table_append_and_grow():
    t = InstanceTable()
    for i in range(50):
        t.append(frame_idx=i // 5, class_id=i % 4, box=[i, i, i + 10, i + 20], score=0.5)
    assert len(t) == 50
    assert t.box.shape == (50, 4)
    assert t.class_id.dtype == np.int16
    assert t.box[7].tolist() == [7, 7, 17, 27]


def test_table_bulk_extend_matches_append():
    a = InstanceTable()
    boxes = np.random.rand(1000, 4).astype(np.float32) * 100
    boxes[:, 2:] += boxes[:, :2]
    cls = np.random.randint(0, 5, 1000)
    a.extend_arrays(frame_idx=3, class_id=cls, box=boxes, score=0.9)
    assert len(a) == 1000
    assert np.all(a.frame_idx == 3)
    assert np.allclose(a.box, boxes)
    assert np.all(a.score == np.float32(0.9))


def test_table_take_and_where():
    t = InstanceTable()
    for i in range(10):
        t.append(frame_idx=i, class_id=i % 3, box=[0, 0, 1, 1], score=i / 10)
    hi = t.where(t.score > 0.5)
    assert len(hi) == 4
    assert hi.frame_idx.tolist() == [6, 7, 8, 9]


def test_frame_slices_groups_correctly():
    t = InstanceTable()
    order = [2, 0, 1, 2, 0, 0]
    for i, f in enumerate(order):
        t.append(frame_idx=f, class_id=0, box=[i, i, i + 1, i + 1])
    groups = t.frame_slices()
    assert set(groups) == {0, 1, 2}
    assert sorted(groups[0].tolist()) == [1, 4, 5]
    assert sorted(groups[2].tolist()) == [0, 3]


def test_flags_roundtrip():
    bits = names_to_flags(["occluded", "needs_review"])
    assert bits == FLAG_OCCLUDED | FLAG_NEEDS_REVIEW
    assert set(flags_to_names(bits)) == {"occluded", "needs_review"}
    with pytest.raises(KeyError):
        names_to_flags(["nope"])


def test_mask_sets_flag():
    t = InstanceTable()
    row = t.append(frame_idx=0, class_id=1, box=[0, 0, 4, 4])
    assert not t.has_flag(FLAG_HAS_MASK)[row]
    t.set_mask(row, R.encode(np.ones((4, 4), bool)))
    assert t.has_flag(FLAG_HAS_MASK)[row]
    t.set_mask(row, None)
    assert not t.has_flag(FLAG_HAS_MASK)[row]


def test_table_npz_roundtrip(tmp_path):
    t = InstanceTable()
    t.append(frame_idx=1, class_id=2, box=[1, 2, 3, 4], score=0.7, track_id=9)
    t.append(frame_idx=1, class_id=0, box=[5, 6, 7, 8], box3d=[1, 2, 0, 4, 2, 1.5, 0.3])
    t.meta["dataset"] = "demo"
    p = tmp_path / "t.npz"
    t.to_npz(p)
    b = InstanceTable.from_npz(p)
    assert len(b) == 2
    assert b.meta["dataset"] == "demo"
    assert np.allclose(b.box[0], [1, 2, 3, 4])
    assert np.allclose(b.box3d[1], [1, 2, 0, 4, 2, 1.5, 0.3], atol=1e-5)
    assert np.isnan(b.box3d[0][0])


def test_concat():
    a, b = InstanceTable(), InstanceTable()
    a.append(frame_idx=0, class_id=0, box=[0, 0, 1, 1])
    b.append(frame_idx=1, class_id=1, box=[2, 2, 3, 3])
    c = a.concat(b)
    assert len(c) == 2 and c.class_id.tolist() == [0, 1]
    assert len(c.masks) == 2


# --------------------------------------------------------------------------
# Geometry 2D
# --------------------------------------------------------------------------


def test_box_iou_identity_and_disjoint():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    assert G.box_iou(a, a)[0, 0] == pytest.approx(1.0)
    b = np.array([[20, 20, 30, 30]], dtype=np.float32)
    assert G.box_iou(a, b)[0, 0] == pytest.approx(0.0)


def test_box_iou_half_overlap():
    a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    b = np.array([[5, 0, 15, 10]], dtype=np.float32)
    # inter=50, union=150
    assert G.box_iou(a, b)[0, 0] == pytest.approx(50 / 150)


def test_giou_penalizes_distance():
    a = np.array([[0, 0, 10, 10]], np.float32)
    near = np.array([[11, 0, 21, 10]], np.float32)
    far = np.array([[100, 0, 110, 10]], np.float32)
    assert G.giou(a, near)[0, 0] > G.giou(a, far)[0, 0]


def test_nms_removes_duplicates():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    keep = G.nms(boxes, scores, 0.5)
    assert keep.tolist() == [0, 2]


def test_batched_nms_keeps_different_classes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], np.float32)
    scores = np.array([0.9, 0.8], np.float32)
    assert len(G.batched_nms(boxes, scores, np.array([0, 0]), 0.5)) == 1
    assert len(G.batched_nms(boxes, scores, np.array([0, 1]), 0.5)) == 2


def test_soft_nms_decays_instead_of_deleting():
    boxes = np.array([[0, 0, 10, 10], [2, 2, 12, 12]], np.float32)
    scores = np.array([0.9, 0.85], np.float32)
    keep, new_scores = G.soft_nms(boxes, scores, iou_thr=0.1)
    assert len(keep) == 2
    assert new_scores[1] < 0.85


def test_wbf_averages_agreeing_boxes():
    boxes = np.array([[0, 0, 10, 10], [2, 0, 12, 10]], np.float32)
    scores = np.array([0.8, 0.8], np.float32)
    cls = np.array([0, 0])
    src = np.array([0, 1])
    fb, fs, fc, agree = G.weighted_box_fusion(boxes, scores, cls, src, iou_thr=0.5, n_sources=2)
    assert len(fb) == 1
    assert fb[0][0] == pytest.approx(1.0, abs=0.01)
    assert agree[0] == 2
    assert fs[0] == pytest.approx(0.8, abs=0.01)


def test_wbf_downweights_lone_voter():
    boxes = np.array([[0, 0, 10, 10]], np.float32)
    _, fs, _, agree = G.weighted_box_fusion(
        boxes, np.array([0.9], np.float32), np.array([0]), np.array([0]), n_sources=3
    )
    assert agree[0] == 1
    assert fs[0] == pytest.approx(0.9 / 3, abs=1e-5)


def test_touches_border():
    b = np.array([[0, 5, 20, 40], [100, 100, 200, 200]], np.float32)
    flags = G.touches_border(b, 640, 480)
    assert flags.tolist() == [True, False]


# --------------------------------------------------------------------------
# Geometry 3D
# --------------------------------------------------------------------------


def test_box3d_corners_axis_aligned():
    b = np.array([[0, 0, 0, 2, 4, 1.5, 0.0]])
    c = G.box3d_corners(b)[0]
    assert c.shape == (8, 3)
    assert c[:, 0].min() == pytest.approx(-1.0)
    assert c[:, 0].max() == pytest.approx(1.0)
    assert c[:, 1].min() == pytest.approx(-2.0)
    assert c[:, 2].min() == pytest.approx(0.0)
    assert c[:, 2].max() == pytest.approx(1.5)


def test_box3d_corners_rotated_90():
    b = np.array([[0, 0, 0, 2, 4, 1.0, np.pi / 2]])
    c = G.box3d_corners(b)[0]
    assert c[:, 0].max() == pytest.approx(2.0)
    assert c[:, 1].max() == pytest.approx(1.0)


def test_bev_iou_identity():
    b = np.array([[1, 2, 0, 4, 2, 1.5, 0.4]])
    assert G.bev_iou(b, b)[0, 0] == pytest.approx(1.0, abs=1e-4)


def test_bev_iou_disjoint():
    a = np.array([[0, 0, 0, 2, 2, 1, 0.0]])
    b = np.array([[50, 50, 0, 2, 2, 1, 0.0]])
    assert G.bev_iou(a, b)[0, 0] == pytest.approx(0.0)


def test_bev_iou_half():
    a = np.array([[0.0, 0, 0, 4, 4, 1, 0.0]])
    b = np.array([[2.0, 0, 0, 4, 4, 1, 0.0]])
    assert G.bev_iou(a, b)[0, 0] == pytest.approx(8 / 24, abs=1e-3)


def test_bev_iou_rotated_and_contained():
    # a unit square turned 45 degrees inside a 2x2 square: the octagon of overlap
    # has area 4(sqrt(2) - 1)
    a = np.array([[0.0, 0, 0, 2, 2, 1, 0.0]])
    b = np.array([[0.0, 0, 0, 2, 2, 1, np.pi / 4]])
    inter = 4 * (np.sqrt(2) - 1) * 2  # scaled to the 2x2 squares
    assert G.bev_iou(a, b)[0, 0] == pytest.approx(inter / (8 - inter), abs=1e-6)
    small = np.array([[0.3, -0.2, 0, 0.5, 0.4, 1, 1.1]])
    assert G.bev_iou(a, small)[0, 0] == pytest.approx(0.2 / 4, abs=1e-6)


def test_bev_iou_matrix_matches_pairwise():
    rng = np.random.default_rng(3)
    a = np.c_[rng.uniform(-3, 3, (30, 2)), np.zeros(30), rng.uniform(0.5, 5, (30, 2)),
              np.ones(30), rng.uniform(-np.pi, np.pi, 30)]
    full = G.bev_iou(a, a)
    for i in range(0, 30, 7):
        for j in range(0, 30, 5):
            assert full[i, j] == pytest.approx(G.bev_iou(a[i], a[j])[0, 0], abs=1e-6)
    assert np.allclose(full, full.T, atol=1e-6)
    assert np.allclose(np.diag(full), 1.0, atol=1e-6)


def test_box3d_iou_respects_height():
    a = np.array([[0.0, 0, 0, 4, 4, 2, 0.0]])
    b = np.array([[0.0, 0, 5, 4, 4, 2, 0.0]])  # stacked above, no overlap
    assert G.box3d_iou(a, b)[0, 0] == pytest.approx(0.0)
    assert G.box3d_iou(a, a)[0, 0] == pytest.approx(1.0, abs=1e-4)


def test_nms3d():
    boxes = np.array(
        [[0, 0, 0, 4, 2, 1.5, 0], [0.2, 0.1, 0, 4, 2, 1.5, 0], [20, 0, 0, 4, 2, 1.5, 0]]
    )
    keep = G.nms3d(boxes, np.array([0.9, 0.8, 0.7]), 0.25)
    assert sorted(keep.tolist()) == [0, 2]


def test_projection_roundtrip():
    calib = Calibration.pinhole(640, 480, fov_deg=90)
    # a point straight ahead in camera coords maps to the principal point
    pts = np.array([[0.0, 0.0, 10.0]])
    uv, depth = G.project_points(pts, calib.P)
    assert depth[0] == pytest.approx(10.0)
    assert uv[0, 0] == pytest.approx(320.0)
    assert uv[0, 1] == pytest.approx(240.0)


def test_project_box3d_to_box2d():
    calib = Calibration.pinhole(640, 480, fov_deg=90)
    b = np.array([[0.0, -1.0, 8.0, 2.0, 2.0, 1.8, 0.0]])
    boxes, valid = G.project_box3d_to_box2d(b, calib.P, 640, 480)
    assert valid[0]
    assert boxes[0, 2] > boxes[0, 0] and boxes[0, 3] > boxes[0, 1]


def test_wrap_angle():
    assert G.wrap_angle(3 * np.pi) == pytest.approx(-np.pi, abs=1e-9)
    assert G.wrap_angle(0.5) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# RLE
# --------------------------------------------------------------------------


def test_rle_roundtrip_random():
    rng = np.random.default_rng(0)
    m = rng.random((37, 53)) > 0.6
    r = R.encode(m)
    assert np.array_equal(R.decode(r), m)


def test_rle_roundtrip_all_true_and_all_false():
    for val in (True, False):
        m = np.full((8, 9), val)
        assert np.array_equal(R.decode(R.encode(m)), m)


def test_rle_area_matches_decode():
    rng = np.random.default_rng(1)
    m = rng.random((40, 40)) > 0.7
    r = R.encode(m)
    assert R.area(r) == int(m.sum())


def test_rle_bbox():
    m = np.zeros((20, 30), bool)
    m[5:10, 7:12] = True
    assert R.bbox(R.encode(m)).tolist() == [7, 5, 12, 10]


def test_mask_iou():
    a = np.zeros((20, 20), bool)
    a[0:10, :] = True
    b = np.zeros((20, 20), bool)
    b[5:15, :] = True
    assert R.mask_iou(R.encode(a), R.encode(b)) == pytest.approx(5 / 15)


def test_mask_iou_matrix_matches_pairwise():
    rng = np.random.default_rng(3)
    ms = [R.encode(rng.random((16, 16)) > 0.5) for _ in range(4)]
    mat = R.mask_iou_matrix(ms[:2], ms[2:])
    for i in range(2):
        for j in range(2):
            assert mat[i, j] == pytest.approx(R.mask_iou(ms[i], ms[2 + j]), abs=1e-6)


def test_largest_component_drops_speckle():
    m = np.zeros((30, 30), bool)
    m[2:20, 2:20] = True   # big blob
    m[27, 27] = True       # speckle
    out = R.decode(R.largest_component(R.encode(m)))
    assert out.sum() == 18 * 18
    assert not out[27, 27]


def test_crop_to_box():
    m = np.ones((20, 20), bool)
    out = R.decode(R.crop_to_box(R.encode(m), np.array([5, 5, 10, 10])))
    assert out.sum() == 25


def test_coco_string_roundtrip():
    rng = np.random.default_rng(7)
    m = rng.random((24, 31)) > 0.55
    r = R.encode(m)
    s = R.to_coco(r)
    assert isinstance(s["counts"], str)
    back = R.from_coco(s)
    assert back["counts"] == r["counts"]
    assert np.array_equal(R.decode(back), m)


def test_polygon_roundtrip_approximates_mask():
    m = np.zeros((60, 60), bool)
    m[10:40, 15:45] = True
    polys = R.to_polygons(R.encode(m), epsilon=0.5)
    assert len(polys) >= 1
    back = R.decode(R.from_polygons(polys, 60, 60))
    inter = (back & m).sum()
    union = (back | m).sum()
    assert inter / union > 0.85


def test_merge_masks():
    a = np.zeros((10, 10), bool)
    a[0:5] = True
    b = np.zeros((10, 10), bool)
    b[5:] = True
    merged = R.merge([R.encode(a), R.encode(b)])
    assert R.area(merged) == 100


# --------------------------------------------------------------------------
# Regressions
# --------------------------------------------------------------------------


def test_empty_table_supports_column_access():
    """An empty table must answer column queries, not raise KeyError.

    Regression: zero capacity used to skip allocation entirely, so concat onto
    a fresh accumulator table blew up mid-run.
    """
    t = InstanceTable()
    assert len(t) == 0
    assert t.box.shape == (0, 4)
    assert t.frame_idx.shape == (0,)
    assert t.frame_slices() == {}


def test_concat_onto_empty_table():
    acc = InstanceTable()
    other = InstanceTable()
    other.append(frame_idx=0, class_id=1, box=[0, 0, 2, 2])
    out = acc.concat(other)
    assert len(out) == 1 and out.class_id[0] == 1


def test_concat_many_with_empty_parts():
    a = InstanceTable()
    b = InstanceTable()
    b.append(frame_idx=1, class_id=0, box=[1, 1, 2, 2])
    out = InstanceTable.concat_many([a, b, InstanceTable()])
    assert len(out) == 1


def test_empty_table_npz_roundtrip(tmp_path):
    t = InstanceTable()
    p = tmp_path / "e.npz"
    t.to_npz(p)
    assert len(InstanceTable.from_npz(p)) == 0
