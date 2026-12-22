"""End-to-end tests over the synthetic dataset, plus format roundtrips."""

from __future__ import annotations

import numpy as np
import pytest

from trafiq.core.types import FLAG_OCCLUDED, Frame, InstanceTable
from trafiq.io.synthetic import SceneConfig, SyntheticScene
from trafiq.taxonomy import course4_taxonomy, default_taxonomy


@pytest.fixture(scope="module")
def scene():
    return SyntheticScene(SceneConfig(n_frames=3, n_vehicles=18, seed=42))


@pytest.fixture(scope="module")
def rendered(scene):
    img, gt, pts = scene.render_frame(0)
    return img, gt, pts, scene.calibration()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    from trafiq.io.dataset import Dataset

    root = tmp_path_factory.mktemp("ds")
    SyntheticScene(SceneConfig(n_frames=3, n_vehicles=16, seed=7)).write(root)
    return Dataset.from_directory(root)


# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------


def test_scene_produces_consistent_modalities(rendered):
    img, gt, pts, calib = rendered
    assert img.shape == (540, 960, 3)
    assert img.dtype == np.uint8
    assert len(gt) > 0
    assert pts.shape[1] == 4
    assert all(m is not None for m in gt.masks)
    assert not np.isnan(gt.box3d[:, 0]).any()


def test_lidar_and_boxes_share_a_frame(rendered):
    """Ground returns must sit at z~0, the same plane the 3D boxes rest on.

    Regression: points were emitted in the sensor frame (origin 1.8 m up) while
    labels used the road frame, so every downstream 3D metric was off by the
    sensor height.
    """
    _, gt, pts, _ = rendered
    ground = pts[pts[:, 3] < 0.4]
    assert abs(np.median(ground[:, 2])) < 0.25
    assert np.all(np.abs(gt.box3d[:, 2]) < 0.01)


def test_projected_3d_matches_2d_box(rendered):
    from trafiq.core.geometry import box_iou, project_box3d_to_box2d

    _, gt, _, calib = rendered
    proj, valid = project_box3d_to_box2d(gt.box3d.astype(np.float64), calib.P, 960, 540)
    # unoccluded instances should project close to their rendered 2D box
    clear = ~gt.has_flag(FLAG_OCCLUDED) & valid
    if clear.sum() == 0:
        pytest.skip("no unoccluded instances in this scene")
    ious = np.array([box_iou(proj[i : i + 1], gt.box[i : i + 1])[0, 0]
                     for i in np.flatnonzero(clear)])
    assert np.median(ious) > 0.7


def test_occlusion_flag_is_earned(rendered):
    """An occluded instance must have lost pixels to something in front."""
    _, gt, _, _ = rendered
    from trafiq.core import rle

    occ = np.flatnonzero(gt.has_flag(FLAG_OCCLUDED))
    if len(occ) == 0:
        pytest.skip("no occlusion in this scene")
    for r in occ[:5]:
        box = gt.box[r]
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        assert rle.area(gt.masks[r]) <= box_area + 1


def test_scene_is_deterministic():
    a = SyntheticScene(SceneConfig(n_frames=1, n_vehicles=12, seed=3)).render_frame(0)
    b = SyntheticScene(SceneConfig(n_frames=1, n_vehicles=12, seed=3)).render_frame(0)
    assert np.array_equal(a[0], b[0])
    assert np.allclose(a[1].box, b[1].box)


# ---------------------------------------------------------------------------
# Dataset and IO
# ---------------------------------------------------------------------------


def test_dataset_roundtrip(dataset):
    assert len(dataset) == 3
    assert dataset.ground_truth is not None
    f = dataset[0]
    assert dataset.load_image(f).shape[:2] == (f.height, f.width)
    assert dataset.load_points(f).shape[1] == 4


def test_prefetch_preserves_order(dataset):
    got = [ctx.frame.index for ctx in dataset.contexts(num_workers=4)]
    assert got == [f.index for f in dataset]


def test_shards_roundtrip(dataset, tmp_path):
    from trafiq.io.dataset import Dataset

    paths = dataset.pack_shards(tmp_path / "shards")
    assert paths
    sharded = Dataset(list(dataset), root=dataset.root, shards=dataset.shards)
    for f in sharded:
        direct = Dataset(list(dataset), root=dataset.root).load_image(f)
        assert np.array_equal(sharded.load_image(f), direct)
        assert np.allclose(sharded.load_points(f), dataset.load_points(f))


def test_shard_rejects_truncated_file(tmp_path):
    from trafiq.io.shards import ShardReader, ShardWriter

    with ShardWriter(tmp_path) as w:
        w.write("a", b"hello")
        path = w.paths[0]
    data = path.read_bytes()
    path.write_bytes(data[:-4])
    with pytest.raises(ValueError, match="magic"):
        ShardReader(path)


def test_point_formats_roundtrip(tmp_path):
    from trafiq.io.readers import read_points, write_points_bin

    pts = np.random.rand(500, 4).astype(np.float32)
    p = tmp_path / "p.bin"
    write_points_bin(p, pts)
    assert np.allclose(read_points(p), pts)
    np.save(tmp_path / "p.npy", pts)
    assert np.allclose(read_points(tmp_path / "p.npy"), pts)


# ---------------------------------------------------------------------------
# 3D labeling
# ---------------------------------------------------------------------------


def test_ground_removal_splits_the_cloud(rendered):
    from trafiq.labeling.pointcloud import remove_ground

    _, _, pts, _ = rendered
    nonground, ground = remove_ground(pts, method="grid")
    assert nonground.sum() > 0
    assert ground.sum() > nonground.sum()  # a road scene is mostly road
    assert np.median(pts[ground, 2]) < np.median(pts[nonground, 2])


def test_ground_height_is_returned(rendered):
    from trafiq.labeling.pointcloud import remove_ground

    _, _, pts, _ = rendered
    ng, g, height = remove_ground(pts, method="grid", return_height=True)
    assert height.shape == (len(pts),)
    assert abs(np.median(height)) < 0.3


def test_spherical_clustering_keeps_a_vehicle_whole(rendered):
    """Cartesian voxels shatter distant vehicles into per-beam slices."""
    from trafiq.core.geometry import points_in_box3d
    from trafiq.labeling.pointcloud import cluster_spherical, remove_ground

    _, gt, pts, _ = rendered
    ng, _ = remove_ground(pts, method="grid")
    obstacle = pts[ng]
    labels = cluster_spherical(obstacle)
    # the biggest ground-truth object should map to a small number of clusters
    sizes = [(i, int(points_in_box3d(obstacle, b, 0.2).sum()))
             for i, b in enumerate(gt.box3d.astype(np.float64))]
    biggest = max(sizes, key=lambda kv: kv[1])
    if biggest[1] < 50:
        pytest.skip("no densely sampled object in this scene")
    inside = points_in_box3d(obstacle, gt.box3d[biggest[0]].astype(np.float64), 0.2)
    labs = labels[inside]
    labs = labs[labs >= 0]
    assert len(labs) > 0
    dominant = np.bincount(labs).max() / len(labs)
    assert dominant > 0.75


def test_oriented_box_fit_recovers_a_rectangle():
    from trafiq.labeling.pointcloud import fit_oriented_box

    rng = np.random.default_rng(0)
    l, w, h, yaw = 4.0, 1.8, 1.5, 0.6
    local = np.stack([
        rng.uniform(-l / 2, l / 2, 900),
        rng.uniform(-w / 2, w / 2, 900),
        rng.uniform(0, h, 900),
    ], axis=1)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pts = local @ R.T + np.array([12.0, -3.0, 0.0])
    box = fit_oriented_box(pts, method="search")
    assert box is not None
    assert box[3] == pytest.approx(l, abs=0.35)
    assert box[4] == pytest.approx(w, abs=0.35)
    from trafiq.core.geometry import wrap_angle

    assert abs(float(wrap_angle(box[6] - yaw))) < 0.25 or \
           abs(float(wrap_angle(box[6] - yaw - np.pi))) < 0.25


def test_proposals_are_grounded(rendered):
    """Box bottoms must sit on the road, not on the lowest LiDAR return."""
    from trafiq.labeling.pointcloud import ClusterConfig, propose_boxes3d

    _, _, pts, _ = rendered
    props = propose_boxes3d(pts, ClusterConfig())
    assert props
    z = np.array([p.box3d[2] for p in props])
    assert np.abs(z).max() < 0.6


def test_detection_and_class_scores_are_separate(rendered):
    """A big cluster is a confident detection even when its class is unclear."""
    from trafiq.labeling.pointcloud import ClusterConfig, propose_boxes3d

    _, _, pts, _ = rendered
    props = propose_boxes3d(pts, ClusterConfig())
    big = max(props, key=lambda p: p.n_points)
    assert big.score > 0.9
    assert big.score != big.class_score


def test_classify_by_size_prefers_the_right_prior():
    from trafiq.labeling.pointcloud import classify_by_size

    tax = default_taxonomy()
    bus = np.array([10, 0, 0, 11.0, 2.55, 3.3, 0.0])
    cid, conf = classify_by_size(bus, tax)
    assert tax[cid].name in ("bus", "trailer_truck", "truck")
    mb = np.array([10, 0, 0, 1.9, 0.7, 1.3, 0.0])
    cid, _ = classify_by_size(mb, tax)
    assert tax[cid].name in ("motorbike", "bicycle", "motorbike_rider")


def test_yaml_cluster_block_configures_the_lidar_detector(tmp_path):
    from trafiq.labeling.stages import PipelineSpec, build_pipeline

    cfg = tmp_path / "p.yaml"
    cfg.write_text("detector3d: lidar_cluster\ncluster:\n  range_res: 0.45\n  use_size_prior: false\n")
    pipe = build_pipeline(PipelineSpec.from_yaml(cfg))
    det = next(s.detector for s in pipe.stages if getattr(s, "name", "") == "detect3d")
    assert det.cfg.range_res == 0.45
    assert det.cfg.use_size_prior is False


def test_2d_labels_project_the_visible_part_not_the_completed_box(rendered):
    """3D boxes are completed to the size prior; 2D boxes must stay modal."""
    from trafiq.labeling.lift import boxes3d_to_boxes2d
    from trafiq.models import build
    from trafiq.models.base import Detections3D

    img, _, pts, calib = rendered
    det = build("lidar_cluster").detect3d(pts)
    assert isinstance(det, Detections3D) and det.visible_boxes3d is not None
    grown = det.boxes3d[:, 3] * det.boxes3d[:, 4] > det.visible_boxes3d[:, 3] * det.visible_boxes3d[:, 4] + 1e-6
    assert grown.any()

    from trafiq.core.types import Frame
    from trafiq.engine.pipeline import FrameContext
    from trafiq.labeling.stages import Detect3DStage

    h, w = img.shape[:2]
    ctx = FrameContext(frame=Frame(index=0, calib=calib, width=w, height=h), image=img, points=pts)
    Detect3DStage(build("lidar_cluster")).__call__(ctx)
    visible2d, _ = boxes3d_to_boxes2d(det.visible_boxes3d, calib, w, h)
    i = int(np.flatnonzero(grown)[0])
    assert np.allclose(ctx.table.box[i], visible2d[i], atol=1e-3)


def test_far_tail_face_is_a_large_vehicle_seen_from_behind():
    """A truck 50 m ahead shows a 2.3 m wide, 0.25 m deep, beam-cut sliver.

    Matched symmetrically that is a barrier with the wrong heading.
    """
    from trafiq.labeling.pointcloud import (
        classify_partial_box,
        refine_box_with_prior,
        swap_box_axes,
    )

    tax = default_taxonomy()
    sliver = np.array([50.0, 0.0, -1.8, 2.3, 0.25, 1.4, np.pi / 2])
    cid, _, swapped = classify_partial_box(sliver, tax)
    assert tax[cid].name in ("truck", "minibus", "bus", "van")
    assert swapped
    box = refine_box_with_prior(swap_box_axes(sliver), cid, tax)
    # grown to the full prior length, heading along the line of sight, and
    # extended away from the sensor so the measured tail face stays put
    assert box[3] == pytest.approx(tax[cid].size_prior[0])
    assert abs(np.cos(box[6])) > 0.99
    assert box[0] - box[3] / 2 == pytest.approx(50.0 - 0.125, abs=0.05)


def test_side_view_keeps_its_heading():
    from trafiq.labeling.pointcloud import classify_partial_box

    tax = default_taxonomy()
    car_side = np.array([15.0, 0.0, -1.8, 4.3, 0.25, 1.45, np.pi / 2])
    cid, _, swapped = classify_partial_box(car_side, tax)
    assert tax[cid].name in ("car", "taxi")
    assert not swapped


def test_frequency_prior_breaks_size_ties():
    """A motorbike-sized box is a motorbike, not a vendor cart, in Vietnam."""
    from trafiq.labeling.pointcloud import classify_partial_box

    tax = default_taxonomy()
    ambiguous = np.array([12.0, 3.0, -1.8, 1.75, 0.75, 1.35, 0.0])
    cid, _, _ = classify_partial_box(ambiguous, tax)
    assert tax[cid].name == "motorbike"


# ---------------------------------------------------------------------------
# Lifting
# ---------------------------------------------------------------------------


def test_lift_3d_to_2d_fills_boxes(rendered):
    from trafiq.labeling.lift import lift_3d_to_2d

    _, gt, _, calib = rendered
    t = gt.take(np.arange(len(gt)))
    t.box[:] = 0
    n = lift_3d_to_2d(t, calib, 960, 540)
    assert n > 0
    assert (t.box[:, 2] > t.box[:, 0]).sum() >= n


def test_lift_2d_to_3d_recovers_depth(rendered):
    from trafiq.core.geometry import bev_iou
    from trafiq.labeling.lift import lift_2d_to_3d

    _, gt, pts, calib = rendered
    t = gt.take(np.arange(len(gt)))
    truth = t.box3d.copy()
    for r in range(len(t)):
        t.set_box3d(r, None)
    n = lift_2d_to_3d(t, pts, calib, 960, 540)
    assert n > 0
    lifted = np.flatnonzero(~np.isnan(t.box3d[:, 0]))
    ious = np.array([bev_iou(t.box3d[r : r + 1].astype(np.float64),
                             truth[r : r + 1].astype(np.float64))[0, 0] for r in lifted])
    # lifting from a perfect 2D box should land most objects near their truth
    assert np.median(ious) > 0.3


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------


def test_tracker_holds_id_through_motion():
    from trafiq.labeling.track import ByteTracker, TrackerConfig

    tr = ByteTracker(TrackerConfig())
    ids = []
    for f in range(10):
        box = np.array([[100 + 12 * f, 200, 140 + 12 * f, 240]], dtype=np.float32)
        ids.append(tr.update(box, np.array([0.9]), np.array([0]), f)[0])
    assert len(set(ids)) == 1


def test_tracker_separates_distinct_objects():
    from trafiq.labeling.track import ByteTracker

    tr = ByteTracker()
    boxes = np.array([[0, 0, 40, 40], [500, 300, 540, 340]], dtype=np.float32)
    ids = tr.update(boxes, np.array([0.9, 0.9]), np.array([0, 0]), 0)
    assert ids[0] != ids[1]


def test_vote_classes_fixes_a_single_flip():
    from trafiq.labeling.track import vote_classes

    t = InstanceTable()
    for f in range(9):
        t.append(frame_idx=f, class_id=5 if f != 4 else 10,
                 box=[0, 0, 10, 10], score=0.9, track_id=1)
    changed = vote_classes(t)
    assert changed == 1
    assert set(t.class_id.tolist()) == {5}


def test_interpolate_fills_only_interior_gaps():
    from trafiq.labeling.track import interpolate_gaps

    t = InstanceTable()
    for f in (0, 1, 5, 6):
        t.append(frame_idx=f, class_id=0, box=[f * 10, 0, f * 10 + 20, 20],
                 score=0.9, track_id=3)
    out = interpolate_gaps(t, max_gap=6)
    frames = sorted(out.frame_idx.tolist())
    assert frames == [0, 1, 2, 3, 4, 5, 6]
    assert max(out.frame_idx) == 6  # never extrapolates past the last sighting


def test_interpolate_respects_max_gap():
    from trafiq.labeling.track import interpolate_gaps

    t = InstanceTable()
    t.append(frame_idx=0, class_id=0, box=[0, 0, 10, 10], track_id=1)
    t.append(frame_idx=40, class_id=0, box=[0, 0, 10, 10], track_id=1)
    assert len(interpolate_gaps(t, max_gap=5)) == 2


def test_drop_short_tracks():
    from trafiq.labeling.track import drop_short_tracks

    t = InstanceTable()
    for f in range(5):
        t.append(frame_idx=f, class_id=0, box=[0, 0, 5, 5], track_id=1)
    t.append(frame_idx=0, class_id=0, box=[50, 50, 60, 60], track_id=2)
    assert len(drop_short_tracks(t, min_len=3)) == 5


# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------


def test_uncertainty_is_bounded_and_peaks_mid_score():
    from trafiq.quality import score_uncertainty

    t = InstanceTable()
    for s in (0.05, 0.5, 0.99):
        t.append(frame_idx=0, class_id=5, box=[0, 0, 60, 40], score=s)
    u = score_uncertainty(t)
    assert u.min() >= 0 and u.max() <= 1
    assert u[1] > u[0] and u[1] > u[2]


def test_review_queue_respects_budget():
    from trafiq.quality import review_queue, score_uncertainty

    t = InstanceTable()
    for i in range(50):
        t.append(frame_idx=i // 5, class_id=5, box=[0, 0, 50, 30], score=i / 50)
    score_uncertainty(t)
    assert len(review_queue(t, budget=7, by_track=False)) == 7


def test_rules_catch_a_degenerate_box():
    from trafiq.quality.rules import check

    t = InstanceTable()
    t.append(frame_idx=0, class_id=5, box=[10, 10, 10.5, 60])
    v = check(t, [], default_taxonomy())
    assert any(x.rule == "degenerate_box" for x in v)


def test_rules_catch_truncated_mismatch():
    from trafiq.core.types import FLAG_INSIDE
    from trafiq.quality.rules import check

    t = InstanceTable()
    t.append(frame_idx=0, class_id=5, box=[0, 100, 80, 200], flags=FLAG_INSIDE)
    frames = [Frame(index=0, width=640, height=480)]
    v = check(t, frames, default_taxonomy())
    assert any(x.rule == "truncated_consistency" for x in v)


def test_motorbike_share_ignores_scope_limited_data():
    """The Day-2 guideline excludes two-wheelers; that is not a model failure."""
    from trafiq.quality.rules import check

    tax = default_taxonomy()
    t = InstanceTable()
    for i in range(20):
        t.append(frame_idx=0, class_id=tax["car"].id, box=[i * 10, 0, i * 10 + 8, 20])
    v = check(t, [], tax)
    assert not any(x.rule == "motorbike_share" for x in v)


def test_motorbike_share_fires_when_two_wheelers_exist():
    from trafiq.quality.rules import check

    tax = default_taxonomy()
    t = InstanceTable()
    for i in range(20):
        t.append(frame_idx=0, class_id=tax["car"].id, box=[i * 10, 0, i * 10 + 8, 20])
    t.append(frame_idx=1, class_id=tax["motorbike"].id, box=[0, 0, 20, 20])
    v = check(t, [], tax)
    assert any(x.rule == "motorbike_share" for x in v)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def test_perfect_prediction_scores_one(rendered):
    from trafiq.evaluate import evaluate

    _, gt, _, _ = rendered
    pred = gt.take(np.arange(len(gt)))
    pred.score[:] = 0.9
    res = evaluate(pred, gt, default_taxonomy())
    assert res.map == pytest.approx(1.0, abs=1e-6)
    assert res.micro_recall == pytest.approx(1.0)


def test_class_agnostic_ignores_naming(rendered):
    from trafiq.evaluate import evaluate

    _, gt, _, _ = rendered
    pred = gt.take(np.arange(len(gt)))
    pred.score[:] = 0.9
    pred.class_id[:] = 99  # every class wrong, every box right
    assert evaluate(pred, gt, default_taxonomy()).map == pytest.approx(0.0)
    agnostic = evaluate(pred, gt, default_taxonomy(), class_agnostic=True)
    assert agnostic.map == pytest.approx(1.0, abs=1e-6)


def test_class_with_gt_but_no_predictions_counts_as_zero_ap(rendered):
    """Never predicting a hard class must not raise mAP."""
    from trafiq.evaluate import evaluate

    _, gt, _, _ = rendered
    classes = np.unique(gt.class_id)
    assert len(classes) >= 2
    pred = gt.where(gt.class_id != classes[0])
    pred.score[:] = 0.9
    res = evaluate(pred, gt, default_taxonomy(), kind="box2d")
    assert res.map50 == pytest.approx((len(classes) - 1) / len(classes), abs=1e-6)


def test_mask_evaluation_runs(rendered):
    from trafiq.evaluate import evaluate

    _, gt, _, _ = rendered
    pred = gt.take(np.arange(len(gt)))
    pred.score[:] = 0.9
    res = evaluate(pred, gt, default_taxonomy(), kind="mask")
    assert res.map50 == pytest.approx(1.0, abs=1e-6)


def test_agreement_is_symmetric(rendered):
    from trafiq.evaluate import agreement

    _, gt, _, _ = rendered
    a = agreement(gt, gt)
    assert a["jaccard"] == pytest.approx(1.0)
    assert a["class_agreement"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Export roundtrips
# ---------------------------------------------------------------------------


def _frames_for(gt, calib):
    return [Frame(index=i, image_path=f"{i:06d}.jpg", width=960, height=540, calib=calib)
            for i in sorted(set(gt.frame_idx.tolist()))]


def test_cvat_roundtrip(rendered, tmp_path):
    from trafiq.export.cvat import read_cvat_xml, write_cvat_xml

    _, gt, _, calib = rendered
    frames = _frames_for(gt, calib)
    p = write_cvat_xml(tmp_path / "a.xml", gt, frames, default_taxonomy())
    back, _, _ = read_cvat_xml(p)
    assert len(back) == len(gt)
    assert np.allclose(np.sort(back.box, axis=0), np.sort(gt.box, axis=0), atol=0.02)


def test_cvat_track_mode_preserves_ids(rendered, tmp_path):
    from trafiq.export.cvat import read_cvat_xml, write_cvat_xml

    _, gt, _, calib = rendered
    t = gt.take(np.arange(len(gt)))
    t.track_id[:] = np.arange(len(t)) % 5
    p = write_cvat_xml(tmp_path / "t.xml", t, _frames_for(t, calib),
                       default_taxonomy(), mode="interpolation")
    back, _, _ = read_cvat_xml(p)
    assert len(set(back.track_id.tolist())) == 5


def test_coco_roundtrip_with_masks(rendered, tmp_path):
    from trafiq.core import rle
    from trafiq.export.coco import read_coco, write_coco

    _, gt, _, calib = rendered
    p = write_coco(tmp_path / "c.json", gt, _frames_for(gt, calib), default_taxonomy())
    back, _, _ = read_coco(p, default_taxonomy())
    assert len(back) == len(gt)
    assert rle.area(back.masks[0]) == rle.area(gt.masks[0])


def test_yolo_roundtrip(rendered, tmp_path):
    from trafiq.export.yolo import read_yolo, write_yolo

    _, gt, _, calib = rendered
    write_yolo(tmp_path / "y", gt, _frames_for(gt, calib), default_taxonomy())
    back, _, _ = read_yolo(tmp_path / "y", default_taxonomy(), image_size=(960, 540))
    assert len(back) == len(gt)
    assert np.allclose(np.sort(back.box, axis=0), np.sort(gt.box, axis=0), atol=0.05)


def test_yolo_class_subset_matches_guideline(rendered, tmp_path):
    import yaml

    from trafiq.export.yolo import write_yolo

    _, gt, _, calib = rendered
    root = write_yolo(tmp_path / "y4", gt, _frames_for(gt, calib), default_taxonomy(),
                      class_subset=["car", "truck", "bus", "van"])
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == {0: "car", 1: "truck", 2: "bus", 3: "van"}


def test_kitti_conversion_is_exact(rendered):
    from trafiq.core.geometry import wrap_angle
    from trafiq.export.kitti import box3d_to_kitti, kitti_to_box3d

    _, gt, _, calib = rendered
    for b in gt.box3d.astype(np.float64):
        cam, ry, _ = box3d_to_kitti(b, calib.lidar2cam)
        back = kitti_to_box3d(cam, np.array([b[5], b[4], b[3]]), ry, calib.cam2lidar)
        assert np.allclose(b[:6], back[:6], atol=1e-9)
        assert abs(float(wrap_angle(b[6] - back[6]))) < 1e-9


def test_kitti_roundtrip(rendered, tmp_path):
    from trafiq.core.geometry import box3d_iou
    from trafiq.export.kitti import read_kitti, write_kitti

    _, gt, _, calib = rendered
    write_kitti(tmp_path / "k", gt, _frames_for(gt, calib), default_taxonomy())
    back, _, _ = read_kitti(tmp_path / "k", image_size=(960, 540))
    assert len(back) == len(gt)
    iou = box3d_iou(gt.box3d.astype(np.float64), back.box3d.astype(np.float64))
    assert iou.max(axis=1).min() > 0.95


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------


def test_course4_matches_the_guideline_order():
    c4 = course4_taxonomy()
    assert c4.names == ["car", "truck", "bus", "van"]
    assert [c.id for c in c4] == [0, 1, 2, 3]


def test_collapse_to_course4():
    tax = default_taxonomy()
    m = tax.collapse(["car", "truck", "bus", "van"], via="course4")
    assert m[tax["taxi"].id] == 0
    assert m[tax["pickup"].id] == 1
    assert m[tax["minibus"].id] == 2
    assert m[tax["van"].id] == 3
    assert tax["motorbike"].id not in m  # out of scope for the 4-class set


def test_taxonomy_yaml_roundtrip(tmp_path):
    from trafiq.taxonomy import Taxonomy

    tax = default_taxonomy()
    p = tmp_path / "t.yaml"
    tax.to_yaml(p)
    back = Taxonomy.from_yaml(p)
    assert back.names == tax.names
    assert back["motorbike"].vi == "xe máy"
    assert back["motorbike"].size_prior == tax["motorbike"].size_prior


def test_prompts_map_back_to_classes():
    tax = default_taxonomy()
    prompts, owners = tax.prompt_list(["motorbike", "bus"])
    assert len(prompts) == len(owners)
    assert set(owners) == {tax["motorbike"].id, tax["bus"].id}


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def test_pipeline_produces_labels(dataset):
    from trafiq.labeling.stages import PipelineSpec, build_pipeline

    spec = PipelineSpec(detector2d=None, detector3d="lidar_cluster")
    pipe = build_pipeline(spec, default_taxonomy(), has_points=True)
    out = pipe.collect(dataset.contexts(num_workers=2))
    assert len(out) > 0
    assert not np.isnan(out.box3d[:, 0]).any()
    assert (out.box[:, 2] > out.box[:, 0]).all()
    report = pipe.report()
    assert report["frames"] == len(dataset)
    assert any(s["name"] == "detect3d" for s in report["stages"])


def test_pipeline_labels_are_localized(dataset):
    """The geometric labeler must beat chance on class-agnostic localization."""
    from trafiq.evaluate import evaluate
    from trafiq.labeling.stages import PipelineSpec, build_pipeline

    pipe = build_pipeline(PipelineSpec(detector3d="lidar_cluster"),
                          default_taxonomy(), has_points=True)
    pred = pipe.collect(dataset.contexts(num_workers=2))
    res = evaluate(pred, dataset.ground_truth, default_taxonomy(),
                   kind="box2d", class_agnostic=True)
    assert res.map50 > 0.3


def test_pipeline_handles_a_frame_with_no_points(dataset):
    from trafiq.engine.pipeline import FrameContext
    from trafiq.labeling.stages import PipelineSpec, build_pipeline

    pipe = build_pipeline(PipelineSpec(detector3d="lidar_cluster"),
                          default_taxonomy(), has_points=True)
    ctx = FrameContext(frame=dataset[0], image=None, points=np.zeros((0, 4), np.float32))
    pipe.run_frame(ctx)
    assert len(ctx.table) == 0
