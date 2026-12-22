"""Surround-rig support: camera views, per-camera stages, 3D tracking, nuScenes math."""

import io
import zipfile

import numpy as np
import pytest

from trafiq.core.types import Calibration, CameraView, Frame, InstanceTable
from trafiq.engine.pipeline import FrameContext
from trafiq.io.nuscenes import quat_to_matrix
from trafiq.labeling.lift import assign_views
from trafiq.labeling.stages import NmsStage
from trafiq.labeling.track import track_table_3d
from trafiq.taxonomy import default_taxonomy

TAX = default_taxonomy()
CAR = TAX["car"].id


def _camera(yaw_deg: float, w: int = 800, h: int = 450) -> Calibration:
    """A pinhole at the origin looking along `yaw_deg` (ego frame, z up)."""
    yaw = np.radians(yaw_deg)
    fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    left = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    R = np.stack([-left, -up, fwd])  # rows: camera x (right), y (down), z (forward)
    T = np.eye(4)
    T[:3, :3] = R
    K = np.array([[400.0, 0, w / 2], [0, 400.0, h / 2], [0, 0, 1]])
    return Calibration(K=K, lidar2cam=T, image_size=(w, h))


def _rig_frame() -> Frame:
    return Frame(index=0, image_path="front.jpg", calib=_camera(0), width=800, height=450,
                 tags={"camera": "CAM_FRONT"},
                 cameras=[CameraView("CAM_BACK", "back.jpg", _camera(180), 800, 450)])


def test_views_number_the_primary_first_and_take_sizes_from_images():
    ctx = FrameContext(frame=_rig_frame(), image=np.zeros((450, 800, 3), np.uint8),
                       extra_images=[np.zeros((300, 600, 3), np.uint8)])
    views = ctx.views()
    assert [(cid, v.name) for cid, v, _ in views] == [(0, "CAM_FRONT"), (1, "CAM_BACK")]
    assert (views[1][1].width, views[1][1].height) == (600, 300)
    # a frame built in memory, without an image path, still has its primary view
    bare = FrameContext(frame=Frame(index=0), image=np.zeros((10, 20, 3), np.uint8))
    assert [(cid, v.width) for cid, v, _ in bare.views()] == [(0, 20)]


def test_assign_views_draws_each_box_in_the_camera_that_sees_it():
    frame = _rig_frame()
    views = [(i, v, None) for i, v in enumerate(frame.views())]
    t = InstanceTable()
    # ahead, behind, and square to the side where neither 90-degree camera looks
    for x, y in ((12.0, 0.0), (-12.0, 0.0), (0.0, 30.0)):
        t.append(frame_idx=0, class_id=CAR, box3d=[x, y, -0.8, 4.4, 1.8, 1.5, 0.0])
    n = assign_views(t, np.arange(3), views, t.box3d)
    assert n == 2
    assert t.camera_id.tolist() == [0, 1, -1]
    assert (t.box[0, 2] > t.box[0, 0]) and (t.box[1, 2] > t.box[1, 0])
    assert np.allclose(t.box[2], 0)


def test_image_slices_and_nms_never_mix_cameras():
    t = InstanceTable()
    # identical pixel boxes in two different cameras are two objects
    t.append(frame_idx=0, class_id=CAR, box=[10, 10, 100, 100], score=0.9)
    t.append(frame_idx=0, class_id=CAR, box=[10, 10, 100, 100], score=0.8)
    t.camera_id[1] = 3
    assert set(t.image_slices()) == {(0, 0), (0, 3)}
    ctx = FrameContext(frame=Frame(index=0), table=t)
    NmsStage(iou=0.5, method="hard")(ctx)
    assert len(ctx.table) == 2


def test_world_frame_tracking_follows_a_parked_car_past_a_moving_ego():
    t = InstanceTable()
    poses, times = {}, {}
    for f in range(5):
        ego_x = 5.0 * f  # the ego drives 5 m per frame
        pose = np.eye(4)
        pose[0, 3] = ego_x
        poses[f], times[f] = pose, 0.5 * f
        # a parked car at world x = 30 slides back 5 m per frame in the ego frame
        t.append(frame_idx=f, class_id=CAR, box3d=[30.0 - ego_x, 3.0, 0.0, 4.4, 1.8, 1.5, 0.0])
        # a car driving alongside at the ego's speed stays put in the ego frame
        t.append(frame_idx=f, class_id=CAR, box3d=[0.0, -3.5, 0.0, 4.4, 1.8, 1.5, 0.0])
    track_table_3d(t, poses, times, taxonomy=TAX)
    parked = set(t.track_id[0::2].tolist())
    moving = set(t.track_id[1::2].tolist())
    assert len(parked) == 1 and len(moving) == 1 and parked != moving


def test_nuscenes_quaternion_convention():
    # nuScenes stores (w, x, y, z); 90 degrees about z maps x onto y
    R = quat_to_matrix([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert R @ np.array([1.0, 0, 0]) == pytest.approx([0, 1, 0], abs=1e-12)
    assert np.allclose(R @ R.T, np.eye(3))


def test_3d_archive_attaches_every_camera(tmp_path):
    from trafiq.export.cvat_api import build_archive
    from trafiq.io.dataset import Dataset

    (tmp_path / "front.jpg").write_bytes(b"x")
    (tmp_path / "back.jpg").write_bytes(b"x")
    np.zeros((4, 4), np.float32).tofile(tmp_path / "p.bin")
    frame = _rig_frame()
    frame.points_path = "p.bin"
    ds = Dataset([frame], root=tmp_path)
    blob, stems = build_archive(ds, "3d")
    names = set(zipfile.ZipFile(io.BytesIO(blob)).namelist())
    # several cameras: per-scene folder, each image named after its camera
    assert names == {"000000/000000.bin", "000000/0_CAM_FRONT.jpg", "000000/1_CAM_BACK.jpg"}
    blob2, _ = build_archive(ds, "2d", camera=1)
    assert zipfile.ZipFile(io.BytesIO(blob2)).namelist() == ["000000.jpg"]


def test_filter_keeps_3d_boxes_no_camera_sees_unless_told_otherwise():
    from trafiq.labeling.stages import FilterStage

    def ctx():
        t = InstanceTable()
        t.append(frame_idx=0, class_id=CAR, box=[0, 0, 50, 40], score=0.5)          # 2D
        t.append(frame_idx=0, class_id=CAR, score=0.5,                              # 3D only
                 box3d=[-15, 0, 0, 4.4, 1.8, 1.5, 0])
        t.append(frame_idx=0, class_id=CAR, score=0.5)                              # neither
        return FrameContext(frame=Frame(index=0), table=t)

    c = ctx()
    FilterStage(taxonomy=TAX, min_score=0.1)(c)
    assert len(c.table) == 2
    c = ctx()
    FilterStage(taxonomy=TAX, min_score=0.1, keep_3d_only=False)(c)
    assert len(c.table) == 1


def test_all_camera_2d_task_names_frames_by_camera(tmp_path):
    from trafiq.export.cvat_api import build_archive, build_payload
    from trafiq.io.dataset import Dataset

    (tmp_path / "front.jpg").write_bytes(b"x")
    (tmp_path / "back.jpg").write_bytes(b"x")
    ds = Dataset([_rig_frame()], root=tmp_path)
    blob, _ = build_archive(ds, "2d", camera=-1)
    assert sorted(zipfile.ZipFile(io.BytesIO(blob)).namelist()) == [
        "000000_0_CAM_FRONT.jpg", "000000_1_CAM_BACK.jpg"]
    t = InstanceTable()
    t.append(frame_idx=0, class_id=CAR, box=[1, 1, 30, 30], track_id=4)
    t.append(frame_idx=0, class_id=CAR, box=[5, 5, 40, 40], track_id=4)
    t.camera_id[1] = 1
    pay = build_payload(t, np.array([0, 1]), {CAR: 9}, {}, n_frames=2, kind="2d", camera=-1)
    assert pay["tracks"] == [] and sorted(s["frame"] for s in pay["shapes"]) == [0, 1]
