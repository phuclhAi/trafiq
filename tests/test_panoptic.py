"""Panoptic segmentation, detector ensembles and crowd handling."""

import numpy as np
import pytest

from trafiq.core import rle
from trafiq.core.types import FLAG_CAMERA, Frame, InstanceTable
from trafiq.engine.pipeline import FrameContext, Pipeline
from trafiq.labeling.stages import CameraLidarFusionStage, Detect2DStage, FuseStage, Nms3DStage
from trafiq.models.backends import decode_cvat_dense_mask, merge_stuff
from trafiq.models.base import Detections2D
from trafiq.taxonomy import default_taxonomy

TAX = default_taxonomy()
PED, CAR, ROAD, BUILDING = (TAX[n].id for n in ("pedestrian", "car", "road", "building"))


def test_stuff_classes_map_many_coco_names_to_one():
    m = TAX.mapping_from("coco")
    assert TAX[m["house"]].name == TAX[m["building-other-merged"]].name == "building"
    assert TAX[m["pavement-merged"]].name == "sidewalk"
    assert {c.group for c in TAX if c.name in ("road", "sky", "vegetation")} == {"stuff"}


def test_cvat_dense_mask_decodes_to_the_image():
    crop = np.zeros((3, 4), np.uint8)
    crop[1, 1:3] = 255
    values = crop.ravel().tolist() + [10, 20, 13, 22]  # x1 y1 x2 y2, inclusive
    full = decode_cvat_dense_mask(values, 40, 30)
    assert full.shape == (40, 30) and full.sum() == 2
    assert full[21, 11] and full[21, 12]
    assert decode_cvat_dense_mask([1, 2, 3], 10, 10) is None


def test_stuff_segments_of_one_class_become_one_region():
    a = np.zeros((10, 10), bool)
    a[:2] = True
    b = np.zeros((10, 10), bool)
    b[8:] = True
    out = merge_stuff([(BUILDING, rle.encode(a), 0.9), (BUILDING, rle.encode(b), 0.5),
                       (ROAD, rle.encode(~(a | b)), 0.8)])
    assert sorted(c for c, _, _ in out) == sorted([BUILDING, ROAD])
    building = next(m for c, m, _ in out if c == BUILDING)
    assert rle.area(building) == 40


class _Panoptic:
    """A fake panoptic backend: one person instance and a road region."""

    def detect(self, images, **kw):
        h, w = images[0].shape[:2]
        road = np.zeros((h, w), bool)
        road[h // 2:] = True
        person = np.zeros((h, w), bool)
        person[2:8, 3:6] = True
        return [Detections2D(boxes=np.array([[3, 2, 6, 8]], np.float32),
                             scores=np.array([0.9], np.float32),
                             class_ids=np.array([PED], np.int16),
                             masks=[rle.encode(person)],
                             stuff=[(ROAD, rle.encode(road), 0.95)])]


def test_stuff_bypasses_the_instance_table_and_is_collected_apart():
    pipe = Pipeline([Detect2DStage(_Panoptic(), taxonomy=TAX)])
    ctx = FrameContext(frame=Frame(index=7), image=np.zeros((20, 30, 3), np.uint8))
    table = pipe.collect([ctx])
    assert len(table) == 1 and table.masks[0] is not None   # the person, with its mask
    assert (table.flags[0] & FLAG_CAMERA) != 0
    assert len(pipe.stuff) == 1 and int(pipe.stuff.class_id[0]) == ROAD
    assert int(pipe.stuff.frame_idx[0]) == 7 and pipe.stuff.masks[0] is not None


def test_ensemble_fuses_per_image_and_keeps_the_segmenter_mask():
    t = InstanceTable()
    m = np.zeros((50, 50), bool)
    m[10:30, 10:20] = True
    # same car from two detectors in camera 0, one only detector saw in camera 1
    t.append(frame_idx=0, class_id=CAR, box=[10, 10, 20, 30], score=0.8, source_id=0)
    t.append(frame_idx=0, class_id=CAR, box=[11, 10, 20, 29], score=0.9, source_id=1,
             mask=rle.encode(m))
    t.append(frame_idx=0, class_id=CAR, box=[10, 10, 20, 30], score=0.7, source_id=0)
    t.camera_id[2] = 1
    ctx = FrameContext(frame=Frame(index=0), table=t)
    FuseStage(iou=0.55, n_sources=2)(ctx)
    out = ctx.table
    assert len(out) == 2 and set(out.camera_id.tolist()) == {0, 1}
    agreed = int(np.flatnonzero(out.camera_id == 0)[0])
    lone = int(np.flatnonzero(out.camera_id == 1)[0])
    assert out.score[agreed] > out.score[lone]          # two detectors beat one
    assert out.masks[agreed] is not None
    assert set(out.source_id.tolist()) == {0}


def test_a_cluster_holding_several_people_is_split_into_them():
    t = InstanceTable()
    for x0 in (100, 130, 160):  # three people side by side, seen by the camera
        t.append(frame_idx=0, class_id=PED, box=[x0, 50, x0 + 25, 150], score=0.8, source_id=0)
    # one LiDAR blob around all three
    t.append(frame_idx=0, class_id=TAX["bus"].id, box=[95, 45, 190, 155], score=0.7, source_id=1,
             box3d=[12, 0, 0, 3.0, 0.8, 1.7, 0])
    ctx = FrameContext(frame=Frame(index=0), table=t)
    CameraLidarFusionStage(camera_source=0, lidar_source=1)(ctx)
    out = ctx.table
    assert (out.source_id == 1).sum() == 0                  # the blob is gone
    assert ((out.source_id == 0) & (out.class_id == PED)).sum() == 3  # three people to lift


def test_confirmed_rows_carry_the_camera_box_not_the_projection():
    t = InstanceTable()
    t.append(frame_idx=0, class_id=CAR, box=[100, 100, 200, 160], score=0.9, source_id=0)
    t.append(frame_idx=0, class_id=CAR, box=[90, 95, 215, 170], score=0.5, source_id=1,
             box3d=[10, 0, 0, 4.4, 1.8, 1.5, 0])
    ctx = FrameContext(frame=Frame(index=0), table=t)
    CameraLidarFusionStage()(ctx)
    out = ctx.table
    assert len(out) == 1 and out.box[0].tolist() == [100, 100, 200, 160]
    assert (out.flags[0] & FLAG_CAMERA) != 0


def test_nms3d_keeps_neighbours_a_camera_saw_separately():
    t = InstanceTable()
    # two people 0.45 m apart, both from camera detections
    t.append(frame_idx=0, class_id=PED, score=0.9, flags=FLAG_CAMERA,
             box3d=[10, 0.0, 0, 0.6, 0.6, 1.7, 0])
    t.append(frame_idx=0, class_id=PED, score=0.8, flags=FLAG_CAMERA,
             box3d=[10, 0.45, 0, 0.6, 0.6, 1.7, 0])
    # an unconfirmed LiDAR blob overlapping the first one
    t.append(frame_idx=0, class_id=CAR, score=0.3, box3d=[10.2, 0.1, 0, 1.2, 1.0, 1.6, 0])
    ctx = FrameContext(frame=Frame(index=0), table=t)
    Nms3DStage(iou=0.1, camera_iou=0.5)(ctx)
    assert sorted(ctx.table.score.tolist()) == pytest.approx([0.8, 0.9])


def test_nms3d_never_lets_an_unconfirmed_cluster_remove_a_camera_detection():
    t = InstanceTable()
    t.append(frame_idx=0, class_id=PED, score=0.15, flags=FLAG_CAMERA,
             box3d=[10, 0.0, 0, 0.6, 0.6, 1.7, 0])
    t.append(frame_idx=0, class_id=CAR, score=0.3, box3d=[10.1, 0.0, 0, 1.0, 0.8, 1.6, 0])
    ctx = FrameContext(frame=Frame(index=0), table=t)
    Nms3DStage()(ctx)
    assert len(ctx.table) == 1 and (ctx.table.flags[0] & FLAG_CAMERA) != 0
