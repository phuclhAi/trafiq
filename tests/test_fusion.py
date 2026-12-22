"""Camera + LiDAR fusion, the nuclio detector adapter, rider resolution."""

import numpy as np
import pytest

from trafiq.core.types import Frame, InstanceTable
from trafiq.engine.pipeline import FrameContext
from trafiq.labeling.pointcloud import ClusterConfig
from trafiq.labeling.stages import CameraLidarFusionStage, Nms3DStage
from trafiq.labeling.track import resolve_rider_tracks
from trafiq.models.backends import NuclioDetector, resolve_person_role
from trafiq.taxonomy import default_taxonomy

TAX = default_taxonomy()
CAR, MB, RIDER, PED, BIKE = (TAX[n].id for n in ("car", "motorbike", "motorbike_rider", "pedestrian", "bicycle"))


def _ctx(rows):
    t = InstanceTable()
    for r in rows:
        t.append(frame_idx=0, **r)
    return FrameContext(frame=Frame(index=0), table=t)


def test_fusion_confirms_names_and_ranks():
    ctx = _ctx([
        # camera: a car over the LiDAR cluster, and a person nothing in LiDAR matched
        dict(class_id=CAR, box=[100, 100, 200, 160], score=0.8, source_id=0),
        dict(class_id=PED, box=[400, 90, 430, 170], score=0.6, source_id=0),
        # LiDAR: the car's cluster (sized as a minibus) and a kiosk the camera ignored
        dict(class_id=TAX["minibus"].id, box=[105, 98, 205, 165], score=0.5, source_id=1,
             box3d=[10, 0, -1.7, 6, 2, 2.6, 0]),
        dict(class_id=MB, box=[600, 100, 680, 180], score=0.9, source_id=1,
             box3d=[12, 6, -1.7, 1.9, 0.7, 1.3, 0]),
    ])
    CameraLidarFusionStage(iou=0.3, unconfirmed_weight=0.3)(ctx)
    t = ctx.table
    assert len(t) == 3  # the matched camera car is folded into the LiDAR row
    lidar_car = np.flatnonzero((t.source_id == 1) & (t.class_id == CAR))
    assert len(lidar_car) == 1
    assert t.score[lidar_car[0]] == pytest.approx(1 - 0.5 * 0.2)
    kiosk = np.flatnonzero((t.source_id == 1) & (t.class_id == MB))
    assert t.score[kiosk[0]] == pytest.approx(0.27)
    assert ((t.source_id == 0) & (t.class_id == PED)).sum() == 1  # left for frustum lifting


def test_fusion_only_adopts_a_class_the_cluster_can_be():
    ctx = _ctx([
        # camera: a car box drawn over a cyclist, a pedestrian over a bicycle-long
        # cluster (the detector missed the bike under the rider), a real car
        dict(class_id=CAR, box=[100, 100, 200, 160], score=0.8, source_id=0),
        dict(class_id=PED, box=[300, 90, 330, 170], score=0.7, source_id=0),
        dict(class_id=CAR, box=[500, 100, 640, 170], score=0.9, source_id=0),
        dict(class_id=BIKE, box=[102, 98, 198, 162], score=0.5, source_id=1,
             box3d=[10, 0, -1.7, 1.7, 0.6, 1.7, 0]),
        dict(class_id=MB, box=[298, 88, 332, 172], score=0.5, source_id=1,
             box3d=[12, 4, -1.7, 1.8, 0.6, 1.7, 0]),
        dict(class_id=MB, box=[505, 98, 640, 172], score=0.5, source_id=1,
             box3d=[15, -4, -1.7, 1.9, 0.7, 1.3, 0]),
    ])
    # what LiDAR measured, before any size prior: the third cluster is a car
    # seen from behind, 1.8 m wide and only its tail deep
    ctx.scratch["visible_box3d"] = (np.array([3, 4, 5]), np.array([
        [10, 0, -1.7, 1.7, 0.6, 1.7, 0],
        [12, 4, -1.7, 1.8, 0.6, 1.7, 0],
        [15, -4, -1.7, 0.9, 1.8, 1.4, 0],
    ]))
    CameraLidarFusionStage(cfg=ClusterConfig())(ctx)
    t = ctx.table
    lidar = t.source_id == 1
    # the cyclist keeps its own class; the car box behind it stays for lifting
    assert ((t.source_id == 0) & (t.class_id == CAR)).sum() == 1
    assert (lidar & (t.class_id == BIKE)).sum() == 1
    assert (lidar & (t.class_id == RIDER)).sum() == 1
    car = np.flatnonzero(lidar & (t.class_id == CAR))
    assert len(car) == 1
    # refitted to a car: grown away from the sensor to car length
    assert t.box3d[car[0], 3] == pytest.approx(TAX["car"].size_prior[0], abs=0.05)


def test_lifted_camera_box_grows_to_its_class_length():
    from trafiq.core.types import Calibration
    from trafiq.labeling.lift import lift_2d_to_3d

    w, h = 960, 540
    calib = Calibration.pinhole(w, h)
    calib.lidar2cam = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    g = np.mgrid[5:30:0.3, -6:6:0.3].reshape(2, -1).T
    ground = np.c_[g, np.full(len(g), -1.7)]
    # a car 15 m ahead, seen from behind and a little from the side: its tail
    # (1.8 m across) and the first 0.9 m of its flank
    yz = np.mgrid[-0.9:0.9:0.08, -1.5:-0.2:0.08].reshape(2, -1).T
    tail = np.c_[np.full(len(yz), 15.0), yz]
    xz = np.mgrid[15.0:15.9:0.08, -1.5:-0.2:0.08].reshape(2, -1).T
    flank = np.c_[xz[:, 0], np.full(len(xz), -0.9), xz[:, 1]]
    pts = np.r_[ground, tail, flank]
    pts = np.c_[pts, np.zeros(len(pts))].astype(np.float32)
    corners = np.array([[15.0, y, z, 1.0] for y in (-0.95, 0.95) for z in (-1.7, -0.1)]
                       + [[15.9, -0.95, z, 1.0] for z in (-1.7, -0.1)])
    uv = corners @ calib.P.T
    uv = uv[:, :2] / uv[:, 2:]
    t = InstanceTable()
    t.append(frame_idx=0, class_id=CAR, box=[*uv.min(0), *uv.max(0)], score=0.9, source_id=0)
    cfg = ClusterConfig(sensor_origin=(0.0, 0.0, 0.0))
    # no shrink: the flank runs along the 2D box's edge
    assert lift_2d_to_3d(t, pts, calib, w, h, taxonomy=TAX, cfg=cfg, use_mask=False, shrink=0.0) == 1
    # the camera named it a car, so it is grown to a car's length, not capped
    # at 2.5x the 0.9 m that was seen
    assert t.box3d[0, 3] == pytest.approx(TAX["car"].size_prior[0], abs=0.05)


def test_lifting_skips_returns_another_object_already_owns():
    from trafiq.core.types import Calibration
    from trafiq.labeling.lift import lift_2d_to_3d

    w, h = 960, 540
    calib = Calibration.pinhole(w, h)
    calib.lidar2cam = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    g = np.mgrid[5:35:0.3, -6:6:0.3].reshape(2, -1).T
    ground = np.c_[g, np.full(len(g), -1.7)]
    yz = np.mgrid[-0.9:0.9:0.08, -1.5:-0.3:0.08].reshape(2, -1).T
    near = np.c_[np.full(len(yz), 10.0), yz]                     # a car 10 m ahead...
    top = np.mgrid[-0.9:0.9:0.08, -0.2:0.45:0.08].reshape(2, -1).T
    far = np.c_[np.full(len(top), 20.0), top]                    # ...and a van behind it, roof showing
    pts = np.r_[ground, near, far]
    pts = np.c_[pts, np.zeros(len(pts))].astype(np.float32)
    corners = np.array([[20.0, y, z, 1.0] for y in (-0.95, 0.95) for z in (-1.7, 0.5)])
    uv = corners @ calib.P.T
    uv = uv[:, :2] / uv[:, 2:]
    t = InstanceTable()
    # the near car, already confirmed by its own detection
    t.append(frame_idx=0, class_id=CAR, box=[0, 0, 1, 1], score=0.9, source_id=1, flags=1 << 16,
             box3d=[12.2, 0.0, -1.7, 4.4, 1.8, 1.5, 0.0])
    # the van's detection: its 2D box covers the near car's lower half too
    t.append(frame_idx=0, class_id=TAX["van"].id, box=[*uv.min(0), *uv.max(0)], score=0.8, source_id=0)
    cfg = ClusterConfig(sensor_origin=(0.0, 0.0, 0.0))
    assert lift_2d_to_3d(t, pts, calib, w, h, rows=np.array([1]), taxonomy=TAX, cfg=cfg,
                         use_mask=False, shrink=0.0) == 1
    assert t.box3d[1, 0] > 19.0  # on the van, not on the car in front of it


def test_nms3d_keeps_the_better_of_two_rows_for_one_object():
    ctx = _ctx([
        dict(class_id=CAR, box=[0, 0, 1, 1], score=0.9, box3d=[10, 0, -1.7, 4.4, 1.8, 1.5, 0]),
        dict(class_id=CAR, box=[0, 0, 1, 1], score=0.2, box3d=[10.3, 0.1, -1.7, 4.0, 1.7, 1.5, 0.05]),
        dict(class_id=MB, box=[0, 0, 1, 1], score=0.5, box3d=[10, 3, -1.7, 1.9, 0.7, 1.3, 0]),
        dict(class_id=PED, box=[5, 5, 9, 9], score=0.4),  # 2D only, untouched
    ])
    Nms3DStage(iou=0.1)(ctx)
    assert sorted(ctx.table.score.tolist()) == pytest.approx([0.4, 0.5, 0.9])


def test_nms3d_merges_overlapping_cars_but_not_packed_motorbikes_or_people():
    cam = 1 << 16
    ctx = _ctx([
        # one car: confirmed as its own cluster, and lifted again from a second
        # camera's box; the copies overlap by ~0.3
        dict(class_id=CAR, box=[0, 0, 1, 1], score=0.9, flags=cam, source_id=1,
             box3d=[10, 0, -1.7, 4.4, 1.8, 1.5, 0]),
        dict(class_id=CAR, box=[0, 0, 1, 1], score=0.6, flags=cam, source_id=0,
             box3d=[11.5, 0.8, -1.7, 4.4, 1.8, 1.5, 0.3]),
        # two cars measured as two clusters whose boxes overlap: both stay
        dict(class_id=CAR, box=[0, 0, 1, 1], score=0.8, flags=cam, source_id=1,
             box3d=[30, 8, -1.7, 4.4, 1.8, 1.5, 0]),
        dict(class_id=CAR, box=[0, 0, 1, 1], score=0.7, flags=cam, source_id=1,
             box3d=[31.5, 8.8, -1.7, 4.4, 1.8, 1.5, 0.3]),
        # two motorbikes parked handlebar to handlebar, and two people side by side
        dict(class_id=MB, box=[0, 0, 1, 1], score=0.8, flags=cam, box3d=[20, 5, -1.7, 1.9, 0.7, 1.3, 0]),
        dict(class_id=MB, box=[0, 0, 1, 1], score=0.7, flags=cam, box3d=[20, 5.45, -1.7, 1.9, 0.7, 1.3, 0]),
        dict(class_id=PED, box=[0, 0, 1, 1], score=0.8, flags=cam, box3d=[15, -5, -1.7, 0.6, 0.6, 1.6, 0]),
        dict(class_id=PED, box=[0, 0, 1, 1], score=0.7, flags=cam, box3d=[15, -4.6, -1.7, 0.6, 0.6, 1.6, 0]),
    ])
    Nms3DStage(iou=0.1, camera_iou=0.5, taxonomy=TAX, camera_source=0)(ctx)
    t = ctx.table
    assert sorted(t.score[t.class_id == CAR].tolist()) == pytest.approx([0.7, 0.8, 0.9])
    assert (t.class_id == MB).sum() == 2
    assert (t.class_id == PED).sum() == 2


def test_person_role_follows_the_vehicle_underneath():
    boxes = np.array([[100, 50, 140, 150], [95, 100, 150, 160], [300, 50, 330, 150]], np.float32)
    cls = np.array([PED, BIKE, PED], np.int16)
    out = resolve_person_role(boxes, cls, TAX)
    assert out.tolist() == [RIDER, BIKE, PED]


def test_rider_tracks_need_only_some_riding_evidence():
    t = InstanceTable()
    for f in range(10):  # seen riding in 2 of 10 frames
        t.append(frame_idx=f, class_id=RIDER if f in (0, 5) else PED, track_id=1)
    for f in range(10):  # a real pedestrian, never on a vehicle
        t.append(frame_idx=f, class_id=PED, track_id=2)
    assert resolve_rider_tracks(t, TAX) == 8
    assert set(t.class_id[t.track_id == 1].tolist()) == {RIDER}
    assert set(t.class_id[t.track_id == 2].tolist()) == {PED}


def test_lidar_size_guesses_do_not_make_a_walker_ride():
    t = InstanceTable()
    for f in range(10):  # the camera sees a pedestrian; LiDAR once guessed a rider
        cam = f != 3
        t.append(frame_idx=f, class_id=PED if cam else RIDER, track_id=1,
                 flags=(1 << 16) if cam else 0)
    assert resolve_rider_tracks(t, TAX) == 0
    assert set(t.class_id[t.class_id != RIDER].tolist()) == {PED}


def test_a_confirmed_track_vouches_for_its_unconfirmed_frames():
    from trafiq.labeling.track import vouch_for_tracks

    t = InstanceTable()
    for f in range(6):  # confirmed by a camera in 4 of 6 frames, hidden in 2
        cam = f not in (2, 3)
        t.append(frame_idx=f, class_id=CAR, track_id=1, score=0.8 if cam else 0.09,
                 flags=(1 << 16) if cam else 0, box3d=[10, 0, -1.7, 4.4, 1.8, 1.5, 0])
    for f in range(6):  # a hedge the camera confirmed once, by mistake
        cam = f == 0
        t.append(frame_idx=f, class_id=CAR, track_id=2, score=0.7 if cam else 0.05,
                 flags=(1 << 16) if cam else 0, box3d=[20, 5, -1.7, 4.4, 1.8, 1.5, 0])
    assert vouch_for_tracks(t) == 2
    assert t.score[(t.track_id == 1)].tolist() == pytest.approx([0.8, 0.8, 0.48, 0.48, 0.8, 0.8])
    assert t.score[(t.track_id == 2) & (t.frame_idx > 0)] == pytest.approx(0.05)


class _FakeResponse:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_nuclio_detector_speaks_the_cvat_contract(monkeypatch):
    det = NuclioDetector("http://fn", taxonomy=TAX, conf=0.3)
    sent = {}

    def post(url, json, timeout):
        sent.update(json)
        return _FakeResponse([
            {"label": "car", "points": [10, 20, 50, 60], "confidence": "0.9", "type": "rectangle"},
            {"label": "person", "points": [100, 10, 120, 80], "confidence": "0.7", "type": "rectangle"},
            {"label": "umbrella", "points": [0, 0, 5, 5], "confidence": "0.8", "type": "rectangle"},
            {"label": "truck", "points": [200, 20, 260, 20, 260, 90, 200, 90], "confidence": "0.6",
             "type": "polygon"},
        ])

    monkeypatch.setattr(det._s, "post", post)
    out = det.detect([np.zeros((120, 300, 3), np.uint8)])[0]
    assert sent["threshold"] == 0.3 and isinstance(sent["image"], str)
    names = [TAX[int(c)].name for c in out.class_ids]
    assert names == ["car", "pedestrian", "truck"]  # umbrella has no class; person is on foot
    assert out.boxes[2].tolist() == [200, 20, 260, 90]


def test_nuclio_detector_retries_a_stalled_function(monkeypatch):
    import requests

    det = NuclioDetector("http://fn", taxonomy=TAX, retries=2)
    calls = {"n": 0}

    def post(url, json, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.Timeout("stalled")
        return _FakeResponse([{"label": "car", "points": [1, 2, 30, 40], "confidence": "0.9"}])

    monkeypatch.setattr(det._s, "post", post)
    monkeypatch.setattr("time.sleep", lambda s: None)
    out = det.detect([np.zeros((50, 50, 3), np.uint8)])[0]
    assert calls["n"] == 2 and len(out) == 1
