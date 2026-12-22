"""3D tracks: heading from motion, axis repair, one size per track, KITTI ego poses."""

import numpy as np
import pytest

from trafiq.core.types import FLAG_HEADING_UNSURE, InstanceTable
from trafiq.labeling.track import refine_tracks_3d, resolve_headings
from trafiq.taxonomy import default_taxonomy

TAX = default_taxonomy()
CAR = TAX["car"].id


def _track(xs, ys, yaws, dims=(4.4, 1.8, 1.5), dt=0.5):
    t = InstanceTable()
    for k, (x, y, yaw) in enumerate(zip(xs, ys, yaws)):
        d = dims[k] if np.ndim(dims) == 2 else dims
        t.append(frame_idx=k, class_id=CAR, box=[0, 0, 10, 10], score=0.8, track_id=1,
                 box3d=[x, y, -1.7, *d, yaw])
    poses = {k: np.eye(4) for k in range(len(xs))}
    times = {k: dt * k for k in range(len(xs))}
    return t, poses, times


def _axis_err(a, b):
    """Difference between two headings modulo 180 degrees, in degrees."""
    return np.degrees(np.abs(np.angle(np.exp(2j * (np.asarray(a) - b))))) / 2


def test_moving_car_faces_where_it_drives():
    n = 10
    t, poses, times = _track(10 + 5 * 0.5 * np.arange(n), np.full(n, 3.0), np.full(n, np.pi))
    counts = resolve_headings(t, poses, times, taxonomy=TAX)
    assert counts["moving"] > 0
    assert np.allclose(np.cos(t.box3d[:, 6]), 1.0, atol=1e-6)  # +x, the way it moves
    assert not (t.flags & FLAG_HEADING_UNSURE).any()


def test_a_right_angle_glitch_in_a_track_is_turned_back():
    n = 10
    yaws = np.zeros(n)
    yaws[4] = np.pi / 2  # one sparse frame read the car as lying across the road
    t, poses, times = _track(np.full(n, 20.0), np.full(n, 5.0), yaws)
    counts = resolve_headings(t, poses, times, taxonomy=TAX)
    assert counts["axis"] == 1
    assert _axis_err(t.box3d[4, 6], 0.0) < 1.0
    assert t.box3d[4, 3] == pytest.approx(4.4)
    # it never moved: the axis is known, the front is not
    assert (t.flags & FLAG_HEADING_UNSURE).all()


def test_fast_straight_motion_overrules_a_sideways_box():
    n = 10
    t, poses, times = _track(10 + 8 * 0.5 * np.arange(n), np.full(n, -3.0), np.full(n, np.pi / 2))
    resolve_headings(t, poses, times, taxonomy=TAX)
    assert np.allclose(np.cos(t.box3d[:, 6]), 1.0, atol=1e-6)
    assert np.allclose(t.box3d[:, 3], 4.4)


def test_track_takes_one_size_and_fills_a_short_gap():
    xs = [10.0, 12.5, 15.0, 20.0]  # frame 3 missing between 15 and 20
    t = InstanceTable()
    for f, x, length in zip([0, 1, 2, 4], xs, [4.0, 4.6, 4.4, 4.5]):
        t.append(frame_idx=f, class_id=CAR, box=[0, 0, 10, 10], score=0.8, track_id=7,
                 flags=1 << 16, box3d=[x, 4.0, -1.7, length, 1.8, 1.5, 0.0])
    poses = {f: np.eye(4) for f in range(5)}
    times = {f: 0.5 * f for f in range(5)}
    t, counts = refine_tracks_3d(t, poses, times, taxonomy=TAX)
    assert counts["filled"] == 1
    assert np.allclose(t.box3d[:, 3], 4.45)
    filled = np.flatnonzero(t.frame_idx == 3)[0]
    assert t.box3d[filled, 0] == pytest.approx(17.5, abs=0.3)
    assert t.camera_id[filled] == -1


def test_no_gap_is_filled_where_a_box_already_stands():
    t = InstanceTable()
    for f, x in zip([0, 1, 2, 4], [10.0, 12.5, 15.0, 20.0]):
        t.append(frame_idx=f, class_id=CAR, box=[0, 0, 10, 10], score=0.8, track_id=7,
                 flags=1 << 16, box3d=[x, 4.0, -1.7, 4.4, 1.8, 1.5, 0.0])
    # in frame 3 the same car was picked up under another track id
    t.append(frame_idx=3, class_id=CAR, box=[0, 0, 10, 10], score=0.7, track_id=9,
             flags=1 << 16, box3d=[17.6, 4.1, -1.7, 4.4, 1.8, 1.5, 0.0])
    poses = {f: np.eye(4) for f in range(5)}
    times = {f: 0.5 * f for f in range(5)}
    t, counts = refine_tracks_3d(t, poses, times, taxonomy=TAX)
    assert counts["filled"] == 0
    assert (t.frame_idx == 3).sum() == 1


def test_an_unconfirmed_fragment_does_not_block_a_fill():
    t = InstanceTable()
    for f, x in zip([0, 1, 2, 4], [10.0, 12.5, 15.0, 20.0]):
        t.append(frame_idx=f, class_id=CAR, box=[0, 0, 10, 10], score=0.8, track_id=7,
                 flags=1 << 16, box3d=[x, 4.0, -1.7, 4.4, 1.8, 1.5, 0.0])
    # a low-score cluster no camera confirmed, sitting in the gap
    t.append(frame_idx=3, class_id=CAR, box=[0, 0, 10, 10], score=0.05, track_id=-1,
             box3d=[17.4, 4.0, -1.7, 1.2, 0.8, 1.0, 0.0])
    poses = {f: np.eye(4) for f in range(5)}
    times = {f: 0.5 * f for f in range(5)}
    t, counts = refine_tracks_3d(t, poses, times, taxonomy=TAX)
    assert counts["filled"] == 1


def test_kitti_oxts_poses_follow_the_drive(tmp_path):
    from trafiq.io.kitti_raw import read_oxts_poses, read_timestamps

    drive = tmp_path / "drive"
    (drive / "oxts" / "data").mkdir(parents=True)
    (tmp_path / "calib_imu_to_velo.txt").write_text("R: 1 0 0 0 1 0 0 0 1\nT: 0 0 0\n")
    lat0, lon0 = 49.0, 8.4
    per_deg_lon = np.cos(np.radians(lat0)) * np.radians(1.0) * 6378137.0
    for k in range(3):
        # heading north-east would be yaw pi/4; drive east (yaw 0) one metre a frame
        vals = [lat0, lon0 + k / per_deg_lon, 110.0, 0.0, 0.0, 0.0] + [0.0] * 24
        (drive / "oxts" / "data" / f"{k:010d}.txt").write_text(" ".join(map(str, vals)))
    poses = read_oxts_poses(drive, tmp_path)
    assert len(poses) == 3
    assert np.allclose(poses[0], np.eye(4))
    assert poses[2][0, 3] == pytest.approx(2.0, abs=1e-3)
    assert abs(poses[2][1, 3]) < 1e-3
    (drive / "ts.txt").write_text("2011-09-26 13:04:32.335337762\n2011-09-26 13:04:32.438625628\n")
    assert read_timestamps(drive / "ts.txt") == pytest.approx([0.0, 0.1033], abs=1e-4)
