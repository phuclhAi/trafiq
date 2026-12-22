"""KITTI raw import: calibration composition and tracklet parsing."""

import numpy as np
import pytest

from trafiq.io.kitti_raw import read_calibration, read_tracklets
from trafiq.taxonomy import default_taxonomy

TRACKLETS = """<?xml version="1.0" encoding="UTF-8" standalone="yes" ?>
<!DOCTYPE boost_serialization>
<boost_serialization signature="serialization::archive" version="9">
<tracklets class_id="0" tracking_level="0" version="0">
  <count>2</count>
  <item_version>1</item_version>
  <item class_id="1" tracking_level="0" version="1">
    <objectType>Car</objectType>
    <h>1.5</h><w>1.6</w><l>3.9</l>
    <first_frame>2</first_frame>
    <poses class_id="2" tracking_level="0" version="0">
      <count>2</count>
      <item_version>2</item_version>
      <item class_id="3" tracking_level="0" version="2">
        <tx>10.0</tx><ty>-2.0</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>0.5</rz>
        <state>1</state><occlusion>1</occlusion><occlusion_kf>1</occlusion_kf>
        <truncation>0</truncation><amt_occlusion>-1</amt_occlusion>
        <amt_occlusion_kf>-1</amt_occlusion_kf><amt_border_l>-1</amt_border_l>
        <amt_border_r>-1</amt_border_r><amt_border_kf>-1</amt_border_kf>
      </item>
      <item>
        <tx>11.0</tx><ty>-2.0</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>0.5</rz>
        <state>1</state><occlusion>0</occlusion><occlusion_kf>0</occlusion_kf>
        <truncation>2</truncation><amt_occlusion>-1</amt_occlusion>
        <amt_occlusion_kf>-1</amt_occlusion_kf><amt_border_l>-1</amt_border_l>
        <amt_border_r>-1</amt_border_r><amt_border_kf>-1</amt_border_kf>
      </item>
    </poses>
    <finished>1</finished>
  </item>
  <item>
    <objectType>Tram</objectType>
    <h>3.5</h><w>2.5</w><l>16</l>
    <first_frame>0</first_frame>
    <poses><count>1</count><item_version>2</item_version>
      <item><tx>30</tx><ty>5</ty><tz>-1.7</tz><rx>0</rx><ry>0</ry><rz>0</rz>
        <state>1</state><occlusion>0</occlusion><occlusion_kf>0</occlusion_kf>
        <truncation>0</truncation><amt_occlusion>-1</amt_occlusion>
        <amt_occlusion_kf>-1</amt_occlusion_kf><amt_border_l>-1</amt_border_l>
        <amt_border_r>-1</amt_border_r><amt_border_kf>-1</amt_border_kf></item>
    </poses>
    <finished>1</finished>
  </item>
</tracklets>
</boost_serialization>
"""


def test_tracklets_map_classes_frames_and_drop_out_of_image(tmp_path):
    p = tmp_path / "tracklet_labels.xml"
    p.write_text(TRACKLETS, encoding="utf-8")
    tax = default_taxonomy()
    gt = read_tracklets(p, tax)
    # the tram has no taxonomy class; the car's second pose is out of image
    assert len(gt) == 1
    assert tax[int(gt.class_id[0])].name == "car"
    assert gt.frame_idx[0] == 2
    assert gt.box3d[0] == pytest.approx([10.0, -2.0, -1.7, 3.9, 1.6, 1.5, 0.5])
    assert len(read_tracklets(p, tax, keep_out_of_image=True)) == 2


def test_calibration_folds_the_camera_baseline_into_the_extrinsics(tmp_path):
    (tmp_path / "calib_velo_to_cam.txt").write_text(
        "calib_time: 15-Mar-2012 11:37:16\n"
        "R: 0 -1 0 0 0 -1 1 0 0\nT: 0.1 -0.2 -0.3\n", encoding="utf-8")
    (tmp_path / "calib_cam_to_cam.txt").write_text(
        "R_rect_00: 1 0 0 0 1 0 0 0 1\n"
        "S_rect_02: 1242 375\n"
        "P_rect_02: 700 0 600 45 0 700 180 -0.3 0 0 1 0.003\n", encoding="utf-8")
    cal = read_calibration(tmp_path, camera=2)
    assert cal.image_size == (1242, 375)
    # K @ lidar2cam[:3] must reproduce P_rect @ R_rect @ Tr exactly
    tr = np.eye(4)
    tr[:3, :3] = np.array([0, -1, 0, 0, 0, -1, 1, 0, 0], float).reshape(3, 3)
    tr[:3, 3] = [0.1, -0.2, -0.3]
    P = np.array([700, 0, 600, 45, 0, 700, 180, -0.3, 0, 0, 1, 0.003], float).reshape(3, 4)
    assert np.allclose(cal.P, P @ tr, atol=1e-9)
