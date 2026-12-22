"""Learned objectness: features, training, persistence."""

import numpy as np
import pytest

from trafiq.labeling.pointcloud import FEATURE_NAMES, cluster_features, fit_oriented_box
from trafiq.models.objectness import ObjectnessModel, auroc, load_objectness, train


def _wall(rng):
    # a facade 15 m to the side: vertical plane, cut at the top beam
    x = rng.uniform(10, 16, 600)
    z = rng.uniform(-1.6, 0.5, 600)
    return np.c_[x, np.full(600, 8.0) + rng.normal(0, 0.02, 600), z, rng.uniform(0, 0.3, 600)]


def _car(rng):
    # an L of two faces seen from behind and the side, roof below the sensor
    a = np.c_[rng.uniform(10, 14.4, 300), np.full(300, 3.0), rng.uniform(-1.6, -0.3, 300)]
    b = np.c_[np.full(150, 10.0), rng.uniform(3.0, 4.8, 150), rng.uniform(-1.6, -0.3, 150)]
    xyz = np.r_[a, b] + rng.normal(0, 0.02, (450, 3))
    return np.c_[xyz, rng.uniform(0.2, 0.9, 450)]


def test_features_tell_a_wall_from_a_car():
    rng = np.random.default_rng(0)
    feats = {}
    for name, pts in (("wall", _wall(rng)), ("car", _car(rng))):
        box = fit_oriented_box(pts[:, :3], ground_z=-1.73)
        feats[name] = dict(zip(FEATURE_NAMES, cluster_features(pts, box, -1.73, (0, 0, 0),
                                                                frame_intensity=0.3)))
    assert len(FEATURE_NAMES) == len(cluster_features(_car(rng), np.array([12, 4, -1.7, 4, 2, 1.4, 0]), -1.73))
    assert feats["wall"]["planarity"] > feats["car"]["planarity"]
    assert feats["wall"]["max_elevation_deg"] > 0 > feats["car"]["max_elevation_deg"]


def test_training_learns_and_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2000, len(FEATURE_NAMES)))
    y = (x[:, 7] - x[:, 10] > 0.3).astype(float)
    model = train(x, y, FEATURE_NAMES, epochs=40)
    assert auroc(model.predict(x), y) > 0.95
    path = model.save(tmp_path / "m.json")
    again = ObjectnessModel.load(path)
    assert np.allclose(again.predict(x[:50]), model.predict(x[:50]))
    assert load_objectness(str(path)).feature_names == FEATURE_NAMES


def test_model_for_other_features_is_refused(tmp_path):
    model = train(np.random.default_rng(2).normal(size=(200, 3)), np.r_[np.ones(100), np.zeros(100)],
                  ("a", "b", "c"), epochs=2)
    path = model.save(tmp_path / "old.json")
    with pytest.raises(ValueError, match="retrain"):
        load_objectness(str(path))


def test_auroc_handles_ties_and_extremes():
    assert auroc(np.array([0.1, 0.9]), np.array([0, 1])) == 1.0
    assert auroc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5
