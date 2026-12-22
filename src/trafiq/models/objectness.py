"""Learned objectness for LiDAR clusters: road user, or background?

On real scans the geometric labeler finds the vehicles but also proposes every
wall, hedge and pole beside the road: on KITTI raw about six of every seven
proposals are background. Size cannot separate them, because the top beam
cuts a facade at the height of a truck. How the returns are arranged can, so a
small network scores `cluster_features` and its probability becomes the
proposal's detection score.

It is deliberately tiny - one hidden layer, numpy only, weights in a JSON file
- so trafiq keeps its numpy+pillow footprint and the model can be retrained
on a laptop from reviewed labels (`trafiq train-objectness`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

BUILTIN = Path(__file__).with_name("objectness_kitti.json")


@dataclass
class ObjectnessModel:
    feature_names: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: float
    meta: dict = field(default_factory=dict)

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(np.asarray(x, dtype=np.float64)) - self.mean) / self.std
        h = np.tanh(z @ self.w1 + self.b1)
        return 1.0 / (1.0 + np.exp(-(h @ self.w2 + self.b2)))

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.write_text(json.dumps({
            "feature_names": list(self.feature_names),
            "mean": self.mean.tolist(), "std": self.std.tolist(),
            "w1": self.w1.tolist(), "b1": self.b1.tolist(),
            "w2": self.w2.tolist(), "b2": float(self.b2), "meta": self.meta,
        }, indent=1), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> ObjectnessModel:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        arr = lambda k: np.asarray(d[k], dtype=np.float64)  # noqa: E731
        return cls(tuple(d["feature_names"]), arr("mean"), arr("std"), arr("w1"),
                   arr("b1"), arr("w2"), float(d["b2"]), d.get("meta", {}))


@lru_cache(maxsize=8)
def load_objectness(spec: str) -> ObjectnessModel:
    """`builtin` for the shipped KITTI model, otherwise a path to a JSON file."""
    from trafiq.labeling.pointcloud import FEATURE_NAMES

    model = ObjectnessModel.load(BUILTIN if spec == "builtin" else spec)
    if tuple(model.feature_names) != tuple(FEATURE_NAMES):
        raise ValueError(
            f"objectness model {spec!r} was trained on features {model.feature_names}, "
            f"this trafiq computes {FEATURE_NAMES}; retrain it with `trafiq train-objectness`"
        )
    return model


def train(
    x: np.ndarray,
    y: np.ndarray,
    feature_names: tuple[str, ...],
    *,
    hidden: int = 32,
    epochs: int = 300,
    lr: float = 0.01,
    l2: float = 1e-4,
    batch: int = 2048,
    seed: int = 0,
    meta: dict | None = None,
) -> ObjectnessModel:
    """Fit the network with Adam on a class-balanced cross-entropy."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    z = (x - mean) / std
    n, f = z.shape
    # positives are the minority on real scans; balance so the model does not
    # learn "always background"
    pos = max(y.mean(), 1e-6)
    sw = np.where(y > 0.5, 0.5 / pos, 0.5 / max(1.0 - pos, 1e-6))

    params = {
        "w1": rng.normal(0, 1.0 / np.sqrt(f), (f, hidden)), "b1": np.zeros(hidden),
        "w2": rng.normal(0, 1.0 / np.sqrt(hidden), hidden), "b2": np.zeros(1),
    }
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    step = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            zb, yb, wb = z[idx], y[idx], sw[idx]
            h = np.tanh(zb @ params["w1"] + params["b1"])
            p = 1.0 / (1.0 + np.exp(-(h @ params["w2"] + params["b2"][0])))
            g_out = wb * (p - yb) / len(idx)
            grads = {
                "w2": h.T @ g_out + l2 * params["w2"],
                "b2": np.array([g_out.sum()]),
            }
            g_h = np.outer(g_out, params["w2"]) * (1.0 - h**2)
            grads["w1"] = zb.T @ g_h + l2 * params["w1"]
            grads["b1"] = g_h.sum(axis=0)
            step += 1
            for k in params:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                mh = m[k] / (1 - 0.9**step)
                vh = v[k] / (1 - 0.999**step)
                params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
    return ObjectnessModel(tuple(feature_names), mean, std, params["w1"], params["b1"],
                           params["w2"], float(params["b2"][0]), dict(meta or {}))


def collect(dataset, cfg=None, taxonomy=None, *, margin: float = 0.5,
            all_around: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(features, labels) for the proposals of a labeled dataset.

    A proposal is an object when the centre of its observed box lies within
    `margin` of a ground-truth footprint in the same frame. By default only
    proposals inside the primary camera's view count: KITTI-style ground truth
    covers that view only, so a car behind the vehicle is unlabeled, not
    background. `all_around` uses every proposal, for 360-degree ground truth
    such as nuScenes.
    """
    from dataclasses import replace

    from trafiq.labeling.pointcloud import ClusterConfig, propose_boxes3d

    cfg = replace(cfg or ClusterConfig(), objectness=None)
    gt = dataset.ground_truth
    if gt is None:
        raise ValueError(f"{dataset.name} has no ground_truth.npz to learn from")
    xs, ys = [], []
    for fr in dataset:
        pts = dataset.load_points(fr)
        if pts is None or (fr.calib is None and not all_around):
            continue
        props = propose_boxes3d(pts, cfg, taxonomy)
        if not props:
            continue
        obs = np.stack([p.observed_box3d for p in props])
        if all_around:
            seen = np.ones(len(obs), dtype=bool)
        else:
            centre = np.c_[obs[:, :2], obs[:, 2] + obs[:, 5] / 2.0, np.ones(len(obs))]
            uvw = centre @ fr.calib.P.T
            depth = uvw[:, 2]
            u = uvw[:, 0] / np.maximum(depth, 1e-6)
            v = uvw[:, 1] / np.maximum(depth, 1e-6)
            seen = (depth > 1.0) & (u >= 0) & (u < fr.width) & (v >= 0) & (v < fr.height)
        g = gt.box3d[gt.frame_idx == fr.index]
        label = np.zeros(len(props), dtype=bool)
        for b in g:
            c, s = np.cos(-b[6]), np.sin(-b[6])
            d = obs[:, :2] - b[:2]
            lx = c * d[:, 0] - s * d[:, 1]
            ly = s * d[:, 0] + c * d[:, 1]
            label |= (np.abs(lx) <= b[3] / 2 + margin) & (np.abs(ly) <= b[4] / 2 + margin)
        xs.append(np.stack([p.features for p in props])[seen])
        ys.append(label[seen])
    return np.concatenate(xs), np.concatenate(ys).astype(np.float64)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability that a random object outscores a random background cluster."""
    score = np.asarray(score, dtype=np.float64)
    label = np.asarray(label) > 0.5
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if not n_pos or not n_neg:
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, ranks) / cnt)[inv]  # average ranks over ties
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
