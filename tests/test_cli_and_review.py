"""Config loading, the review server, and the shard format."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from trafiq.io.synthetic import SceneConfig, SyntheticScene
from trafiq.labeling.stages import PipelineSpec
from trafiq.taxonomy import default_taxonomy


@pytest.fixture(scope="module")
def labeled(tmp_path_factory):
    """A tiny dataset with auto-labels on disk."""
    from trafiq.io.dataset import Dataset
    from trafiq.labeling.stages import build_pipeline

    root = tmp_path_factory.mktemp("rv")
    SyntheticScene(SceneConfig(n_frames=2, n_vehicles=14, seed=11)).write(root)
    ds = Dataset.from_directory(root)
    pipe = build_pipeline(PipelineSpec(detector3d="lidar_cluster"),
                          default_taxonomy(), has_points=True)
    table = pipe.collect(ds.contexts(num_workers=2))
    table.to_npz(root / "labels.npz")
    return root


# ---------------------------------------------------------------------------
# Pipeline config
# ---------------------------------------------------------------------------


def test_shipped_configs_load():
    from pathlib import Path

    for name in ("lidar_only", "yolo_sam", "openvocab"):
        p = Path("configs") / f"{name}.yaml"
        if not p.exists():
            pytest.skip("configs/ not present in this checkout")
        spec = PipelineSpec.from_yaml(p)
        assert spec.detector2d or spec.detector3d


def test_config_rejects_unknown_keys(tmp_path):
    """A typo must fail loudly, not silently change what the job does."""
    p = tmp_path / "bad.yaml"
    p.write_text("detecter2d: yolo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        PipelineSpec.from_yaml(p)


def test_config_rejects_unknown_cluster_keys(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("cluster:\n  voxel_sizes: 0.3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown cluster keys"):
        PipelineSpec.from_yaml(p)


def test_config_roundtrips_cluster_settings(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "detector3d: lidar_cluster\n"
        "cluster:\n"
        "  cluster_method: voxel\n"
        "  min_points: 25\n"
        "  sensor_origin: [0.0, 0.0, 2.1]\n",
        encoding="utf-8",
    )
    spec = PipelineSpec.from_yaml(p)
    assert spec.cluster.cluster_method == "voxel"
    assert spec.cluster.min_points == 25
    assert spec.cluster.sensor_origin == (0.0, 0.0, 2.1)


# ---------------------------------------------------------------------------
# Review server
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def server(labeled):
    from trafiq.review.server import ReviewState, _make_handler

    state = ReviewState(labeled, labeled / "labels.npz", default_taxonomy())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.2)
    yield f"http://127.0.0.1:{port}", state
    srv.shutdown()
    srv.server_close()


def _get(base, path):
    return urllib.request.urlopen(base + path, timeout=10).read()


def _post(base, path, obj):
    req = urllib.request.Request(
        base + path, data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def test_review_serves_page(server):
    base, _ = server
    body = _get(base, "/")
    assert b"<html" in body.lower()
    assert b"review queue" in body


def test_review_meta_and_queue(server):
    base, state = server
    meta = json.loads(_get(base, "/api/meta"))
    assert len(meta["classes"]) == len(default_taxonomy())
    assert meta["stats"]["total"] == len(state.table)
    q = json.loads(_get(base, "/api/queue?limit=5"))
    assert 0 < len(q["items"]) <= 5
    # queue is ordered worst-first
    unc = [i["uncertainty"] for i in q["items"]]
    assert unc == sorted(unc, reverse=True) or len(set(unc)) < len(unc)


def test_review_renders_a_frame(server):
    base, _ = server
    img = _get(base, "/img/0")
    assert img[:2] == b"\xff\xd8"  # JPEG SOI


def test_review_verdict_changes_state(server):
    base, state = server
    q = json.loads(_get(base, "/api/queue?limit=3"))
    row = q["items"][0]["row"]
    res = _post(base, "/api/verdict", {"row": row, "verdict": "accept"})
    assert res["ok"]
    assert state.decisions[row] == "accept"


def test_review_reclass_updates_the_table(server):
    base, state = server
    q = json.loads(_get(base, "/api/queue?limit=3"))
    row = q["items"][-1]["row"]
    _post(base, "/api/verdict", {"row": row, "verdict": "reclass", "class": "bus"})
    assert int(state.table.class_id[row]) == default_taxonomy()["bus"].id


def test_review_save_drops_rejected(server, labeled):
    from trafiq.core.types import InstanceTable

    base, state = server
    q = json.loads(_get(base, "/api/queue?limit=40"))
    reject = [i["row"] for i in q["items"][:3]]
    for r in reject:
        _post(base, "/api/verdict", {"row": r, "verdict": "reject"})
    before = len(state.table)
    res = _post(base, "/api/save", {})
    saved = InstanceTable.from_npz(res["path"])
    assert len(saved) == before - len(reject)
    assert saved.meta.get("reviewed") is True


def test_review_unknown_route_404s(server):
    base, _ = server
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(base, "/nope")
    assert e.value.code == 404


# ---------------------------------------------------------------------------
# Shards
# ---------------------------------------------------------------------------


def test_shard_writer_rolls_over(tmp_path):
    from trafiq.io.shards import ShardSet, ShardWriter

    blob = b"x" * 4096
    with ShardWriter(tmp_path, max_bytes=8192) as w:
        for i in range(10):
            w.write(f"k{i}", blob)
        paths = list(w.paths)
    assert len(paths) > 1
    with ShardSet(paths) as ss:
        assert len(ss) == 10
        assert bytes(ss.read("k7")) == blob


def test_shard_sequential_order_matches_write_order(tmp_path):
    from trafiq.io.shards import ShardSet, ShardWriter

    with ShardWriter(tmp_path) as w:
        for i in range(20):
            w.write(f"k{i}", f"v{i}".encode())
        paths = list(w.paths)
    with ShardSet(paths) as ss:
        keys = [rec.key for rec, _ in ss.iter_sequential()]
    assert keys == [f"k{i}" for i in range(20)]


def test_pack_directory(tmp_path):
    from trafiq.io.shards import ShardSet, pack_directory

    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    (src / "a" / "one.bin").write_bytes(b"1234")
    (src / "two.bin").write_bytes(b"5678")
    paths = pack_directory(src, tmp_path / "out")
    with ShardSet(paths) as ss:
        assert set(ss.keys()) == {"a/one.bin", "two.bin"}
        assert bytes(ss.read("a/one.bin")) == b"1234"


def test_empty_directory_raises(tmp_path):
    from trafiq.io.shards import pack_directory

    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        pack_directory(tmp_path / "empty", tmp_path / "out")
