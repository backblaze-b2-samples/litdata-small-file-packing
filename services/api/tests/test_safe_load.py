"""Reject unsafe formats before deserialization."""

import json
import pickle

import numpy as np
import pytest
import torch

from app.service import benchmark, streaming, training
from app.service.model import load_checkpoint

_sentinel_calls: list[bool] = []


def _sentinel():
    _sentinel_calls.append(True)


class _SentinelPayload:
    def __reduce__(self):
        return _sentinel, ()


@pytest.fixture
def sentinel():
    _sentinel_calls.clear()
    return _sentinel_calls


def test_checkpoint_rejects_pickled_payload(tmp_path, sentinel):
    path = tmp_path / "checkpoint.pt"
    torch.save({"state_dict": {}, "config": _SentinelPayload()}, path)

    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        load_checkpoint(str(path))

    assert not sentinel


def test_checkpoint_refuses_legacy_training_weights(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"state_dict": {}, "config": {"steps": 5}}, path)
    with pytest.raises(ValueError, match="behavior cloning checkpoint"):
        load_checkpoint(str(path))


def test_safe_numpy_load_rejects_pickled_object_array(tmp_path, sentinel):
    """Retain the safe NumPy load regression for object arrays."""
    path = tmp_path / "objects.npy"
    np.save(path, np.array([_SentinelPayload()], dtype=object), allow_pickle=True)

    with pytest.raises(ValueError, match="Object arrays cannot be loaded when allow_pickle=False"):
        np.load(path, allow_pickle=False)

    assert not sentinel


@pytest.fixture(params=["pickle", "graph", "unknown"])
def pickle_index(packed_bridge, request):
    bucket, key = packed_bridge.bucket, packed_bridge.index_key
    index = json.loads(bucket.objects[key])
    index["config"]["data_format"][13] = request.param
    index["config"]["types"]["state_0"] = request.param
    bucket.put_json(key, index)
    return packed_bridge


@pytest.mark.parametrize("path", ["inspector", "benchmark", "training"])
def test_disallowed_index_never_constructs_dataset(path, pickle_index, tmp_path, monkeypatch, sentinel):
    constructions = []

    def construct(*args, **kwargs):
        constructions.append(True)
        raise AssertionError("StreamingDataset was constructed from an unsafe index")

    monkeypatch.setattr(streaming.StreamingDataset, "__init__", construct)
    monkeypatch.setattr(pickle, "loads", lambda *_args, **_kwargs: _sentinel())
    did, manifest = pickle_index.dataset, pickle_index.manifest
    with pytest.raises(RuntimeError, match="LitData index"):
        if path == "inspector":
            streaming.read_item(did, 1, 0)
        elif path == "benchmark":
            benchmark.run_benchmark(did, 1, manifest, items=None, num_workers=0)
        else:
            training.train(did, 1, cache_dir=tmp_path / "train", workdir=tmp_path, manifest=manifest)
    assert not constructions
    assert not sentinel
    assert pickle_index.requests == [("GET", pickle_index.index_key)]


@pytest.mark.parametrize("change", ["graph", "object", "tree", "fields", "path", "oversize", "malformed", "missing"])
def test_index_guard_fails_closed(packed_bridge, change, tmp_path):
    path = tmp_path / "index.json"
    index = json.loads(packed_bridge.bucket.objects[packed_bridge.index_key])
    if change in ("graph", "object"):
        index["config"]["data_format"][0] = change
    elif change == "tree":
        tree = json.loads(index["config"]["data_spec"])
        tree[1]["children_spec"][0]["type"] = "other.CustomType"
        index["config"]["data_spec"] = json.dumps(tree)
    elif change == "fields":
        del index["config"]["types"]["image_0"]
    elif change == "path":
        index["chunks"][0]["filename"] = "../chunk-0-0.bin"
    if change not in ("missing", "oversize", "malformed"):
        path.write_text(json.dumps(index))
    elif change == "oversize":
        with path.open("wb") as body:
            body.truncate(40 * 1024 * 1024)
    elif change == "malformed":
        path.write_text("{")
    with pytest.raises(RuntimeError, match="LitData index"):
        streaming.validate_index(path)


def test_rlds_index_schema_explicitly_allows_scalar_float():
    from app.types.bridgedata import BRIDGE_ITEM_SCHEMA

    assert BRIDGE_ITEM_SCHEMA.get("state_0") == BRIDGE_ITEM_SCHEMA.get("action_6") == "float"
