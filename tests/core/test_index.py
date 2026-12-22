import json

import pytest


@pytest.fixture
def index():
    leaves = [{"type": None, "context": None, "children_spec": []} for _ in range(4)]
    tree = [1, {"type": "builtins.dict", "context": '["path","data","index","checksum"]', "children_spec": leaves}]
    return {
        "config": {
            "compression": None, "compression_level": None, "compression_batch_size": None,
            "ipc_compression": None, "chunk_size": None, "encryption": None, "chunk_bytes": 200,
            "data_format": ["text", "file", "int", "text"], "data_spec": json.dumps(tree),
            "types": {"checksum": "text", "data": "file", "index": "int", "path": "text"},
            "item_loader": "PyTreeLoader",
        },
        "chunks": [{"filename": "chunk-0-0.bin", "chunk_size": 2, "chunk_bytes": 180, "dim": None}],
    }


def test_index_matches_sorted_types_by_leaf_name(index):
    from b2_dataset_chunks.litdata_io import validate_index

    assert validate_index(json.dumps(index).encode(), items=2) == index


@pytest.mark.parametrize("problem", [
    "pickle", "unsafe_tree", "duplicate_leaf", "mismatched_format", "nested_leaf", "unknown_config",
    "wrong_loader", "encrypted", "compression", "chunk_traversal", "duplicate_chunk", "item_count",
    "chunk_size_overflow", "header_too_short", "chunk_byte_overflow", "broken_json", "duplicate_json",
])
def test_rejects_unsafe_or_inconsistent_index(index, problem):
    from b2_dataset_chunks.litdata_io import InvalidIndex, validate_index

    config = index["config"]
    chunk = index["chunks"][0]
    if problem == "pickle":
        config["data_format"][1] = config["types"]["data"] = "pickle"
    elif problem in {"unsafe_tree", "duplicate_leaf", "nested_leaf"}:
        tree = json.loads(config["data_spec"])
        if problem == "unsafe_tree":
            tree[1]["type"] = "example.Constructor"
        elif problem == "duplicate_leaf":
            tree[1]["context"] = '["path","data","index","index"]'
        else:
            tree[1]["children_spec"][0]["type"] = "builtins.list"
        config["data_spec"] = json.dumps(tree)
    elif problem == "mismatched_format":
        config["data_format"].reverse()
    elif problem == "unknown_config":
        config["temporal_schema"] = {}
    elif problem == "wrong_loader":
        config["item_loader"] = "TokensLoader"
    elif problem == "encrypted":
        config["encryption"] = {"algorithm": "anything"}
    elif problem == "compression":
        config["compression"] = "anything"
    elif problem == "chunk_traversal":
        chunk["filename"] = "../chunk-0-0.bin"
    elif problem == "duplicate_chunk":
        index["chunks"].append(chunk)
    elif problem == "item_count":
        chunk["chunk_size"] = 3
    elif problem == "chunk_size_overflow":
        chunk["chunk_size"] = 2**32
    elif problem == "header_too_short":
        chunk["chunk_bytes"] = 5
    elif problem == "chunk_byte_overflow":
        chunk["chunk_bytes"] = 2**32
    body = json.dumps(index).encode()
    if problem == "broken_json":
        body = b'{"config":'
    elif problem == "duplicate_json":
        body = b'{"config":null,' + body[1:]
    with pytest.raises(InvalidIndex, match="LitData index"):
        validate_index(body, items=2)


def test_zero_exit_with_missing_output_is_an_error(tmp_path, monkeypatch):
    from b2_dataset_chunks import optimizer
    from b2_dataset_chunks.litdata_io import InvalidIndex

    class Exited:
        pid = 42

        def wait(self, **kwargs):
            return 0

    monkeypatch.setattr(optimizer.subprocess, "Popen", lambda *a, **k: Exited())
    monkeypatch.setattr(optimizer, "_stop_group", lambda child: None)
    with pytest.raises(InvalidIndex, match="incomplete"):
        optimizer.run_optimizer(
            tmp_path, items=1, chunk_bytes=200, workers=1, quiet=False, raw_bytes=0,
            report=lambda *args: None, note=lambda message: None,
        )


@pytest.mark.parametrize("problem", ["missing", "truncated", "symlink"])
def test_chunk_verification_checks_files_and_sizes(tmp_path, index, problem):
    from b2_dataset_chunks.litdata_io import InvalidIndex, verify_chunks

    chunk = tmp_path / "chunk-0-0.bin"
    if problem == "truncated":
        chunk.write_bytes(b"short")
    if problem == "symlink":
        outside = tmp_path / "outside"
        outside.write_bytes(b"x" * 180)
        chunk.symlink_to(outside)
    with pytest.raises(InvalidIndex, match="chunk"):
        verify_chunks(tmp_path, index)
