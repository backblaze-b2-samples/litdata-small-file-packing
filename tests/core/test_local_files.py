import hashlib

import pytest


def test_inventory_uses_reusable_file_helpers(tmp_path):
    from b2_dataset_chunks.local_files import (
        discover_files,
        file_signature,
        hash_file,
        inventory,
        open_local_file,
    )

    folder = tmp_path / "input"
    folder.mkdir()
    hidden = folder / ".hidden"
    hidden.mkdir()
    payload = b"original contents"
    (hidden / "sample.bin").write_bytes(payload)
    (folder / "empty").touch()
    paths, hidden_count = discover_files(folder)
    assert paths == [".hidden/sample.bin", "empty"]
    assert hidden_count == 1
    with open_local_file(folder, paths[0]) as file:
        signature = file_signature(file)
        assert hash_file(file) == (len(payload), hashlib.sha256(payload).hexdigest())
        assert file_signature(file) == signature
    progress = []
    files = inventory(folder, paths, progress=lambda count, size: progress.append((count, size)))
    assert files == [
        {"path": ".hidden/sample.bin", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
        {"path": "empty", "size": 0, "sha256": hashlib.sha256(b"").hexdigest()},
    ]
    assert progress == [(1, len(payload)), (2, len(payload))]


def test_safe_open_refuses_parent_traversal(tmp_path):
    from b2_dataset_chunks.local_files import open_local_file
    from b2_dataset_chunks.storage import InputError

    folder = tmp_path / "input"
    folder.mkdir()
    (tmp_path / "outside").touch()
    with pytest.raises(InputError, match="relative file path"), open_local_file(folder, "../outside"):
        pytest.fail("Opened a file outside the input folder")
