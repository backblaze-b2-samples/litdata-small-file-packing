"""An unsafe loader would call a harmless sentinel while reading either file."""

import pickle

import numpy as np
import pytest
import torch
from PIL import Image

from app.service.model import load_checkpoint
from app.service.sensors import decode_files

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


def test_sensor_decoder_rejects_pickled_numpy_object_array(tmp_path, sentinel):
    """Exercise the existing sensor decoder's NumPy load boundary."""
    path = tmp_path / "objects.npy"
    np.save(path, np.array([_SentinelPayload()], dtype=object), allow_pickle=True)
    frame_path = tmp_path / "frame.png"
    Image.new("RGB", (1, 1)).save(frame_path)

    with pytest.raises(ValueError, match="Object arrays cannot be loaded when allow_pickle=False"):
        decode_files(frame_path.read_bytes(), path.read_bytes(), b"{}")

    assert not sentinel
