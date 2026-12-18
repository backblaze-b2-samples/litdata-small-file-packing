import logging
from itertools import groupby
from statistics import mean

import pytest
import torch

from app.service import model, training


@pytest.fixture
def cpu_training(monkeypatch):
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    monkeypatch.setattr(training, "pick_device", lambda: torch.device("cpu"))
    with torch.random.fork_rng(devices=[]):
        yield
    torch.use_deterministic_algorithms(old_deterministic)
    torch.set_num_threads(old_threads)


@pytest.mark.parametrize("packed_bridge", ["training"], indirect=True)
def test_training_learns_frame_order_from_pixels(packed_bridge, tmp_path, monkeypatch, cpu_training):
    bridge = packed_bridge
    train_episodes, held_out_episodes = training.split_episodes(bridge.manifest, seed=7)
    assert train_episodes and held_out_episodes and train_episodes.isdisjoint(held_out_episodes)
    assert train_episodes | held_out_episodes == {frame["episode"] for frame in bridge.manifest}

    frame_count = 0
    original = model.FrameOrderNet.forward

    def pixels_only(self, left, right):
        nonlocal frame_count
        assert isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
        assert left.shape == right.shape and left.ndim == 4 and left.shape[1] == 3
        assert left.device.type == right.device.type == "cpu"
        frame_count += left.shape[0]
        return original(self, left, right)

    monkeypatch.setattr(model.FrameOrderNet, "forward", pixels_only)
    result = training.train(
        bridge.dataset, 1, cache_dir=tmp_path / "train", workdir=tmp_path,
        manifest=bridge.manifest, batch_size=8, max_steps=24, seed=7,
    )
    assert result["train_samples"] > 0 and result["held_out_samples"] > 0
    assert frame_count == result["train_samples"] + result["held_out_samples"]
    losses = [loss for _, loss in result["losses"]]
    first, last = mean(losses[:4]), mean(losses[-4:])
    accuracy = result["held_out_accuracy"]
    logging.getLogger(__name__).info(
        "Frame-order fixture first_window=%.6f last_window=%.6f held_out_accuracy=%.3f train_pairs=%d held_out_pairs=%d",
        first, last, accuracy, result["train_samples"], result["held_out_samples"],
    )
    assert first > last
    assert accuracy > 0.75

    checkpoint = result["checkpoint_path"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored, config = model.load_checkpoint(str(checkpoint))
    assert config["steps"] == 24
    for key, weight in restored.state_dict().items():
        torch.testing.assert_close(weight, saved["state_dict"][key])


def test_pairs_have_both_orientations_within_each_episode():
    frames = [
        {"episode": episode, "step": step}
        for episode in ("first", "second", "held-out")
        for step in range(12)
    ]
    pairs = list(training.frame_pairs(iter(frames), {"first", "second"}))
    assert {a["episode"] for a, _, _ in pairs} == {"first", "second"}
    for (a, b, label), (reverse_a, reverse_b, reverse_label) in zip(pairs[::2], pairs[1::2], strict=True):
        assert a["episode"] == b["episode"]
        assert b["step"] - a["step"] >= 5
        assert (reverse_a, reverse_b) == (b, a)
        assert (label, reverse_label) == (1, 0)


@pytest.mark.parametrize("packed_bridge", ["training"], indirect=True)
def test_training_requires_two_eligible_episodes(packed_bridge, tmp_path, cpu_training):
    bridge = packed_bridge
    _, first_episode = next(iter(groupby(bridge.manifest, key=lambda frame: frame["episode"])))
    with pytest.raises(ValueError, match="at least two episodes"):
        training.train(
            bridge.dataset, 1, cache_dir=tmp_path / "train", workdir=tmp_path,
            manifest=list(first_episode),
        )
    assert bridge.requests == [("GET", bridge.index_key)]
