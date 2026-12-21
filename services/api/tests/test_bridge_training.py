from hashlib import sha256
from io import BytesIO
from itertools import combinations

import numpy as np
import pytest
import torch
from PIL import Image

from app.service import bridge_steps, model, streaming, training


@pytest.fixture
def cpu_training(monkeypatch):
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    monkeypatch.setattr(training, "pick_device", lambda: torch.device("cpu"))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        yield
    torch.use_deterministic_algorithms(old_deterministic)
    torch.set_num_threads(old_threads)


def test_split_is_deterministic_and_disjoint():
    manifest = [{"episode": str(i), "step": step} for i in range(10) for step in range(8)]
    split = training.split_episodes(manifest, seed=7)
    assert len(split) == 3, "Training requires independent fit, validation and held-out episode splits"
    assert split == training.split_episodes(list(reversed(manifest)), seed=7)
    assert [len(group) for group in split] == [7, 1, 2]
    assert all(a.isdisjoint(b) for a, b in combinations(split, 2))
    assert set.union(*split) == {entry["episode"] for entry in manifest}


def test_split_requires_three_episodes():
    manifest = [{"episode": str(i), "step": step} for i in range(2) for step in range(8)]
    with pytest.raises(ValueError, match="at least three episodes"):
        training.split_episodes(manifest, seed=7)


def test_fit_statistics_reports_the_steps_it_has_checked():
    groups = {"fit": {"a"}, "validation": {"b"}, "held_out": {"c"}}
    steps = [
        {"episode": "abc"[i % 3], "camera_slots": [0], "state": [0.0] * 7, "action": [float(i % 2)] * 7}
        for i in range(70)
    ]
    checked: list[int] = []
    training._fit_statistics(iter(steps), groups, on_checked=checked.append)
    assert checked == [training.CHECK_TICK, 2 * training.CHECK_TICK]


def _train(bridge, workdir, **options):
    return training.train(
        bridge.dataset, 1, cache_dir=workdir / "cache", workdir=workdir,
        manifest=bridge.manifest, batch_size=16, max_steps=200, seed=7, **options,
    )


def _ordered_steps(bridge, path):
    return streaming.open_dataset(bridge.dataset, 1, path)


def test_instruction_vocab_uses_only_eligible_fit_steps():
    entries = [
        {"episode": "fit", "instruction": "  OPEN-the Drawer!", "cameras": [{"slot": 0}]},
        {"episode": "fit", "instruction": "", "cameras": [{"slot": 0}]},
        {"episode": "fit", "instruction": "excluded image", "cameras": [{"slot": 1}]},
        {"episode": "held", "instruction": "held out", "cameras": [{"slot": 0}]},
    ]
    vocab = training._instruction_vocab(entries, {"fit"})
    assert vocab == {"drawer": 2, "open": 3, "the": 4}
    assert model.encode_instruction("Drawer, mystery!", vocab) == [2, 0]
    assert model.encode_instruction(" _ ", vocab) == [1]


def test_instruction_vocabulary_and_tokens_are_bounded():
    entries = [
        {"episode": "fit", "instruction": f"word{i}", "cameras": [{"slot": 0}]}
        for i in range(4100)
    ]
    vocab = training._instruction_vocab(entries, {"fit"})
    assert len(vocab) == 4096
    assert model.encode_instruction("word4096", vocab) == [0]
    assert len(model.encode_instruction("word1 " * 1000, vocab)) == 64
    assert model.encode_instruction("long" * 1000, vocab) == [0]


def test_instruction_pooling_averages_words_and_ignores_padding():
    net = model.BehaviorCloningNet(4)
    with torch.no_grad():
        net.instruction_embedding.weight[1:].copy_(torch.tensor([[8.0], [2.0], [4.0]]).expand(-1, 32))
    features = []
    with torch.no_grad():
        handle = net.head.register_forward_pre_hook(lambda _, args: features.append(args[0][:, -32:]))
        try:
            net(torch.zeros(3, 3, 64, 64), torch.zeros(3, 7), torch.tensor([[2, 3], [2, -1], [1, -1]]))
        finally:
            handle.remove()
    assert torch.equal(features[0], torch.tensor([[3.0], [2.0], [8.0]]).expand(-1, 32))


def test_checkpoint_rejects_invalid_instruction_ids(tmp_path):
    path = tmp_path / "invalid.pt"
    model.save_checkpoint(model.BehaviorCloningNet(), str(path), {
        "task": "behavior_cloning", "instruction_vocabulary": {"open": 10000},
    })
    with pytest.raises(ValueError, match="instruction vocabulary"):
        model.load_checkpoint(str(path))


def test_training_rejects_manifest_instruction_mismatch():
    entry = {"index": 0, "episode": "fit", "step": 0, "checksum": "digest", "instruction": "open"}
    step = {**entry, "sha256": "digest", "checksum_ok": True, "instruction": "close"}
    with pytest.raises(ValueError, match="does not match the BridgeData manifest"):
        list(training._validated_steps([step], [entry]))


@pytest.mark.parametrize("packed_bridge", ["training"], indirect=True)
def test_training_learns_actions_and_reports_independent_held_out_metrics(packed_bridge, tmp_path, cpu_training):
    bridge = packed_bridge
    result = _train(bridge, tmp_path / "run")
    assert result.get("task") == "behavior_cloning"
    assert result["inputs"] == ["image_0", "state", "instruction"]
    assert result["excluded_no_primary_view"] == 10
    assert result["split_counts"] == {
        "fit": {"episodes": 7, "eligible_steps": 112},
        "validation": {"episodes": 1, "eligible_steps": 16},
        "held_out": {"episodes": 2, "eligible_steps": 32},
    }
    assert result["held_out_mse"] <= 0.5 * result["baseline_mse"]
    assert result["held_out_gripper_accuracy"] >= 0.9
    assert len(result["train_loss_curve"]) == len(result["validation_loss_curve"])
    assert result["selected_epoch"] == min(result["validation_loss_curve"], key=lambda p: p["loss"])["epoch"]

    restored, config = model.load_checkpoint(str(result["checkpoint_path"]))
    restored.eval()
    assert config["split_seed"] == 7
    assert config["selected_epoch"] == result["selected_epoch"]
    vocabulary = config["instruction_vocabulary"]
    assert vocabulary == {word: index for index, word in enumerate(
        ["caf\u00e9", "cloth", "cup", "fold", "pick", "the", "up"], start=2,
    )}
    normal = {key: torch.tensor(values) for key, values in config["normalization"].items()}
    assert normal["action_mean"].tolist() == pytest.approx([1.5, -1.5, 0, 1.5, 0, 2, 0.5])
    assert normal["action_std"][5] > 0
    assert torch.isfinite((torch.tensor(2.0) - normal["action_mean"][5]) / normal["action_std"][5])

    _, _, held_out = training.split_episodes(bridge.manifest, seed=7)
    original, states, expected, instructions = [], [], [], []
    for step in _ordered_steps(bridge, tmp_path / "independent"):
        if step["episode"] in held_out and 0 in step["camera_slots"]:
            with Image.open(BytesIO(step["image_0"])) as image:
                resized = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                original.append(np.asarray(resized).transpose(2, 0, 1))
            states.append(step["state"])
            expected.append(step["action"])
            instructions.append(torch.tensor(model.encode_instruction(step["instruction"], vocabulary)))
    assert sum(ids.tolist() == [model.EMPTY_TOKEN_ID] for ids in instructions) == 2
    with torch.inference_mode():
        images = torch.tensor(np.stack(original), dtype=torch.float32) / 255
        state = (torch.tensor(states) - normal["state_mean"]) / normal["state_std"]
        ids = torch.nn.utils.rnn.pad_sequence(instructions, batch_first=True, padding_value=model.PADDING_TOKEN_ID)
        prediction = restored(images, state, ids) * normal["action_std"] + normal["action_mean"]
    target = torch.tensor(expected)
    mse = (prediction - target).square().mean(dim=0)
    accuracy = ((prediction[:, 6] >= 0.5) == (target[:, 6] >= 0.5)).float().mean().item()
    assert result["held_out_mse_by_dimension"] == pytest.approx(mse.tolist(), abs=1e-6)
    assert result["held_out_mse"] == pytest.approx(mse.mean().item(), abs=1e-6)
    assert result["held_out_gripper_accuracy"] == accuracy
    # Uniform independent state and brightness each have variance 1.25.
    baseline = [2.5, 2.5, 1.25, 1.25, 5.0, 0.0, 0.25]
    assert result["baseline_mse_by_dimension"] == pytest.approx(baseline)
    assert result["baseline_mse"] == pytest.approx(sum(baseline) / 7)
    assert result["baseline_gripper_accuracy"] == 0.5


@pytest.mark.parametrize("packed_bridge", ["training"], indirect=True)
def test_checkpoint_keeps_earlier_best_epoch(packed_bridge, tmp_path, monkeypatch, cpu_training):
    weights = []
    validation = iter([1.0, 0.25, 0.5, 0.75, 1.0])

    def validation_loss(net, *_args):
        weights.append({key: tensor.clone() for key, tensor in net.state_dict().items()})
        return next(validation)

    monkeypatch.setattr(training, "_validation_loss", validation_loss, raising=False)
    result = _train(packed_bridge, tmp_path / "run")
    assert result.get("selected_epoch") == 2
    assert len(weights) == 5
    payload = torch.load(result["checkpoint_path"], map_location="cpu", weights_only=True)
    assert payload["config"]["selected_epoch"] == 2
    for key, tensor in payload["state_dict"].items():
        assert torch.equal(tensor, weights[1][key])
    assert any(not torch.equal(weights[1][key], tensor) for key, tensor in weights[-1].items())


@pytest.mark.parametrize("packed_bridge", ["training"], indirect=True)
def test_held_out_actions_do_not_affect_fit_or_model_selection(packed_bridge, tmp_path, monkeypatch, cpu_training):
    bridge = packed_bridge
    original = _train(bridge, tmp_path / "original")
    assert original.get("task") == "behavior_cloning"
    _, _, held_out = training.split_episodes(bridge.manifest, seed=7)
    steps = list(iter(_ordered_steps(bridge, tmp_path / "reference")))
    manifest = [dict(entry) for entry in bridge.manifest]
    for step, entry in zip(steps, manifest, strict=True):
        if step["episode"] in held_out:
            step["action"] = [value + 100 for value in step["action"]]
            for i, value in enumerate(step["action"]):
                step[f"action_{i}"] = value
            body = bridge_steps.canonical_step_json(bridge_steps.packed_metadata(step))
            digest = bridge_steps.aggregate_checksum([
                ("step.json", sha256(body).hexdigest()),
                *((f"image_{c['slot']}", c["sha256"]) for c in entry["cameras"]),
            ])
            step.update(sha256=digest, checksum=digest, step_json=body)
            entry["checksum"] = digest
    bridge.manifest = manifest
    monkeypatch.setattr(training, "open_dataset", lambda *_a, **_k: steps)
    changed = _train(bridge, tmp_path / "changed")
    _, original_config = model.load_checkpoint(str(original["checkpoint_path"]))
    _, changed_config = model.load_checkpoint(str(changed["checkpoint_path"]))
    assert changed_config["normalization"] == original_config["normalization"]
    assert changed["selected_epoch"] == original["selected_epoch"]
    assert changed["validation_loss_curve"] == original["validation_loss_curve"]
    assert changed["held_out_mse"] > original["held_out_mse"] + 100
