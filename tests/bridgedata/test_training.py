import pickle
from io import BytesIO
from itertools import combinations
from random import Random

import numpy as np
import pytest
import torch
from PIL import Image


def test_model_architecture_and_instruction_pooling():
    from examples.bridgedata import model

    net = model.BehaviorCloningNet(4)
    assert {name: tuple(weight.shape) for name, weight in net.state_dict().items()} == {
        "encoder.0.weight": (12, 3, 5, 5), "encoder.0.bias": (12,),
        "encoder.2.weight": (16, 12, 3, 3), "encoder.2.bias": (16,),
        "head.0.weight": (64, 103), "head.0.bias": (64,),
        "head.2.weight": (7, 64), "head.2.bias": (7,),
        "instruction_embedding.weight": (4, 32),
    }
    with torch.no_grad():
        net.instruction_embedding.weight[1:].copy_(torch.tensor([[8.0], [2.0], [4.0]]).expand(-1, 32))
        features = []
        handle = net.head.register_forward_pre_hook(lambda _, args: features.append(args[0][:, -32:]))
        try:
            prediction = net(
                torch.zeros(4, 3, 64, 64), torch.zeros(4, 7), torch.tensor([[2, 3], [2, -1], [1, -1], [-1, -1]]),
            )
        finally:
            handle.remove()
    assert prediction.shape == (4, 7)
    assert torch.equal(features[0], torch.tensor([[3.0], [2.0], [8.0], [8.0]]).expand(-1, 32))
    assert model.encode_instruction("Drawer, mystery!", {"drawer": 2}) == [2, 0]
    assert model.encode_instruction(" _ ", {"drawer": 2}) == [model.EMPTY_TOKEN_ID]


@pytest.mark.parametrize(
    "cuda,mps,requested,expected,reason",
    [
        (True, True, None, "cuda", "available"),
        (False, True, None, "mps", "available"),
        (False, False, None, "cpu", "unavailable"),
        (True, True, "cpu", "cpu", "requested"),
    ],
)
def test_device_selection_reports_why(monkeypatch, cuda, mps, requested, expected, reason):
    from examples.bridgedata import model

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    device, explanation = model.pick_device(requested)
    assert str(device) == expected
    assert expected.upper() in explanation and reason in explanation and explanation.endswith(".")
    assert explanation.count(".") == 1


def _checkpoint_config():
    return {
        "task": "behavior_cloning", "dataset_id": "demo", "version": "v1", "steps": 5,
        "batch_size": 2, "image_size": [64, 64], "split_seed": 7, "selected_epoch": 1,
        "instruction_vocabulary": {"open": 2},
        "normalization": {f"{field}_{stat}": [value] * 7 for field in ("state", "action")
                          for stat, value in (("mean", 0.0), ("std", 1.0))},
    }


def test_checkpoint_roundtrip_uses_the_saved_weights_and_config(tmp_path):
    from examples.bridgedata import model

    path = tmp_path / "checkpoint.pt"
    net = model.BehaviorCloningNet(3)
    config = _checkpoint_config()
    model.save_checkpoint(net, path, config)
    loaded, restored = model.load_checkpoint(path)
    assert restored == config
    assert not loaded.training
    assert all(torch.equal(weight, loaded.state_dict()[key]) for key, weight in net.state_dict().items())


@pytest.mark.parametrize("field", ["task", "instruction_vocabulary", "normalization", "image_size", "selected_epoch"])
def test_checkpoint_validates_metadata_before_loading_weights(tmp_path, monkeypatch, field):
    from examples.bridgedata import model

    path = tmp_path / "invalid.pt"
    config = _checkpoint_config()
    bad = {
        "task": "unknown", "instruction_vocabulary": {"open": 10000},
        "normalization": {**config["normalization"], "state_std": [0.0] * 7},
        "image_size": [32, 64], "selected_epoch": True,
    }
    config[field] = bad[field]
    model.save_checkpoint(model.BehaviorCloningNet(3), path, config)
    monkeypatch.setattr(model.BehaviorCloningNet, "load_state_dict", lambda *_: pytest.fail("loaded invalid metadata"))
    with pytest.raises(ValueError, match="checkpoint"):
        model.load_checkpoint(path)


@pytest.mark.parametrize("fault", ["shape", "key", "dtype"])
def test_checkpoint_validates_tensor_layout_before_loading_weights(tmp_path, monkeypatch, fault):
    from examples.bridgedata import model

    path = tmp_path / "invalid.pt"
    weights = model.BehaviorCloningNet(3).state_dict()
    if fault == "shape":
        weights["head.2.bias"] = torch.zeros(8)
    elif fault == "dtype":
        weights["head.2.bias"] = torch.zeros(7, dtype=torch.int64)
    else:
        weights.pop("head.2.bias")
    torch.save({"config": _checkpoint_config(), "state_dict": weights}, path)
    monkeypatch.setattr(model.BehaviorCloningNet, "load_state_dict", lambda *_: pytest.fail("loaded invalid weights"))
    with pytest.raises(ValueError, match=r"checkpoint.*weights"):
        model.load_checkpoint(path)


def test_checkpoint_refuses_objects_outside_the_weights_format(tmp_path):
    from examples.bridgedata import model

    path = tmp_path / "unsupported.pt"
    torch.save({"config": _checkpoint_config(), "state_dict": {}, "path": path}, path)
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        model.load_checkpoint(path)


def _train(items, workdir, **options):
    from examples.bridgedata import training

    return training.train(items, dataset_id="demo", version="v1", workdir=workdir, device="cpu", verify_item=lambda _: None,
                          **({"seed": 7, "batch_size": 16} | options))


def test_episode_splits_are_deterministic_and_disjoint():
    from examples.bridgedata import training

    episodes = [str(i) for i in range(10) for _ in range(8)]
    groups = training.split_episodes(episodes, seed=7)
    assert groups == training.split_episodes(reversed(episodes), seed=7)
    assert [len(group) for group in groups] == [7, 1, 2]
    assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))
    assert set.union(*groups) == set(episodes)


def test_episode_split_requires_three_episodes():
    from examples.bridgedata import training

    with pytest.raises(ValueError, match="at least three episodes"):
        training.split_episodes(["a", "a", "b"], seed=7)


def test_instruction_vocabulary_and_tokens_are_bounded():
    from examples.bridgedata import model, training

    vocabulary = training._instruction_vocab(f"word{i}" for i in range(4100))
    assert len(vocabulary) == 4096
    assert model.encode_instruction("word4096", vocabulary) == [0]
    assert len(model.encode_instruction("word1 " * 1000, vocabulary)) == 64
    assert model.encode_instruction("long" * 1000, vocabulary) == [0]


def test_jpeg_dimension_limit_is_checked_before_decoding_pixels(monkeypatch):
    from PIL import JpegImagePlugin

    from examples.bridgedata import training

    jpeg = BytesIO()
    Image.new("RGB", (2049, 1)).save(jpeg, format="JPEG")
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "load", lambda *_: pytest.fail("decoded oversized JPEG"))
    with pytest.raises(RuntimeError, match="frame dimensions"):
        training._decode_frame(jpeg.getvalue())


def _vectors(items, field):
    return torch.tensor([[item[f"{field}_{i}"] for i in range(7)] for item in items])


def _images(items):
    pixels = []
    for item in items:
        with Image.open(BytesIO(item["image_0"])) as image:
            resized = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            pixels.append(np.asarray(resized).transpose(2, 0, 1))
    return torch.tensor(np.stack(pixels), dtype=torch.float32) / 255


def test_training_input_label_and_held_out_metric_parity(training_items, cpu_training, tmp_path, monkeypatch):
    from examples.bridgedata import model

    optimizer_inputs = []
    targets = []
    forward = model.BehaviorCloningNet.forward
    loss_forward = torch.nn.MSELoss.forward

    def observe_input(net, images, state, ids):
        if net.training and not optimizer_inputs:
            optimizer_inputs.append((images.clone(), state.clone(), ids.clone()))
        return forward(net, images, state, ids)

    def observe_target(loss, prediction, target):
        if not targets:
            targets.append(target.clone())
        return loss_forward(loss, prediction, target)

    monkeypatch.setattr(model.BehaviorCloningNet, "forward", observe_input)
    monkeypatch.setattr(torch.nn.MSELoss, "forward", observe_target)
    result = _train(training_items, tmp_path)
    assert result["task"] == "behavior_cloning"
    assert result["inputs"] == ["image_0", "state", "instruction"]
    assert result["target"] == "action"
    assert result["excluded_no_primary_view"] == 10
    assert result["split_counts"] == {
        "fit": {"episodes": 7, "eligible_steps": 112},
        "validation": {"episodes": 1, "eligible_steps": 16},
        "held_out": {"episodes": 2, "eligible_steps": 32},
    }
    assert result["held_out_mse"] <= 0.5 * result["baseline_mse"]
    assert result["held_out_gripper_accuracy"] >= 0.9
    assert len(result["train_loss_curve"]) == len(result["validation_loss_curve"])
    assert result["selected_epoch"] == min(result["validation_loss_curve"], key=lambda row: row["loss"])["epoch"]

    restored, config = model.load_checkpoint(result["checkpoint_path"])
    assert config["split_seed"] == 7 and config["selected_epoch"] == result["selected_epoch"]
    vocabulary = {word: index for index, word in enumerate(["café", "cloth", "cup", "fold", "pick", "the", "up"], 2)}
    assert config["instruction_vocabulary"] == vocabulary
    normal = {key: torch.tensor(values) for key, values in config["normalization"].items()}
    assert normal["action_mean"].tolist() == pytest.approx([1.5, -1.5, 0, 1.5, 0, 2, 0.5])
    episodes = sorted({item["episode"] for item in training_items})
    Random(7).shuffle(episodes)
    fit = [item for item in training_items if item["episode"] in episodes[3:] and item["camera_mask"] & 1]
    for field in ("state", "action"):
        vector = _vectors(fit, field)
        assert torch.allclose(normal[f"{field}_mean"], vector.mean(0))
        assert torch.allclose(normal[f"{field}_std"], vector.std(0, correction=0).clamp_min(1e-6))

    first = fit[:16]
    images, state, ids = optimizer_inputs[0]
    assert torch.equal(images, _images(first))
    assert torch.equal(state, (_vectors(first, "state") - normal["state_mean"]) / normal["state_std"])
    assert torch.equal(targets[0], (_vectors(first, "action") - normal["action_mean"]) / normal["action_std"])
    expected_words = {"": [1], "fold the cloth": [5, 7, 3], "pick up the café cup": [6, 8, 7, 2, 4]}
    padded = [expected_words[item["instruction"]] for item in first]
    assert ids.tolist() == [row + [-1] * (max(map(len, padded)) - len(row)) for row in padded]

    held = [item for item in training_items if item["episode"] in episodes[1:3] and item["camera_mask"] & 1]
    words = [torch.tensor(expected_words[item["instruction"]]) for item in held]
    assert sum(word.tolist() == [model.EMPTY_TOKEN_ID] for word in words) == 2
    with torch.inference_mode():
        state = (_vectors(held, "state") - normal["state_mean"]) / normal["state_std"]
        ids = torch.nn.utils.rnn.pad_sequence(words, batch_first=True, padding_value=-1)
        prediction = restored(_images(held), state, ids) * normal["action_std"] + normal["action_mean"]
    target = _vectors(held, "action")
    mse = (prediction - target).square().mean(0)
    accuracy = ((prediction[:, 6] >= 0.5) == (target[:, 6] >= 0.5)).float().mean().item()
    assert result["held_out_mse_by_dimension"] == pytest.approx(mse.tolist(), abs=1e-6)
    assert result["held_out_mse"] == pytest.approx(mse.mean().item(), abs=1e-6)
    assert result["held_out_gripper_accuracy"] == accuracy
    baseline = [2.5, 2.5, 1.25, 1.25, 5.0, 0.0, 0.25]
    assert result["baseline_mse_by_dimension"] == pytest.approx(baseline)
    assert result["baseline_mse"] == pytest.approx(sum(baseline) / 7)
    assert result["baseline_gripper_accuracy"] == 0.5


def test_checkpoint_keeps_earlier_best_epoch(training_items, cpu_training, tmp_path, monkeypatch):
    from examples.bridgedata import model, training

    weights = []
    validation = iter([1.0, 0.25, 0.5, 0.75, 1.0])

    def validation_loss(net, *_args):
        weights.append({key: tensor.clone() for key, tensor in net.state_dict().items()})
        return next(validation)

    monkeypatch.setattr(training, "_validation_loss", validation_loss)
    result = _train(training_items, tmp_path)
    assert result["selected_epoch"] == 2
    assert len(weights) == 5
    restored, config = model.load_checkpoint(result["checkpoint_path"])
    assert config["selected_epoch"] == 2
    assert all(torch.equal(tensor, weights[1][key]) for key, tensor in restored.state_dict().items())
    assert any(not torch.equal(weights[1][key], tensor) for key, tensor in weights[-1].items())


def test_nonfit_instructions_and_held_out_labels_do_not_affect_fit(training_items, cpu_training, tmp_path):
    from examples.bridgedata import model, training

    _, validation, held_out = training.split_episodes((item["episode"] for item in training_items), seed=7)
    reference = [dict(item, instruction="validation") if item["episode"] in validation else item
                 for item in training_items]
    original = _train(reference, tmp_path / "original")
    items = [dict(item) for item in reference]
    for item in items:
        if item["episode"] in held_out:
            item.update({f"action_{i}": item[f"action_{i}"] + 100 for i in range(7)})
            item["instruction"] = "heldout"
    changed = _train(items, tmp_path / "changed")
    _, original_config = model.load_checkpoint(original["checkpoint_path"])
    _, changed_config = model.load_checkpoint(changed["checkpoint_path"])
    assert changed_config["normalization"] == original_config["normalization"]
    assert changed_config["instruction_vocabulary"] == original_config["instruction_vocabulary"]
    assert {"validation", "heldout", "excluded"}.isdisjoint(changed_config["instruction_vocabulary"])
    assert changed["losses"] == original["losses"]
    assert changed["validation_loss_curve"] == original["validation_loss_curve"]
    assert changed["selected_epoch"] == original["selected_epoch"]
    assert changed["held_out_mse"] > original["held_out_mse"] + 100


@pytest.mark.parametrize("full_epoch,expected_steps", [(False, 1), (True, 7)])
def test_every_pass_iterates_in_order_without_retaining_metadata_images(
    training_items, cpu_training, tmp_path, full_epoch, expected_steps,
):
    visits = []
    live_images = 0

    class TrackedImage(bytes):
        def __new__(cls, data):
            nonlocal live_images
            live_images += 1
            return super().__new__(cls, data)

        def __del__(self):
            nonlocal live_images
            live_images -= 1

    class StreamedItems:
        def __len__(self):
            return len(training_items)

        def __getitem__(self, _index):
            pytest.fail("Dataset must be iterated in packed order")

        def __iter__(self):
            metadata_pass = not visits
            visits.append([])
            for row in training_items:
                if metadata_pass:
                    assert live_images <= 1
                visits[-1].append(row["index"])
                yield dict(row, image_0=TrackedImage(row["image_0"]))

    result = _train(StreamedItems(), tmp_path, full_epoch=full_epoch, max_steps=1)
    assert visits == [list(range(len(training_items)))] * 4
    assert live_images == 0
    assert result["steps"] == expected_steps and result["selected_epoch"] == 1
    assert result["items_per_second"] > 0
    if full_epoch:
        assert result["epoch_seconds"] > 0


def test_training_refuses_unordered_packed_item_before_writing_a_checkpoint(training_items, cpu_training, tmp_path):
    items = training_items.copy()
    items[0], items[1] = items[1], items[0]
    with pytest.raises(ValueError, match="packed index"):
        _train(items, tmp_path, max_steps=1)
    assert not (tmp_path / "checkpoint.pt").exists()


@pytest.mark.parametrize(("pass_number", "fault", "message"), [
    (1, "missing", "170 expected packed steps"),
    (1, "extra", "extra packed step"),
    (2, "missing", "170 expected packed steps"),
    (2, "checksum", "checksum"),
    (2, "step", "step identity"),
    (2, "instruction", "instruction"),
    (3, "repeated", "packed index"),
    (4, "reordered", "packed index"),
    (4, "checksum", "checksum"),
])
def test_training_rejects_inconsistent_passes(training_items, cpu_training, tmp_path, pass_number, fault, message):
    passes = 0

    class ChangingStream:
        def __len__(self):
            return len(training_items)

        def __getitem__(self, index):
            return training_items[index]

        def __iter__(self):
            nonlocal passes
            passes += 1
            rows = training_items.copy()
            if passes == pass_number:
                if fault == "missing":
                    rows.pop()
                elif fault == "extra":
                    rows.append(dict(rows[-1], index=len(rows)))
                elif fault == "repeated":
                    rows[-1] = rows[-2]
                elif fault == "reordered":
                    rows[-2], rows[-1] = rows[-1], rows[-2]
                elif fault == "step":
                    rows[-1] = dict(rows[-1], step=rows[-1]["step"] + 1)
                elif fault == "instruction":
                    rows[-1] = dict(rows[-1], instruction="changed instruction")
                else:
                    rows[-1] = dict(rows[-1], checksum="changed")
            yield from rows

    with pytest.raises(ValueError, match=message):
        _train(ChangingStream(), tmp_path, max_steps=1)
    assert passes == pass_number
    assert not (tmp_path / "checkpoint.pt").exists()


def test_gpu_utilization_is_sampled_during_fit(training_items, cpu_training, tmp_path, monkeypatch):
    from examples.bridgedata import training

    events = []

    def sample(_device):
        events.append("sample")
        return 75.0

    monkeypatch.setattr(training, "_gpu_utilization", sample)
    result = _train(training_items, tmp_path, max_steps=1, on_progress=events.append)
    assert events.index("Starting training epoch 1.") < events.index("sample") < events.index(
        "Validating epoch 1 on separate episodes."
    )
    assert result["gpu_utilization"] == 75.0


def test_gpu_utilization_uses_nvidia_smi_for_selected_device(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    from examples.bridgedata import training

    device = torch.device("cuda:1")
    commands = []

    def query(command, **_options):
        commands.append(command)
        return "37\n"

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda chosen: SimpleNamespace(uuid="GPU-selected"))
    monkeypatch.setattr(subprocess, "check_output", query)
    assert training._gpu_utilization(torch.device("cpu")) is None
    assert not commands
    assert training._gpu_utilization(device) == 37.0
    assert len(commands) == 1 and commands[0][0] == "nvidia-smi"
    assert "GPU-selected" in commands[0] and "--query-gpu=utilization.gpu" in commands[0]


def test_training_progress_reports_phases_and_throttled_updates(training_items, cpu_training, tmp_path, capsys):
    messages = []
    result = _train(training_items, tmp_path, on_progress=messages.append, max_steps=23, batch_size=4)
    assert messages[0] == result["device_reason"]
    assert all(isinstance(message, str) and message.endswith(".") and "\n" not in message for message in messages)
    metadata = [message for message in messages if "metadata" in message]
    assert 2 < len(metadata) < 10 and "170 of 170" in metadata[-1]
    assert any("32 of 170" in message for message in metadata)
    assert messages.index(metadata[-1]) < messages.index("Starting training epoch 1.")
    losses = [message for message in messages if "loss" in message]
    assert len(losses) < result["steps"]
    assert any("Step 1 " in message for message in losses)
    assert any("Step 10 " in message for message in losses)
    assert any("Step 23 " in message for message in losses)
    assert messages[-3:] == [
        "Validating epoch 1 on separate episodes.",
        "Evaluating the selected checkpoint on held-out episodes.",
        "Saving the selected checkpoint.",
    ]
    assert capsys.readouterr().out == ""


def test_training_report_contains_data_parameters_losses_and_baselines(training_items, cpu_training, tmp_path):
    from examples.bridgedata.train import render_report

    result = _train(training_items, tmp_path, max_steps=2)
    assert "gpu_utilization" not in result
    report = render_report(result)
    assert all(text in report for text in (
        "`demo`", "`v1`", "170 packed steps", "| Fit | 7 | 112 |", "| Validation | 1 | 16 |", "| Held-out | 2 | 32 |",
        "10 steps lacked camera 0", result["device_reason"], "Batch size 16", "seed 7", "learning rate 0.003",
        "Selected epoch 1", "2 optimizer steps", "MSE", "Gripper accuracy", "unsuitable for model benchmarking",
    ))
    for step, loss in result["losses"]:
        assert f"| {step} | {loss:.6f} |" in report
    for metric in ("held_out_mse", "baseline_mse", "held_out_gripper_accuracy", "baseline_gripper_accuracy"):
        assert f"{result[metric]:.6f}" in report
    assert all(f"| Action {dimension} MSE |" in report for dimension in range(1, 8))
    assert "http" not in report
