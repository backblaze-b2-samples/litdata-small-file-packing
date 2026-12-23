import os
import pickle
import re
from functools import partial
from io import BytesIO
from itertools import combinations
from pathlib import Path
from random import Random

import numpy as np
import pytest
import torch
from PIL import Image


def test_model_architecture_and_instruction_pooling(cpu_training):
    from torchvision.models.resnet import BasicBlock

    from examples.bridgedata import model

    net = model.BehaviorCloningNet(4).eval()
    assert model.IMAGE_SIZE == (128, 128)
    assert net.encoder.conv1.weight.shape == (64, 3, 7, 7)
    assert all(len(layer) == 2 and isinstance(layer[0], BasicBlock) for layer in (
        net.encoder.layer1, net.encoder.layer2, net.encoder.layer3, net.encoder.layer4,
    ))
    assert isinstance(net.encoder.fc, torch.nn.Identity)
    assert net.head[0].weight.shape == (256, 512 + 7 + 32)
    assert net.head[2].weight.shape == (7, 256)
    with torch.no_grad():
        net.instruction_embedding.weight[1:].copy_(torch.tensor([[8.0], [2.0], [4.0]]).expand(-1, 32))
        features = []
        handle = net.head.register_forward_pre_hook(lambda _, args: features.append(args[0]))
        try:
            images = torch.rand(5, 3, 128, 128)
            owners = torch.tensor([0, 0, 1, 2, 3])
            state = torch.arange(28, dtype=torch.float32).reshape(4, 7)
            ids = torch.tensor([[2, 3], [2, -1], [1, -1], [-1, -1]])
            prediction = net(images, owners, state, ids)
            encoded = net.encoder(images)
        finally:
            handle.remove()
    assert prediction.shape == (4, 7)
    assert torch.allclose(features[0][:, :512], torch.cat((encoded[:2].mean(0, keepdim=True), encoded[2:])))
    assert torch.equal(features[0][:, 512:519], state)
    assert torch.equal(features[0][:, -32:], torch.tensor([[3.0], [2.0], [8.0], [8.0]]).expand(-1, 32))
    assert model.encode_instruction("Drawer, mystery!", {"drawer": 2}) == [2, 0]
    assert model.encode_instruction(" _ ", {"drawer": 2}) == [model.EMPTY_TOKEN_ID]


def test_resnet_trains_when_a_batch_has_no_camera_views(cpu_training):
    from examples.bridgedata.batches import optimizer_step, synthetic_batch
    from examples.bridgedata.model import BehaviorCloningNet

    device = torch.device("cpu")
    normal = {f"{field}_{stat}": torch.full((7,), value) for field in ("state", "action")
              for stat, value in (("mean", 0.0), ("std", 1.0))}
    batch = synthetic_batch(1, device, normal, cameras=0)
    net = BehaviorCloningNet(2)
    before = net.head[-1].bias.detach().clone()
    optimizer_step(net, torch.optim.Adam(net.parameters()), batch, normal, device, precision="fp32")
    assert batch.images.shape == (0, 3, 128, 128)
    assert not torch.equal(net.head[-1].bias, before)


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
        "batch_size": 2, "architecture": "resnet18", "image_size": [128, 128], "split_seed": 7, "selected_epoch": 1,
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
    assert loaded.state_dict()["encoder.bn1.num_batches_tracked"].dtype == torch.int64
    assert all(torch.equal(weight, loaded.state_dict()[key]) for key, weight in net.state_dict().items())


def test_previous_checkpoint_requires_training_again(tmp_path):
    from examples.bridgedata import model

    path = tmp_path / "previous.pt"
    config = _checkpoint_config()
    del config["architecture"]
    config["image_size"] = [64, 64]
    torch.save({"config": config, "state_dict": {"encoder.0.weight": torch.zeros(12, 3, 5, 5)}}, path)
    with pytest.raises(ValueError, match="Train again"):
        model.load_checkpoint(path)


def test_checkpoint_rejects_oversized_file_before_deserialization(tmp_path, monkeypatch):
    from examples.bridgedata import model

    path = tmp_path / "oversized.pt"
    weights = model.BehaviorCloningNet(model.MAX_VOCAB_WORDS + model.FIRST_WORD_ID).state_dict()
    with path.open("wb") as file:
        file.truncate(3 * sum(tensor.nbytes for tensor in weights.values()))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("deserialized an oversized checkpoint"))

    with pytest.raises(ValueError, match="Checkpoint exceeds"):
        model.load_checkpoint(path)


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


@pytest.mark.parametrize("fault", ["shape", "key", "dtype", "buffer_dtype", "nonfinite"])
def test_checkpoint_validates_tensor_layout_before_loading_weights(tmp_path, monkeypatch, fault):
    from examples.bridgedata import model

    path = tmp_path / "invalid.pt"
    weights = model.BehaviorCloningNet(3).state_dict()
    if fault == "shape":
        weights["head.2.bias"] = torch.zeros(8)
    elif fault == "dtype":
        weights["head.2.bias"] = torch.zeros(7, dtype=torch.int64)
    elif fault == "buffer_dtype":
        weights["encoder.bn1.num_batches_tracked"] = torch.tensor(0.0)
    elif fault == "nonfinite":
        weights["head.2.bias"][0] = float("nan")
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


class FixedOrderStream:
    def set_shuffle(self, shuffle):
        pass

    def set_epoch(self, epoch):
        pass


class FixedOrderItems(list, FixedOrderStream):
    pass


def _train(items, workdir, **options):
    from examples.bridgedata import training

    if isinstance(items, list):
        items = FixedOrderItems(items)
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

    from examples.bridgedata.batches import _decode_frame

    jpeg = BytesIO()
    Image.new("RGB", (2049, 1)).save(jpeg, format="JPEG")
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "load", lambda *_: pytest.fail("decoded oversized JPEG"))
    with pytest.raises(RuntimeError, match="frame dimensions"):
        _decode_frame(jpeg.getvalue())


def _vectors(items, field):
    return torch.tensor([[item[f"{field}_{i}"] for i in range(7)] for item in items])


def _images(items):
    pixels = []
    for item in items:
        with Image.open(BytesIO(item["image_0"])) as image:
            resized = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
            pixels.append(np.asarray(resized).transpose(2, 0, 1))
    return torch.tensor(np.stack(pixels), dtype=torch.float32) / 255


def test_training_input_label_and_held_out_metric_parity(training_items, small_training, tmp_path, monkeypatch):
    from examples.bridgedata import model

    optimizer_inputs = []
    targets = []
    forward = model.BehaviorCloningNet.forward
    mse_loss = torch.nn.functional.mse_loss

    def observe_input(net, images, owners, state, ids):
        if net.training and not optimizer_inputs:
            optimizer_inputs.append((images.clone(), owners.clone(), state.clone(), ids.clone()))
        return forward(net, images, owners, state, ids)

    def observe_target(prediction, target, **options):
        if not targets:
            targets.append(target.clone())
        return mse_loss(prediction, target, **options)

    monkeypatch.setattr(model.BehaviorCloningNet, "forward", observe_input)
    monkeypatch.setattr(torch.nn.functional, "mse_loss", observe_target)
    result = _train(training_items, tmp_path)
    assert result["task"] == "behavior_cloning"
    assert result["inputs"] == ["camera_images", "state", "instruction"]
    assert result["target"] == "action"
    assert result["excluded_no_camera"] == 10
    assert result["split_counts"] == {
        "fit": {"episodes": 7, "eligible_steps": 112},
        "validation": {"episodes": 1, "eligible_steps": 16},
        "held_out": {"episodes": 2, "eligible_steps": 32},
    }
    assert len(result["train_loss_curve"]) == len(result["validation_loss_curve"]) == 4
    assert result["steps"] == 28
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
    images, owners, state, ids = optimizer_inputs[0]
    assert owners.tolist() == list(range(len(first)))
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
        prediction = restored(_images(held), torch.arange(len(held)), state, ids) * normal["action_std"] + normal["action_mean"]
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


def test_checkpoint_keeps_earlier_best_epoch(training_items, small_training, tmp_path, monkeypatch):
    from examples.bridgedata import model, training

    weights = []
    validation = iter([1.0, 0.25, 0.5, 0.75, 1.0])

    def validation_loss(net, *_args):
        weights.append({key: tensor.clone() for key, tensor in net.state_dict().items()})
        return next(validation)

    monkeypatch.setattr(training, "_validation_loss", validation_loss)
    result = _train(training_items, tmp_path, epochs=8)
    assert result["selected_epoch"] == 2
    assert len(weights) == 5
    restored, config = model.load_checkpoint(result["checkpoint_path"])
    assert config["selected_epoch"] == 2
    assert all(torch.equal(tensor, weights[1][key]) for key, tensor in restored.state_dict().items())
    assert any(not torch.equal(weights[1][key], tensor) for key, tensor in weights[-1].items())


def test_nonfit_instructions_and_held_out_labels_do_not_affect_fit(training_items, small_training, tmp_path):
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


@pytest.mark.parametrize("max_steps,expected_steps", [(1, 1), (None, 7)])
def test_every_pass_streams_all_items_without_retaining_metadata_images(
    training_items, small_training, tmp_path, max_steps, expected_steps,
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

    class StreamedItems(FixedOrderStream):
        def __len__(self):
            return len(training_items)

        def __getitem__(self, _index):
            pytest.fail("Training must stream the dataset")

        def __iter__(self):
            metadata_pass = not visits
            visits.append([])
            for row in training_items:
                if metadata_pass:
                    assert live_images <= 1
                visits[-1].append(row["index"])
                yield dict(row, image_0=TrackedImage(row["image_0"]))

    result = _train(StreamedItems(), tmp_path, epochs=1, max_steps=max_steps)
    assert visits == [list(range(len(training_items)))] * 4
    assert live_images == 0
    assert result["steps"] == expected_steps and result["selected_epoch"] == 1
    assert result["items_per_second"] > 0
    if max_steps is None:
        assert result["epoch_seconds"] > 0


def test_training_refuses_unordered_packed_item_before_writing_a_checkpoint(training_items, small_training, tmp_path):
    items = training_items.copy()
    items[0], items[1] = items[1], items[0]
    with pytest.raises(ValueError, match="packed index"):
        _train(items, tmp_path, max_steps=1)
    assert not (tmp_path / "checkpoint.pt").exists()


def _litdata_item(row):
    from litdata import File, Text

    return {
        name: File(bytes=value) if isinstance(value, bytes) else Text(text=value) if isinstance(value, str) else value
        for name, value in row.items()
    }


def _write_litdata_rows(directory, rows, *, chunk_size=4):
    from litdata.streaming.writer import BinaryWriter

    directory.mkdir()
    writer = BinaryWriter(str(directory), chunk_size=chunk_size)
    for row in rows:
        writer.add_item(row["index"], _litdata_item(row))
    writer.done()
    writer.merge()


def _broken_worker_read(_item):
    raise AttributeError("fixture-secret fixture-bucket https://fixture-endpoint /fixture/path")


def test_worker_read_error_is_safe(training_items, small_training, tmp_path, capsys):
    from litdata import StreamingDataset

    from examples.bridgedata.catalog import BridgeDataError

    packed = tmp_path / "packed"
    _write_litdata_rows(packed, training_items[:4])
    dataset = StreamingDataset(str(packed), transform=_broken_worker_read)
    with pytest.raises(BridgeDataError, match="Check the dataset") as failure:
        _train(dataset, tmp_path, workers=2)
    messages = str(failure.value) + capsys.readouterr().err
    assert all(part not in messages for part in ("fixture-", "https://", "/fixture/", "Traceback"))
    assert not (tmp_path / "checkpoint.pt").exists()


def _record_reader_process(directory, item):
    with (Path(directory) / str(os.getpid())).open("a") as log:
        log.write(f"{item['index']}\n")
    return item


def test_two_spawned_workers_train_every_fit_step_once_per_epoch(training_items, small_training, tmp_path, monkeypatch):
    from litdata import StreamingDataset

    from examples.bridgedata import training

    monkeypatch.setenv("TMPDIR", ".")
    packed = tmp_path / "packed"
    rows = [dict(row, index=i, state_6=float(i))
            for i, row in enumerate(row for row in training_items if row["record"] < 3 and row["step"] < 5)]
    for row in rows:
        if row["step"] == 2:
            row.update(image_2=row["image_0"], image_0=b"", camera_mask=4)
    _write_litdata_rows(packed, rows)

    visits = tmp_path / "visits"
    visits.mkdir()
    dataset = StreamingDataset(str(packed), transform=partial(_record_reader_process, str(visits)))
    checked = []

    def verify(item):
        assert torch.utils.data.get_worker_info() is None
        checked.append(item["index"])

    optimizer_step = training.optimizer_step
    fit_batches = []

    def observe(model, optimizer, batch, normal, device, *, precision):
        fit_batches.append(batch.state[:, 6].tolist())
        return optimizer_step(model, optimizer, batch, normal, device, precision=precision)

    monkeypatch.setattr(training, "optimizer_step", observe)
    result = training.train(
        dataset, dataset_id="demo", version="v1", workdir=tmp_path, device="cpu", verify_item=verify,
        seed=7, batch_size=3, epochs=2, workers=2,
    )
    assert result["parameters"]["workers"] == 2
    assert result["steps"] == 4
    fit, _, _ = training.split_episodes((row["episode"] for row in rows), seed=7)
    expected = [row["index"] for row in rows if row["episode"] in fit]
    for first, second in (fit_batches[:2], fit_batches[2:]):
        assert sorted(first + second) == expected
    assert sorted(checked) == list(range(len(rows)))
    worker_logs = [log for log in visits.iterdir() if log.name != str(os.getpid())]
    assert len(worker_logs) >= 2
    assert all(log.read_text().splitlines() for log in worker_logs)


def test_worker_decodes_only_the_requested_split_and_retains_integrity_fields(training_items, monkeypatch):
    from examples.bridgedata import training

    rows = [next(row for row in training_items if row["record"] == record and row["camera_mask"])
            for record in range(2)]
    rows.append(dict(rows[0], camera_mask=0))
    decoded = []
    monkeypatch.setattr(training, "from_packed", lambda item: decoded.append(item["index"]) or "sample")
    result = training._read_batch(rows, episodes={rows[0]["episode"]})

    assert decoded == [rows[0]["index"]]
    assert [sample for _, sample in result] == ["sample", None, None]
    for (metadata, _), row in zip(result, rows, strict=True):
        assert metadata == {field: row[field] for field in (
            "index", "checksum", "episode", "step", "instruction", "camera_mask",
        )}


def test_steps_with_only_secondary_cameras_are_eligible(training_items, small_training, tmp_path):
    selected = (row for row in training_items if row["record"] < 3 and row["step"] == 0)
    rows = [dict(row, index=i, image_1=row["image_0"], image_0=b"", camera_mask=2) for i, row in enumerate(selected)]
    result = _train(rows, tmp_path, epochs=1)
    assert result["steps"] == 1
    assert result["excluded_no_camera"] == 0
    assert all(split["eligible_steps"] == 1 for split in result["split_counts"].values())


def test_fit_shuffles_the_same_litdata_dataset_by_epoch_and_seed(training_items, small_training, tmp_path, monkeypatch):
    from litdata import StreamingDataset

    from examples.bridgedata import model, training

    directory = tmp_path / "packed"
    _write_litdata_rows(directory, [dict(row, state_6=float(row["index"])) for row in training_items], chunk_size=23)
    forward = model.BehaviorCloningNet.forward
    batches = []
    visits = []

    class ObservedDataset(StreamingDataset):
        def __iter__(self):
            visits.append([])
            return super().__iter__()

        def __next__(self):
            item = super().__next__()
            visits[-1].append(item["index"])
            return item

    def observe(net, images, owners, state, ids):
        if net.training:
            batches.append(state[:, 6].tolist())
        return forward(net, images, owners, state, ids)

    monkeypatch.setattr(model.BehaviorCloningNet, "forward", observe)
    fit, _, _ = training.split_episodes((row["episode"] for row in training_items), seed=7)
    expected = [row["index"] for row in training_items if row["episode"] in fit and row["camera_mask"] & 1]

    def run(name):
        batches.clear()
        visits.clear()
        dataset = ObservedDataset(input_dir=str(directory), shuffle=False, seed=7)
        result = _train(dataset, tmp_path / name, batch_size=56, max_steps=4, workers=0)
        assert result["steps"] == 4
        _, config = model.load_checkpoint(result["checkpoint_path"])
        normal = config["normalization"]
        mean, std = normal["state_mean"][6], normal["state_std"][6]
        orders = [[round(value * std + mean) for batch in batches[start:start + 2] for value in batch]
                  for start in (0, 2)]
        assert all(sorted(order) == expected for order in orders)
        packed = list(range(len(training_items)))
        assert all(visits[i] == packed for i in (0, 2, 4, 5))
        assert all(sorted(visits[i]) == packed for i in (1, 3))
        assert orders[0] != orders[1] and all(order != expected for order in orders)
        return orders

    assert run("first") == run("again")


@pytest.mark.parametrize(("fault", "message"), [
    ("repeated", "repeated packed index"),
    ("missing", "169 of 170 expected packed steps"),
    ("out-of-range", "packed index.*out of range"),
])
def test_limited_fit_still_checks_every_index_in_shuffled_pass(
    training_items, small_training, tmp_path, fault, message,
):
    class ShuffledStream:
        shuffled = False

        def __len__(self):
            return len(training_items)

        def set_shuffle(self, shuffle):
            self.shuffled = shuffle

        def set_epoch(self, epoch):
            assert epoch == 1

        def __iter__(self):
            if not self.shuffled:
                yield from training_items
                return
            yield from list(reversed(training_items))[:-1]
            if fault == "repeated":
                yield training_items[1]
            elif fault == "out-of-range":
                yield dict(training_items[0], index=len(training_items))

    with pytest.raises(ValueError, match=message):
        _train(ShuffledStream(), tmp_path, batch_size=1, max_steps=1)
    assert not (tmp_path / "checkpoint.pt").exists()


@pytest.mark.parametrize(("pass_number", "fault", "message"), [
    (1, "missing", "170 expected packed steps"),
    (1, "extra", "packed index.*out of range"),
    (2, "missing", "170 expected packed steps"),
    (2, "checksum", "checksum"),
    (2, "step", "step identity"),
    (2, "instruction", "instruction"),
    (3, "repeated", "packed index"),
    (4, "reordered", "packed index"),
    (4, "checksum", "checksum"),
])
def test_training_rejects_inconsistent_passes(training_items, small_training, tmp_path, pass_number, fault, message):
    passes = 0

    class ChangingStream(FixedOrderStream):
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


def test_gpu_utilization_is_sampled_during_fit(training_items, small_training, tmp_path, monkeypatch):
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


def test_training_progress_reports_phases_and_throttled_updates(training_items, small_training, tmp_path, capsys):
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


def test_training_report_contains_data_parameters_losses_and_baselines(training_items, small_training, tmp_path):
    from examples.bridgedata.train import render_report

    result = _train(training_items, tmp_path, max_steps=2)
    assert "gpu_utilization" not in result
    report = render_report(result)
    assert all(text in report for text in (
        "`demo`", "`v1`", "170 packed steps", "| Fit | 7 | 112 |", "| Validation | 1 | 16 |", "| Held-out | 2 | 32 |",
        "10 steps lacked camera images", "ResNet-18", "128 x 128 px", "training precision fp32",
        result["device_reason"], "Batch size 16", "seed 7", "learning rate 0.001",
        "Epoch limit 4", "step limit 2", "Selected epoch 1", "2 optimizer steps", "MSE", "Gripper accuracy",
        "unsuitable for model benchmarking",
    ))
    for step, loss in result["losses"]:
        assert f"| {step} | {loss:.6f} |" in report
    for metric in ("held_out_mse", "baseline_mse", "held_out_gripper_accuracy", "baseline_gripper_accuracy"):
        assert f"{result[metric]:.6f}" in report
    assert all(f"| Action {dimension} MSE |" in report for dimension in range(1, 7))
    assert "| Gripper MSE |" in report
    assert "http" not in report


def test_report_shows_epoch_selection_held_out_comparison_and_sampled_losses(training_items, small_training, tmp_path):
    from examples.bridgedata.train import render_report

    result = _train(training_items, tmp_path, max_steps=8)
    result.update(
        steps=200, losses=[(i, i / 100) for i in range(1, 201)],
        held_out_mse=105 / 7, held_out_mse_by_dimension=[1, 1, 1, 1, 1, 100, 0],
        baseline_mse=112 / 7, baseline_mse_by_dimension=[2, 2, 2, 2, 2, 101, 1],
    )
    report = render_report(result)
    headings = ["## Result summary", "## Loss by epoch", "## Episode splits",
                "## Held-out evaluation", "## Loss by optimizer step"]
    assert re.findall(r"^## .+$", report, re.M) == headings
    assert all(word in report.split(headings[0])[0] for word in ("BridgeData V2", "Backblaze B2", "predict"))
    for fit, validation in zip(result["train_loss_curve"], result["validation_loss_curve"], strict=True):
        mark = " (selected)" if fit["epoch"] == result["selected_epoch"] else ""
        assert f"| {fit['epoch']}{mark} | {fit['loss']:.6f} | {validation['loss']:.6f} |" in report
    assert "translation x, y, z" in report and "rotation" in report
    assert "Action 6 accounts for 95.2% of the model's overall action MSE" in report
    assert "does not beat the baseline" in render_report({
        **result, "held_out_mse_by_dimension": [2, 1, 1, 1, 1, 100, 0],
    })
    assert "accounts for" not in render_report({
        **result, "held_out_mse_by_dimension": [1] * 7, "baseline_mse_by_dimension": [2] * 7,
    })
    tail = report.split(headings[-1])[1]
    sample = list(map(int, re.findall(r"^\| (\d+) \| \d+\.\d+ \|$", tail, re.M)))
    assert len(sample) == 20 and sample[0] == 1 and sample[-1] == 200
    assert set(np.diff(sample)) == {10, 11}
    assert "training.json" in tail and "all 200" in tail
