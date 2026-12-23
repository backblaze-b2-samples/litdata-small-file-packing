from contextlib import nullcontext

import pytest
import torch

from .conftest import rlds_jpeg


@pytest.mark.parametrize("cameras", [{1: 48, 3: 192}, {2: 64}, {}])
def test_raw_and_packed_steps_decode_and_collate_identically(write_step, cameras):
    from examples.bridgedata.batches import collate, from_packed, from_raw
    from examples.bridgedata.item import build_item

    _, paths = write_step("step", {slot: rlds_jpeg(value) for slot, value in cameras.items()})
    packed = from_packed(build_item(paths))
    raw = from_raw({path.name: path.read_bytes() for path in paths})
    vocabulary = {"pick": 2, "cup": 3}
    batch = collate([packed, packed], vocabulary)
    for left, right in zip(batch, collate([raw, raw], vocabulary), strict=True):
        assert torch.equal(left, right)
    assert batch.images.shape == (2 * len(cameras), 3, 128, 128)
    assert batch.images.dtype == torch.float32
    assert batch.owners.tolist() == [0] * len(cameras) + [1] * len(cameras)
    assert batch.instruction_ids.tolist() == [[2, 0, 0, 0, 3]] * 2
    assert batch.state[0].tolist() == pytest.approx([0, 0.1, 2, 3, 4, 5, 6])
    assert batch.action[0].tolist() == pytest.approx([-0.3, 1, 2, 3, 4, 5, 6])
    if cameras:
        assert batch.images[:len(cameras), 0, 0, 0].tolist() == pytest.approx(
            [value / 255 for value in cameras.values()], abs=0.01,
        )


def test_raw_step_refuses_different_camera_slots(write_step):
    from examples.bridgedata.batches import from_raw

    metadata, _ = write_step("step", {1: rlds_jpeg(80)})
    with pytest.raises(ValueError, match=r"camera files.*metadata"):
        from_raw({"step.json": metadata, "image_2.jpg": rlds_jpeg(90)})


@pytest.mark.parametrize(
    ("device", "native", "hip", "expected"),
    [
        ("cpu", True, None, "fp32"),
        ("mps", True, None, "fp32"),
        ("cuda:1", False, None, "fp32"),
        ("cuda:1", True, None, "bf16"),
        ("cuda:1", True, "fixture", "fp32"),
    ],
)
def test_precision_only_uses_native_bf16_on_the_selected_nvidia_gpu(monkeypatch, device, native, hip, expected):
    from examples.bridgedata.batches import training_precision

    calls = []

    def supported(*, including_emulation):
        assert including_emulation is False
        calls.append("supported")
        return native

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", lambda selected: calls.append(str(selected)) or nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    assert training_precision(torch.device(device)) == expected
    assert calls == (["cuda:1", "supported"] if device == "cuda:1" and hip is None else [])


def test_synthetic_batch_and_optimizer_step_synchronize_after_updating(cpu_training, monkeypatch):
    from examples.bridgedata.batches import Batch, optimizer_step, synthetic_batch

    cpu = torch.device("cpu")
    normal = {
        "state_mean": torch.full((7,), 2.0), "state_std": torch.ones(7),
        "action_mean": torch.full((7,), 3.0), "action_std": torch.ones(7),
    }
    batch = synthetic_batch(3, cpu, normal, cameras=1.5)
    assert batch.images.shape == (4, 3, 128, 128)
    assert batch.owners.tolist() == [0, 1, 2, 0]
    assert torch.equal(batch.state, normal["state_mean"].expand(3, -1))
    assert torch.equal(batch.action, normal["action_mean"].expand(3, -1))
    assert batch.instruction_ids.tolist() == [[1]] * 3

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.ones(7))

        def forward(self, _images, _owners, state, _instruction_ids):
            return state + self.bias

    net = TinyModel()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    device = torch.device("cuda:1")
    synchronized = []

    def sync(selected):
        assert selected == device
        assert torch.all(net.bias < 1)
        synchronized.append(selected)

    monkeypatch.setattr(Batch, "to", lambda self, selected: self)
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    assert optimizer_step(net, optimizer, batch, normal, device, precision="fp32") == 1.0
    assert synchronized == [device]


@pytest.mark.parametrize(("cameras", "expected"), [(0, []), (0.5, [0, 1])])
def test_warmup_scales_views_below_one_camera_per_step(cameras, expected):
    from examples.bridgedata.batches import synthetic_batch

    normal = {field: torch.zeros(7) for field in ("state_mean", "action_mean")}
    batch = synthetic_batch(4, torch.device("cpu"), normal, cameras=cameras)
    assert len(batch.state) == 4
    assert batch.owners.tolist() == expected
