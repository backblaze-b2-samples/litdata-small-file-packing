"""Decode BridgeData steps and batch them for training."""

import json
from io import BytesIO
from math import isfinite
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image
from torch import nn

from . import model as cloning
from .item import CAMERA_FILES, packed_metadata
from .rlds import MAX_JPEG_BYTES

MAX_FRAME_DIMENSION = 2048


class Sample(NamedTuple):
    images: np.ndarray
    state: tuple[float, ...]
    action: tuple[float, ...]
    instruction: str


class Batch(NamedTuple):
    images: torch.Tensor
    owners: torch.Tensor
    state: torch.Tensor
    action: torch.Tensor
    instruction_ids: torch.Tensor

    def to(self, device: torch.device) -> "Batch":
        return Batch(*(value.to(device) for value in self))


def _decode_frame(body: bytes) -> Image.Image:
    if len(body) > MAX_JPEG_BYTES:
        raise RuntimeError("BridgeData JPEG exceeds the frame byte limit. Prepare the shard again.")
    try:
        with Image.open(BytesIO(body), formats=["JPEG"]) as image:
            if not 0 < min(image.size) <= max(image.size) <= MAX_FRAME_DIMENSION:
                raise RuntimeError("BridgeData JPEG exceeds the frame dimensions. Prepare the shard again.")
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise RuntimeError("BridgeData JPEG cannot be decoded within the frame dimensions. Prepare the shard again.") from None


def _sample(metadata: dict, frames: list[bytes]) -> Sample:
    # Keep decoded pixels compact while they travel from a worker to the training process.
    images = np.empty((len(frames), 3, *cloning.IMAGE_SIZE), dtype=np.uint8)
    for index, frame in enumerate(frames):
        pixels = _decode_frame(frame).resize(cloning.IMAGE_SIZE, Image.Resampling.BILINEAR)
        images[index] = np.asarray(pixels).transpose(2, 0, 1)
    return Sample(images, tuple(metadata["state"]), tuple(metadata["action"]), metadata["instruction"])


def from_packed(item: dict) -> Sample:
    """Decode the present cameras in slot order from an unmodified packed item."""
    metadata = packed_metadata(item)
    return _sample(metadata, [item[f"image_{slot}"] for slot in metadata["camera_slots"]])


def from_raw(files: dict[str, bytes]) -> Sample:
    """Decode the same sample from step.json and the original JPEG files."""
    slots = [slot for slot, name in enumerate(CAMERA_FILES) if name in files]
    try:
        metadata = json.loads(files["step.json"])
        if not isinstance(metadata["instruction"], str) or any(
            len(metadata[field]) != cloning.VECTOR_SIZE
            or not all(type(value) is float and isfinite(value) for value in metadata[field])
            for field in ("state", "action")
        ):
            raise ValueError
        declared = metadata["camera_slots"]
    except (KeyError, TypeError, ValueError, RecursionError):
        raise ValueError("Invalid BridgeData step.json. Prepare the shard again.") from None
    if declared != slots or files.keys() - {"step.json", *CAMERA_FILES}:
        raise ValueError("BridgeData camera files differ from step metadata. Prepare the shard again.")
    return _sample(metadata, [files[CAMERA_FILES[slot]] for slot in slots])


def collate(samples: list[Sample], vocabulary: dict[str, int]) -> Batch:
    """Concatenate camera views and map each image to its step in the batch."""
    images = torch.from_numpy(np.concatenate([sample.images for sample in samples])).float().div_(255)
    counts = torch.tensor([len(sample.images) for sample in samples])
    owners = torch.arange(len(samples)).repeat_interleave(counts, output_size=len(images))
    ids = nn.utils.rnn.pad_sequence(
        [torch.tensor(cloning.encode_instruction(sample.instruction, vocabulary)) for sample in samples],
        batch_first=True, padding_value=cloning.PADDING_TOKEN_ID,
    )
    return Batch(
        images, owners,
        torch.tensor([sample.state for sample in samples], dtype=torch.float32),
        torch.tensor([sample.action for sample in samples], dtype=torch.float32),
        ids,
    )


def training_precision(device: torch.device) -> str:
    """Use bf16 autocast only on NVIDIA GPUs with native bf16 support."""
    if device.type == "cuda" and torch.version.hip is None and torch.cuda.is_available():
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return "bf16"
    return "fp32"


def synthetic_batch(
    size: int, device: torch.device, normal: dict[str, torch.Tensor], *, cameras: float = 1.0,
) -> Batch:
    """Match the batch shape and average camera count for device warm-up."""
    views = round(size * cameras)
    return Batch(
        torch.zeros(views, 3, *cloning.IMAGE_SIZE, device=device), torch.arange(views, device=device) % size,
        normal["state_mean"].expand(size, -1), normal["action_mean"].expand(size, -1),
        torch.full((size, 1), cloning.EMPTY_TOKEN_ID, device=device),
    )


def optimizer_step(
    model: cloning.BehaviorCloningNet, optimizer: torch.optim.Optimizer, batch: Batch,
    normal: dict[str, torch.Tensor], device: torch.device, *, precision: str,
) -> float:
    """Train on one batch and wait for the device before returning."""
    images, owners, state, action, ids = batch.to(device)
    state = (state - normal["state_mean"]) / normal["state_std"]
    target = (action - normal["action_mean"]) / normal["action_std"]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        prediction = model(images, owners, state, ids)
    loss = nn.functional.mse_loss(prediction.float(), target)
    loss.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    value = loss.detach().item()
    if not isfinite(value):
        raise ValueError("Training loss is not finite. Check the data or lower the learning rate.")
    return value
