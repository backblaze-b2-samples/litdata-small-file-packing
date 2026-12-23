"""The behavior cloning network and its checkpoint format."""

import os
import re
from itertools import islice
from pathlib import Path

import torch
from torch import nn

BEHAVIOR_CLONING = "behavior_cloning"
ARCHITECTURE = "resnet18"
IMAGE_SIZE = (128, 128)
VECTOR_SIZE = 7
UNKNOWN_TOKEN_ID = 0
EMPTY_TOKEN_ID = 1
FIRST_WORD_ID = 2
PADDING_TOKEN_ID = -1
INSTRUCTION_EMBEDDING_DIM = 32
MAX_VOCAB_WORDS = 4096
MAX_INSTRUCTION_CHARS = 1024
MAX_INSTRUCTION_TOKENS = 64
WORD_PATTERN = re.compile(r"[^\W_]+")


def pick_device(requested: str | torch.device | None = None) -> tuple[torch.device, str]:
    """Resolve a requested device or prefer CUDA, MPS, and CPU in that order."""
    if requested is not None:
        device = torch.device(requested)
        if device.type not in {"cuda", "mps", "cpu"}:
            raise ValueError("Training device must be CUDA, MPS, or CPU")
        return device, f"Using {str(device).upper()} because it was requested."
    if torch.cuda.is_available():
        return torch.device("cuda"), "Using CUDA because a CUDA device is available."
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps"), "Using MPS because it is available and CUDA is unavailable."
    return torch.device("cpu"), "Using CPU because CUDA and MPS are unavailable."


def instruction_words(instruction: str) -> list[str]:
    text = instruction[:MAX_INSTRUCTION_CHARS].lower()[:MAX_INSTRUCTION_CHARS]
    matches = WORD_PATTERN.finditer(text)
    return [match.group() for match in islice(matches, MAX_INSTRUCTION_TOKENS)]


def encode_instruction(instruction: str, vocabulary: dict[str, int]) -> list[int]:
    return [vocabulary.get(word, UNKNOWN_TOKEN_ID) for word in instruction_words(instruction)] or [EMPTY_TOKEN_ID]


class BehaviorCloningNet(nn.Module):
    """Predict seven standardized actions from camera views, state, and instruction."""

    def __init__(self, instruction_vocab_size: int = 0):
        super().__init__()
        from torchvision.models import resnet18

        self.encoder = resnet18(weights=None)
        image_features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        text_dim = INSTRUCTION_EMBEDDING_DIM if instruction_vocab_size else 0
        self.head = nn.Sequential(
            nn.Linear(image_features + VECTOR_SIZE + text_dim, 256), nn.ReLU(), nn.Linear(256, VECTOR_SIZE),
        )
        self.instruction_embedding = (
            nn.Embedding(instruction_vocab_size, text_dim, padding_idx=UNKNOWN_TOKEN_ID) if text_dim else None
        )

    def forward(
        self, images: torch.Tensor, owners: torch.Tensor, state: torch.Tensor,
        instruction_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        encoded = self.encoder(images)
        views = encoded.new_zeros(len(state), encoded.shape[1]).index_add_(0, owners, encoded)
        counts = encoded.new_zeros(len(state)).index_add_(0, owners, encoded.new_ones(len(owners)))
        features = [views / counts.clamp_min(1).unsqueeze(1), state]
        if self.instruction_embedding is not None:
            if instruction_ids is None:
                instruction_ids = torch.full((len(state), 1), EMPTY_TOKEN_ID, dtype=torch.long, device=state.device)
            present = instruction_ids != PADDING_TOKEN_ID
            embedded = self.instruction_embedding(instruction_ids.clamp_min(0))
            counts = present.sum(dim=1, keepdim=True)
            pooled = (embedded * present.unsqueeze(-1)).sum(dim=1) / counts.clamp_min(1)
            features.append(torch.where(counts > 0, pooled, self.instruction_embedding.weight[EMPTY_TOKEN_ID]))
        return self.head(torch.cat(features, dim=1))


def save_checkpoint(model: BehaviorCloningNet, path: str | Path, config: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def _vocabulary_size(config: dict) -> int:
    if "instruction_vocabulary" not in config:
        return 0
    vocabulary = config["instruction_vocabulary"]
    if (
        not isinstance(vocabulary, dict)
        or len(vocabulary) > MAX_VOCAB_WORDS
        or any(
            not isinstance(word, str)
            or len(word) > MAX_INSTRUCTION_CHARS
            or not WORD_PATTERN.fullmatch(word)
            or type(word_id) is not int
            for word, word_id in vocabulary.items()
        )
        or set(vocabulary.values()) != set(range(FIRST_WORD_ID, len(vocabulary) + FIRST_WORD_ID))
    ):
        raise ValueError("Invalid checkpoint instruction vocabulary")
    return len(vocabulary) + FIRST_WORD_ID


def _validate_metadata(config: dict) -> None:
    dataset_id, version = config.get("dataset_id"), config.get("version")
    image_size = config.get("image_size")
    if (
        not isinstance(dataset_id, str) or not dataset_id
        or not ((type(version) is int and version > 0)
                or (isinstance(version, str) and re.fullmatch(r"v[1-9][0-9]*", version)))
        or any(type(config.get(field)) is not int or config[field] < 1
               for field in ("steps", "batch_size", "selected_epoch"))
        or config["selected_epoch"] > config["steps"]
        or type(config.get("split_seed")) is not int
        or not isinstance(image_size, (list, tuple)) or tuple(image_size) != IMAGE_SIZE
        or any(type(dimension) is not int for dimension in image_size)
    ):
        raise ValueError("Invalid checkpoint training metadata")
    normal = config.get("normalization")
    if not isinstance(normal, dict) or normal.keys() != {"state_mean", "state_std", "action_mean", "action_std"}:
        raise ValueError("Invalid checkpoint normalization")
    limit = torch.finfo(torch.float32).max
    for field, values in normal.items():
        if (
            not isinstance(values, (list, tuple)) or len(values) != VECTOR_SIZE
            or any(type(value) not in (int, float) or not -limit <= value <= limit for value in values)
            or (field.endswith("_std") and any(value <= 0 for value in values))
        ):
            raise ValueError("Invalid checkpoint normalization")


def load_checkpoint(path: str | Path) -> tuple[BehaviorCloningNet, dict]:
    """Check the file size before loading, then validate metadata and tensor layout."""
    with torch.device("meta"):
        largest_model = BehaviorCloningNet(MAX_VOCAB_WORDS + FIRST_WORD_ID)
    weight_bytes = sum(tensor.nbytes for tensor in largest_model.state_dict().values())
    # Leave one weight payload's worth of space for the vocabulary, metadata, and archive overhead.
    with Path(path).open("rb") as checkpoint:
        if os.fstat(checkpoint.fileno()).st_size > 2 * weight_bytes:
            raise ValueError("Checkpoint exceeds the size limit for this model. Train again to create a new checkpoint.")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload.get("config") if isinstance(payload, dict) else None
    if not isinstance(config, dict) or config.get("task") != BEHAVIOR_CLONING:
        raise ValueError("Expected a behavior cloning checkpoint")
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError("Incompatible behavior cloning checkpoint. Train again to create a ResNet-18 checkpoint.")
    vocabulary_size = _vocabulary_size(config)
    _validate_metadata(config)
    model = BehaviorCloningNet(vocabulary_size)
    weights, expected = payload.get("state_dict"), model.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys() or any(
        type(weight) is not torch.Tensor or weight.layout != torch.strided or weight.device.type != "cpu"
        or weight.shape != expected[name].shape or weight.dtype != expected[name].dtype
        or not torch.isfinite(weight).all().item()
        for name, weight in weights.items()
    ):
        raise ValueError("Invalid checkpoint model weights")
    model.load_state_dict(weights)
    return model.eval(), config
