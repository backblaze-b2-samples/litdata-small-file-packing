"""The behavior cloning model, its checkpoint format and runtime device selection."""

import re
from itertools import islice

import torch
from torch import nn

from app.types.runs import BEHAVIOR_CLONING, DeviceInfo


def pick_device() -> torch.device:
    """First available of CUDA, then Apple MPS, then CPU. Never requires a GPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def detected_device() -> DeviceInfo:
    """What a run started now would use on this host, for the read-only run panel field."""
    return DeviceInfo(device=pick_device().type)


UNKNOWN_TOKEN_ID = 0
EMPTY_TOKEN_ID = 1
FIRST_WORD_ID = 2
PADDING_TOKEN_ID = -1
INSTRUCTION_EMBEDDING_DIM = 32
MAX_VOCAB_WORDS = 4096
MAX_INSTRUCTION_CHARS = 1024
MAX_INSTRUCTION_TOKENS = 64
WORD_PATTERN = re.compile(r"[^\W_]+")


def instruction_words(instruction: str) -> list[str]:
    text = instruction[:MAX_INSTRUCTION_CHARS].lower()[:MAX_INSTRUCTION_CHARS]
    matches = WORD_PATTERN.finditer(text)
    return [match.group() for match in islice(matches, MAX_INSTRUCTION_TOKENS)]


def encode_instruction(instruction: str, vocabulary: dict[str, int]) -> list[int]:
    return [vocabulary.get(word, UNKNOWN_TOKEN_ID) for word in instruction_words(instruction)] or [EMPTY_TOKEN_ID]


class BehaviorCloningNet(nn.Module):
    """Predict seven standardized actions from camera 0, state and instruction."""

    def __init__(self, instruction_vocab_size: int = 0):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=4, padding=2), nn.ReLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),
        )
        text_dim = INSTRUCTION_EMBEDDING_DIM if instruction_vocab_size else 0
        self.head = nn.Sequential(nn.Linear(16 * 2 * 2 + 7 + text_dim, 64), nn.ReLU(), nn.Linear(64, 7))
        # Earlier checkpoints have no instruction embedding.
        self.instruction_embedding = (
            nn.Embedding(instruction_vocab_size, text_dim, padding_idx=UNKNOWN_TOKEN_ID) if text_dim else None
        )

    def forward(
        self, images: torch.Tensor, state: torch.Tensor, instruction_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = [self.encoder(images), state]
        if self.instruction_embedding is not None:
            if instruction_ids is None:
                instruction_ids = torch.full((len(images), 1), EMPTY_TOKEN_ID, dtype=torch.long, device=images.device)
            present = instruction_ids != PADDING_TOKEN_ID
            embedded = self.instruction_embedding(instruction_ids.clamp_min(0))
            counts = present.sum(dim=1, keepdim=True)
            pooled = (embedded * present.unsqueeze(-1)).sum(dim=1) / counts.clamp_min(1)
            features.append(torch.where(counts > 0, pooled, self.instruction_embedding.weight[EMPTY_TOKEN_ID]))
        return self.head(torch.cat(features, dim=1))


def save_checkpoint(model: nn.Module, path: str, config: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_checkpoint(path: str) -> tuple[BehaviorCloningNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload.get("config") if isinstance(payload, dict) else None
    if not isinstance(config, dict) or config.get("task") != BEHAVIOR_CLONING:
        raise ValueError("Expected a behavior cloning checkpoint")
    vocab_size = 0
    if "instruction_vocabulary" in config:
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
        vocab_size = len(vocabulary) + FIRST_WORD_ID
    model = BehaviorCloningNet(vocab_size)
    model.load_state_dict(payload["state_dict"])
    return model.eval(), config
