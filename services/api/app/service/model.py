"""A small frame-order model and runtime device selection."""

import torch
from torch import nn

from app.types.runs import DeviceInfo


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


class FrameOrderNet(nn.Module):
    """Score two images with the same encoder and predict whether the left frame came first."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
            nn.Flatten(), nn.Linear(24 * 4 * 4, 32), nn.ReLU(),
        )
        self.head = nn.Linear(32, 1, bias=False)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(right) - self.encoder(left)).squeeze(-1)


def save_checkpoint(model: nn.Module, path: str, config: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_checkpoint(path: str) -> tuple[FrameOrderNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = FrameOrderNet()
    model.load_state_dict(payload["state_dict"])
    return model, payload["config"]
