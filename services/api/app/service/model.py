"""The behavior cloning model, its checkpoint format and runtime device selection."""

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


class BehaviorCloningNet(nn.Module):
    """Predict seven standardized actions from camera 0 and standardized state."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=4, padding=2), nn.ReLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(16 * 2 * 2 + 7, 64), nn.ReLU(), nn.Linear(64, 7))

    def forward(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((self.encoder(images), state), dim=1))


def save_checkpoint(model: nn.Module, path: str, config: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_checkpoint(path: str) -> tuple[BehaviorCloningNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload.get("config") if isinstance(payload, dict) else None
    if not isinstance(config, dict) or config.get("task") != BEHAVIOR_CLONING:
        raise ValueError("Expected a behavior cloning checkpoint")
    model = BehaviorCloningNet()
    model.load_state_dict(payload["state_dict"])
    return model.eval(), config
