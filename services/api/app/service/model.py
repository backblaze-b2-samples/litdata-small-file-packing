"""A small fused sensor model (well under 1M parameters) and runtime device selection."""

import torch
from torch import nn

from app.types.datasets import LABELS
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


class FusedSensorNet(nn.Module):
    """Tiny CNN (frame) + PointNet-style shared MLP and max-pool (lidar) + MLP (telemetry)."""

    def __init__(self, telemetry_dim: int = 11, num_classes: int = len(LABELS)):
        super().__init__()
        self.frame = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.lidar = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU())
        self.telemetry = nn.Sequential(nn.Linear(telemetry_dim, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(32 + 64 + 32, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, frame: torch.Tensor, lidar: torch.Tensor, telemetry: torch.Tensor) -> torch.Tensor:
        f = self.frame(frame.permute(0, 3, 1, 2).float() / 255.0)
        pts = self.lidar(lidar.float() / 10.0).max(dim=1).values
        t = self.telemetry(telemetry.float())
        return self.head(torch.cat([f, pts, t], dim=1))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(model: nn.Module, path: str, config: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_checkpoint(path: str) -> tuple[FusedSensorNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = FusedSensorNet()
    model.load_state_dict(payload["state_dict"])
    return model, payload["config"]
