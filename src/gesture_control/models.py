"""Neural networks. StaticNet = poses (Part 4). DynamicNet = swipes (Part 7)."""
import torch
from torch import nn


class StaticNet(nn.Module):
    """MLP: 63 normalized landmark values -> one score (logit) per pose."""

    def __init__(self, in_dim=63, n_classes=6, hidden=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x):                 # x: (B, 63)
        return self.net(x)


class DynamicNet(nn.Module):
    """GRU: 30 frames x 65 features -> one score per swipe class."""

    def __init__(self, in_dim=65, n_classes=5, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, n_classes))

    def forward(self, x):                 # x: (B, T, 65)
        _, h = self.gru(x)                # h: (layers, B, hidden) = memory after the last frame
        return self.head(h[-1])           # use the top layer's final memory


def save_checkpoint(path, model, classes, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "meta": meta}, path)


def _load(path, model_cls, device):
    ckpt = torch.load(path, map_location=device)
    model = model_cls(n_classes=len(ckpt["classes"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["classes"]


def load_static(path, device="cpu"):
    return _load(path, StaticNet, device)


def load_dynamic(path, device="cpu"):
    return _load(path, DynamicNet, device)
