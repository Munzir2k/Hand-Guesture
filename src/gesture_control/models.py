"""Neural networks. StaticNet = poses (Part 4). DynamicNet (swipes) is added in Part 7."""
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

    def forward(self, x):
        return self.net(x)


def save_checkpoint(path, model, classes, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": list(classes), "meta": meta}, path)


def load_static(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = StaticNet(n_classes=len(ckpt["classes"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["classes"]
