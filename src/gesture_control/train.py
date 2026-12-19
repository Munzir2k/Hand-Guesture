"""Part 4: train the static pose classifier.   python -m gesture_control.train"""
import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

from gesture_control.config import ROOT, load_config
from gesture_control.models import StaticNet, save_checkpoint


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment_static(x):
    """(B,63) -> (B,63): random small rotation, size change and jitter per sample."""
    B = x.shape[0]
    p = x.view(B, 21, 3).clone()
    angle = (torch.rand(B, device=x.device) - 0.5) * 2 * np.deg2rad(15)   # +-15 degrees
    c, s = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    px, py = p[..., 0].clone(), p[..., 1].clone()
    p[..., 0] = c * px - s * py                                          # rotate around wrist
    p[..., 1] = s * px + c * py
    p = p * (1 + (torch.rand(B, 1, 1, device=x.device) - 0.5) * 0.2)     # +-10 % scale
    p = p + torch.randn_like(p) * 0.02                                   # landmark jitter
    return p.view(B, 63)


def split(y, val_split, seed, block=25):
    """Train/val split that keeps runs of 25 consecutive frames together."""
    groups = np.arange(len(y)) // block
    sgkf = StratifiedGroupKFold(n_splits=round(1 / val_split), shuffle=True, random_state=seed)
    return next(sgkf.split(np.zeros(len(y)), y, groups))


def run_epoch(model, loader, loss_fn, device, optimizer=None, augment=None):
    training = optimizer is not None
    model.train(training)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if augment is not None:
                xb = augment(xb)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)
    return loss_sum / total, correct / total


@torch.no_grad()
def predict(model, X, device):
    model.eval()
    return model(X.to(device)).argmax(1).cpu().numpy()


def plot_report(hist, cm, classes, out):
    import matplotlib.pyplot as plt
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(hist["tr_loss"], label="train"); ax[0].plot(hist["va_loss"], label="val")
    ax[0].set_title("loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["tr_acc"], label="train"); ax[1].plot(hist["va_acc"], label="val")
    ax[1].set_title("accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    ax[2].imshow(cm, cmap="Blues")
    n = len(classes)
    ax[2].set_xticks(range(n), classes, rotation=45, ha="right")
    ax[2].set_yticks(range(n), classes)
    for i in range(n):
        for j in range(n):
            ax[2].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax[2].set_xlabel("predicted"); ax[2].set_ylabel("true"); ax[2].set_title("confusion matrix (val)")
    plt.tight_layout()
    fig.savefig(out, dpi=120)
    print("saved plot ->", out)
    plt.show()


def train_static(cfg):
    t = cfg["training"]
    set_seed(t["seed"])
    data = np.load(cfg["paths"]["static_data"])
    X, y = data["X"], data["y"]
    classes = [str(c) for c in data["classes"]]

    tr, va = split(y, t["val_split"], t["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}   train: {len(tr)}   val: {len(va)}")

    Xt, yt = torch.tensor(X), torch.tensor(y)
    train_dl = DataLoader(TensorDataset(Xt[tr], yt[tr]), batch_size=t["batch_size"],
                          shuffle=True, drop_last=True)
    val_dl = DataLoader(TensorDataset(Xt[va], yt[va]), batch_size=256)

    model = StaticNet(n_classes=len(classes)).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=t["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t["static_epochs"])

    path = cfg["paths"]["static_weights"]
    hist = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": []}
    best = -1.0
    for epoch in range(1, t["static_epochs"] + 1):
        tl, ta = run_epoch(model, train_dl, loss_fn, device, optimizer, augment_static)
        vl, vacc = run_epoch(model, val_dl, loss_fn, device)
        scheduler.step()
        for key, value in zip(hist, (tl, ta, vl, vacc)):
            hist[key].append(value)
        if vacc >= best:                                   # keep the best epoch
            best = vacc
            save_checkpoint(path, model, classes, epoch=epoch, val_acc=vacc)
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:3d} | train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {vacc:.3f}")

    print(f"\nbest val acc {best:.3f}  saved -> {path}\n")
    model.load_state_dict(torch.load(path, map_location=device)["state_dict"])
    preds = predict(model, Xt[va], device)
    print(classification_report(y[va], preds, target_names=classes, digits=3))
    plot_report(hist, confusion_matrix(y[va], preds), classes, ROOT / "reports" / "static_training.png")


def main():
    parser = argparse.ArgumentParser(description="Train gesture models")
    parser.add_argument("--model", choices=["static"], default="static")
    args = parser.parse_args()
    cfg = load_config()
    if args.model == "static":
        train_static(cfg)


if __name__ == "__main__":
    main()
