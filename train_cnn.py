"""Train the CNN mask classifier.   Usage: python train_cnn.py [--epochs 20] [--limit 2000]"""
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, TensorDataset

from config import CNN_PATH, MODELS_DIR
from sentinel.dataset import load_dataset, split
from sentinel.mask_cnn import MaskCNN, to_tensor

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--limit", type=int, default=None, help="max images per class (for quick runs)")
args = ap.parse_args()

torch.manual_seed(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"
X, y = load_dataset(limit_per_class=args.limit)
(Xtr, ytr), (Xva, yva), (Xte, yte) = split(X, y)
print(f"device={dev} train={len(Xtr)} val={len(Xva)} test={len(Xte)}")

Ttr, Tva, Tte = to_tensor(Xtr), to_tensor(Xva), to_tensor(Xte)
Ltr, Lva = torch.from_numpy(ytr).float(), torch.from_numpy(yva).float()
loader = DataLoader(TensorDataset(Ttr, Ltr), batch_size=args.batch, shuffle=True)


def augment(xb):
    """Random horizontal flip, brightness jitter and small translation (tensor ops, no torchvision)."""
    flip = torch.rand(xb.size(0), device=xb.device) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
    xb = (xb * (0.75 + 0.5 * torch.rand(xb.size(0), 1, 1, 1, device=xb.device))).clamp(0, 1)
    dx, dy = np.random.randint(-4, 5, size=2)
    return torch.roll(xb, shifts=(int(dy), int(dx)), dims=(2, 3))


model = MaskCNN().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
loss_fn = nn.BCEWithLogitsLoss()
best, bad = float("inf"), 0
MODELS_DIR.mkdir(exist_ok=True)

for ep in range(1, args.epochs + 1):
    model.train()
    run = 0.0
    for xb, yb in loader:
        xb, yb = augment(xb.to(dev)), yb.to(dev)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        run += loss.item() * len(xb)
    model.eval()
    with torch.no_grad():
        logits = model(Tva.to(dev))
        vloss = loss_fn(logits, Lva.to(dev)).item()
        vacc = ((logits > 0).float().cpu() == Lva).float().mean().item()
    print(f"epoch {ep:2d}  train_loss={run / len(Ttr):.4f}  val_loss={vloss:.4f}  val_acc={vacc:.3f}")
    if vloss < best - 1e-4:
        best, bad = vloss, 0
        torch.save(model.state_dict(), CNN_PATH)
    else:
        bad += 1
        if bad >= args.patience:
            print("early stopping")
            break

model.load_state_dict(torch.load(CNN_PATH, map_location=dev))
model.eval()
with torch.no_grad():
    pred = (model(Tte.to(dev)) > 0).long().cpu().numpy()
print("\nTest-set report (never seen during training):")
print(classification_report(yte, pred, target_names=["no mask", "mask"], digits=3))
print("saved ->", CNN_PATH)
