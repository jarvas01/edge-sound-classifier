"""
train.py - train a small CNN on the log-mels made by prepare_data.py.

Input : data/processed/{train,val,test}.npz + config.json
Output: results/best_model.pt   (weights with the best validation accuracy)

Run:  python train.py
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

EPOCHS = 30
BATCH = 64
LR = 1e-3
SEED = 0


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def conv_block(c_in, c_out):
    """3x3 convolution -> batch norm -> ReLU -> 2x2 max pool (halves H and W)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SoundCNN(nn.Module):
    """Input: log-mel (B, 1, 40, 98). Output: one score (logit) per class.

    About 60k parameters = ~0.24 MB in float32, well under the 1 MB target.
    """

    def __init__(self, n_classes, mean, std):
        super().__init__()
        # Normalization constants live inside the model (saved in the
        # checkpoint), so training, conversion and the app all use the same ones.
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))
        self.features = nn.Sequential(
            conv_block(1, 16),    # (16, 20, 49)
            conv_block(16, 32),   # (32, 10, 24)
            conv_block(32, 64),   # (64,  5, 12)
            conv_block(64, 64),   # (64,  2,  6)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)   # average over time and frequency -> (64,)
        self.dropout = nn.Dropout(0.3)        # regularization: fights overfitting
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(self.dropout(x))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_split(name, device):
    d = np.load(DATA / f"{name}.npz")
    return torch.from_numpy(d["X"]).to(device), torch.from_numpy(d["y"]).to(device)


def augment(x):
    """Cheap augmentation, done directly on the log-mel batch.

    1) Random volume: multiplying audio by a gain ADDS a constant to the
       log-mel. +-1.4 here is about +-6 dB, so the model copes with loud/quiet.
    2) Random time shift: roll each batch up to 10 frames (0.1 s) so the
       model does not care where in the window the sound starts.
    """
    gain = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) * 2 - 1) * 1.4
    shift = int(torch.randint(-10, 11, (1,)))
    return torch.roll(x + gain, shifts=shift, dims=3)


@torch.no_grad()
def predict(model, X):
    model.eval()
    return torch.cat([model(X[i:i + 256]).argmax(1) for i in range(0, len(X), 256)])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    config = json.loads((DATA / "config.json").read_text())
    classes = config["classes"]

    Xtr, ytr = load_split("train", device)
    Xva, yva = load_split("val", device)
    Xte, yte = load_split("test", device)

    model = SoundCNN(len(classes), config["mean"], config["std"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  parameters={n_params:,}  (~{n_params * 4 / 1e6:.2f} MB in float32)")

    # Class weights: rare classes (clapping, keyboard) count more in the loss,
    # so the model cannot win by only being good at the big classes.
    counts = torch.bincount(ytr, minlength=len(classes)).float()
    weights = counts.sum() / (len(classes) * counts)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    RESULTS.mkdir(exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(Xtr), device=device)   # new shuffle each epoch
        total_loss = 0.0
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            loss = loss_fn(model(augment(Xtr[idx])), ytr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)

        val_acc = (predict(model, Xva) == yva).float().mean().item()
        saved = ""
        if val_acc > best_acc:   # keep only the best model seen so far
            best_acc = val_acc
            torch.save(model.state_dict(), RESULTS / "best_model.pt")
            saved = "  <- saved"
        print(f"epoch {epoch:2d}  loss {total_loss / len(Xtr):.3f}  val acc {val_acc:.3f}{saved}")

    # Final check on the test set, which was never used during training.
    model.load_state_dict(torch.load(RESULTS / "best_model.pt"))
    pred = predict(model, Xte).cpu().numpy()
    true = yte.cpu().numpy()
    labels = list(range(len(classes)))
    print(f"\nbest val acc {best_acc:.3f}   TEST acc {(pred == true).mean():.3f}\n")
    print(classification_report(true, pred, labels=labels, target_names=classes, digits=3, zero_division=0))
    print("confusion matrix (rows = true class, columns = predicted):")
    print(confusion_matrix(true, pred, labels=labels))


if __name__ == "__main__":
    main()
