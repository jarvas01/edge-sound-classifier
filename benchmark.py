"""
benchmark.py - size and test accuracy of every model variant.

Input : data/processed/test.npz, results/best_model.pt, models/*.mlpackage
Output: results/results.md             table: variant, size, accuracy
        results/confusion_matrix.png   confusion matrix of the fp32 model

Latency is NOT measured here: it must come from the iPhone (read it off the
app), because the Mac's chip is not the device we deploy to.

Run (macOS only, Core ML models cannot run elsewhere):  python benchmark.py
"""
import json
from pathlib import Path

import coremltools as ct
import matplotlib
matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from convert import size_mb
from train import SoundCNN

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
VARIANTS = ["fp32", "fp16", "int8"]


def coreml_predict(path, X):
    """Run a Core ML classifier on every test window, return predicted labels."""
    model = ct.models.MLModel(str(path))
    return np.array([model.predict({"logmel": x[None]})["probs"].argmax() for x in X])


def main():
    config = json.loads((DATA / "config.json").read_text())
    classes = config["classes"]
    test = np.load(DATA / "test.npz")
    X, y = test["X"], test["y"]

    # Reference: the original PyTorch model.
    cnn = SoundCNN(len(classes), config["mean"], config["std"])
    cnn.load_state_dict(torch.load(RESULTS / "best_model.pt", map_location="cpu"))
    cnn.eval()
    with torch.no_grad():
        torch_pred = cnn(torch.from_numpy(X)).argmax(1).numpy()

    rows = [("PyTorch (reference)", None, (torch_pred == y).mean(), 1.0)]
    preds = {}
    for v in VARIANTS:
        path = MODELS / f"SoundCNN_{v}.mlpackage"
        preds[v] = coreml_predict(path, X)
        rows.append((f"SoundCNN_{v}", size_mb(path), (preds[v] == y).mean(),
                     (preds[v] == torch_pred).mean()))

    # Results table (printed and saved as Markdown).
    lines = [
        f"Test set: {len(y)} windows. Frontend.mlpackage (shared, float32): "
        f"{size_mb(MODELS / 'Frontend.mlpackage'):.3f} MB.",
        "",
        "| Model | Size (MB) | Test accuracy | Same answer as PyTorch |",
        "|---|---|---|---|",
    ]
    for name, size, acc, agree in rows:
        size_text = "-" if size is None else f"{size:.3f}"
        lines.append(f"| {name} | {size_text} | {acc:.1%} | {agree:.1%} |")
    table = "\n".join(lines)
    print(table)
    (RESULTS / "results.md").write_text(table + "\n")

    # Confusion matrix of the fp32 Core ML model.
    cm = confusion_matrix(y, preds["fp32"], labels=list(range(len(classes))))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Blues", colorbar=False)
    plt.title("SoundCNN fp32 - test set (rows = true, columns = predicted)")
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=200)
    print(f"\nsaved {RESULTS / 'results.md'} and {RESULTS / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
