"""
export_onnx.py - export the trained model for the web demo.

The browser cannot run Core ML, so this writes the same network in ONNX
format, which ONNX Runtime Web runs inside any browser. One file does it all:

    docs/model.onnx    audio (1, 16000)  ->  probs (1, 5)
                       = Frontend (log-mel) + SoundCNN + softmax

Run:  pip install onnx onnxruntime
      python export_onnx.py
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime
import torch
import torch.nn as nn

import prepare_data as P
from convert import Frontend
from train import SoundCNN

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "model.onnx"


class WebModel(nn.Module):
    """Raw audio in, class probabilities out."""

    def __init__(self, cnn):
        super().__init__()
        self.frontend = Frontend()   # same log-mel as training (see convert.py)
        self.cnn = cnn

    def forward(self, audio):
        return torch.softmax(self.cnn(self.frontend(audio)), dim=1)


def main():
    config = json.loads((DATA / "config.json").read_text())
    cnn = SoundCNN(len(config["classes"]), config["mean"], config["std"])
    cnn.load_state_dict(torch.load(ROOT / "results" / "best_model.pt", map_location="cpu"))
    model = WebModel(cnn).eval()

    OUT.parent.mkdir(exist_ok=True)
    torch.onnx.export(
        model, torch.zeros(1, P.WIN), str(OUT),
        input_names=["audio"], output_names=["probs"],
        opset_version=17, dynamo=False,
    )

    # Check: the ONNX file must give the same probabilities as PyTorch.
    audio = (torch.randn(8, 1, P.WIN) * 0.1)
    session = onnxruntime.InferenceSession(str(OUT))
    worst = 0.0
    for a in audio:
        onnx_probs = session.run(None, {"audio": a.numpy()})[0]
        with torch.no_grad():
            torch_probs = model(a).numpy()
        worst = max(worst, float(np.abs(onnx_probs - torch_probs).max()))
    print(f"saved {OUT}  ({OUT.stat().st_size / 1e6:.3f} MB)")
    print(f"ONNX vs PyTorch: max probability difference = {worst:.6f}")


if __name__ == "__main__":
    main()
