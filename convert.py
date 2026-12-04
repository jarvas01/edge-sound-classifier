"""
convert.py - export the trained model to Core ML.

Two kinds of model are written to models/:

  Frontend.mlpackage        audio (1, 16000)      -> logmel (1, 1, 40, 98)
      The feature extraction itself, exported as a model. The app never
      re-implements the DSP in Swift, so Python and iPhone features match.
      Always float32 (it is fixed math, not something we compress).

  SoundCNN_fp32.mlpackage   logmel (1, 1, 40, 98) -> probs (1, 5)
  SoundCNN_fp16.mlpackage   same network, 16-bit float weights
  SoundCNN_int8.mlpackage   same network, 8-bit integer weights

Run:  python convert.py
"""
import json
import math
import sys
from pathlib import Path

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch
import torch.nn as nn

import prepare_data as P
from train import SoundCNN

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"


# ---------------------------------------------------------------------------
# Feature extraction written with basic layers so Core ML can run it
# ---------------------------------------------------------------------------
class Frontend(nn.Module):
    """Same log-mel as prepare_data.log_mel, built from a convolution.

    An STFT is: slide a 400-sample frame over the audio every 160 samples and
    measure how much each frequency is present. "How much of frequency k" is a
    dot product of the frame with a cosine and a sine of that frequency
    (times the Hann window). A dot product with a sliding frame is exactly a
    1-D convolution with stride 160, so the kernels below ARE the STFT.
    """

    def __init__(self):
        super().__init__()
        n = torch.arange(P.N_FFT, dtype=torch.float64)
        k = torch.arange(P.N_FFT // 2 + 1, dtype=torch.float64).unsqueeze(1)  # 201 frequencies
        angle = 2 * math.pi * k * n / P.N_FFT
        window = torch.hann_window(P.N_FFT, dtype=torch.float64)
        kernels = torch.cat([torch.cos(angle) * window, torch.sin(angle) * window])  # (402, 400)
        self.register_buffer("kernels", kernels.float().unsqueeze(1))  # (402, 1, 400)
        self.register_buffer("mel_fb", P._mel.mel_scale.fb.clone())    # (201, 40) mel filters
        self.n_freq = P.N_FFT // 2 + 1

    def forward(self, audio):                       # (B, 16000)
        x = nn.functional.conv1d(audio.unsqueeze(1), self.kernels, stride=P.HOP_LENGTH)
        real, imag = x[:, :self.n_freq], x[:, self.n_freq:]
        power = real ** 2 + imag ** 2               # (B, 201, 98) power spectrum
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb).transpose(1, 2)  # (B, 40, 98)
        return torch.log(mel + P.LOG_EPS).unsqueeze(1)  # (B, 1, 40, 98)


class WithSoftmax(nn.Module):
    """The CNN outputs raw scores; softmax turns them into probabilities (sum = 1)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, logmel):
        return torch.softmax(self.model(logmel), dim=1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def to_coreml(module, example, in_name, out_name, precision):
    """Trace a PyTorch module and convert it to a Core ML ML Program."""
    traced = torch.jit.trace(module.eval(), example)
    return ct.convert(
        traced,
        inputs=[ct.TensorType(name=in_name, shape=example.shape)],
        outputs=[ct.TensorType(name=out_name)],
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.iOS17,
    )


def size_mb(path):
    """A .mlpackage is a folder: add up every file inside it."""
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    config = json.loads((DATA / "config.json").read_text())
    MODELS.mkdir(exist_ok=True)

    # 1) Frontend: first prove it matches the features used for training.
    frontend = Frontend()
    audio = torch.randn(4, P.WIN) * 0.1
    diff = (frontend(audio) - P.log_mel(audio).unsqueeze(1)).abs().max().item()
    print(f"frontend vs prepare_data.log_mel: max difference = {diff:.6f}")
    assert diff < 1e-2, "frontend does not match the training features"

    fe = to_coreml(frontend, torch.zeros(1, P.WIN), "audio", "logmel", ct.precision.FLOAT32)
    fe.save(str(MODELS / "Frontend.mlpackage"))

    # 2) Classifier in three precisions.
    cnn = SoundCNN(len(config["classes"]), config["mean"], config["std"])
    cnn.load_state_dict(torch.load(ROOT / "results" / "best_model.pt", map_location="cpu"))
    net = WithSoftmax(cnn).eval()
    example = torch.zeros(1, 1, P.N_MELS, 98)

    fp32 = to_coreml(net, example, "logmel", "probs", ct.precision.FLOAT32)
    fp16 = to_coreml(net, example, "logmel", "probs", ct.precision.FLOAT16)
    # int8: each weight tensor is stored as 8-bit integers plus one scale.
    # weight_threshold=0 means "quantize every layer, even the tiny ones".
    int8 = cto.linear_quantize_weights(
        fp32,
        config=cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", weight_threshold=0)
        ),
    )
    variants = {"fp32": fp32, "fp16": fp16, "int8": int8}

    print(f"\n{'model':<26}{'size (MB)':>10}")
    print(f"{'Frontend.mlpackage':<26}{size_mb(MODELS / 'Frontend.mlpackage'):>10.3f}")
    for name, m in variants.items():
        path = MODELS / f"SoundCNN_{name}.mlpackage"
        m.save(str(path))
        print(f"{path.name:<26}{size_mb(path):>10.3f}")

    # 3) Sanity check (Core ML can only RUN on macOS): compare with PyTorch.
    if sys.platform != "darwin":
        print("\nnot on macOS: skipping the prediction check")
        return
    one = (torch.randn(1, P.WIN) * 0.1).numpy().astype(np.float32)
    fe_out = fe.predict({"audio": one})["logmel"]
    fe_diff = np.abs(fe_out - P.log_mel(torch.from_numpy(one)).unsqueeze(1).numpy()).max()
    print(f"\nCore ML frontend vs PyTorch: max difference = {fe_diff:.6f}")

    X = np.load(DATA / "test.npz")["X"][::12]   # every 12th test window (~100)
    with torch.no_grad():
        torch_pred = net(torch.from_numpy(X)).argmax(1).numpy()
    for name, m in variants.items():
        pred = np.array([m.predict({"logmel": x[None]})["probs"].argmax() for x in X])
        print(f"{name}: agrees with PyTorch on {(pred == torch_pred).mean():.1%} of {len(X)} windows")


if __name__ == "__main__":
    main()
