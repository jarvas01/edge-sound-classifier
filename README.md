# Edge Sound Classifier

A small neural network that listens through the iPhone microphone and names what it hears, **entirely on the device**: speech, clapping, keyboard typing, background noise or silence. Built as the final project for CPS 4851 Foundations of Edge AI (Kean University, Fall 2026) by Jonathan Argudo.

<img src="results/app_screenshot.png" width="260" alt="SoundApp running on an iPhone 17 Pro">

**Try it in your browser:** https://jarvas01.github.io/edge-sound-classifier/


## Results

Measured on a held-out test set of 1,208 one-second windows, and on an iPhone 17 Pro.

| Model | Size | Test accuracy | Latency, CPU only | Latency, CPU + Neural Engine |
|---|---|---|---|---|
| float32 | 0.254 MB | 93.8% | 0.51 ms | 0.64 ms |
| float16 | 0.134 MB | 93.8% | 0.43 ms | 0.42 ms |
| int8 weights | 0.075 MB | 93.9% | 0.55 ms | 0.59 ms |

- **Compression cost no accuracy.** The int8 model is 3.4 times smaller than float32 and agrees with the original PyTorch model on 99.8% of test windows; float16 agrees on 100%.
- **Every variant is far faster than real time.** Feature extraction plus classification takes about 1.5 ms, and the app only needs one prediction every 500 ms.
- **The Neural Engine did not help.** At 61k parameters the network is so small that all six settings land within about 0.2 ms of each other. For a model this size, compression buys storage and memory, not speed.
- **Weakest class: clapping** (73% recall). It is confused with noise and keyboard, which are also short, broadband sounds.

Latency is the classifier alone, read from the app's rolling average of 20 inferences; treat differences under 0.1 ms as noise. "int8" means 8-bit weights; arithmetic at run time is still floating point.

![Confusion matrix](results/confusion_matrix.png)

## How it works

```
microphone -> 16 kHz mono -> 1 s window -> log-mel spectrogram (40 x 98) -> CNN -> 5 probabilities
```

- **Data.** ESC-50 (clapping, keyboard, six noise categories), Speech Commands (speech), generated low-level noise (silence), plus 20 of my own iPhone recordings per class. 4,344 training, 1,211 validation and 1,208 test windows. Splits are made per recording, so windows from one clip never appear in both training and test.
- **Model.** Four blocks of convolution, batch norm, ReLU and max-pooling, then global average pooling and one linear layer: 60,901 parameters. Trained with class weights and with random volume and time-shift augmentation.
- **Same features in Python and on the phone.** The log-mel computation is exported as its own Core ML model (`Frontend`), so the app contains no hand-written signal processing. Its output matches the Python features to within 0.000002.
- **App.** SwiftUI and AVAudioEngine. It keeps the latest second of audio, classifies twice a second, and lets you switch model variant and compute unit while showing live latency.

## Repository

| Path | Purpose |
|---|---|
| `prepare_data.py` | Builds the train, validation and test sets of log-mel spectrograms |
| `train.py` | Defines and trains the CNN, saves the best checkpoint |
| `convert.py` | Exports the frontend and the float32, float16 and int8 Core ML models |
| `benchmark.py` | Size and test accuracy per variant, confusion matrix |
| `export_onnx.py` | Exports the model to ONNX for the web demo |
| `docs/` | Web demo served by GitHub Pages: page, ONNX model, runtime |
| `models/` | The four exported `.mlpackage` models |
| `results/` | Checkpoint, results table, confusion matrix, screenshot |
| `SoundApp/` | Xcode project for the iPhone app |

## Run it

The exported models are included, so the app can be built without retraining: open the Xcode project in `SoundApp/`, choose your team under Signing & Capabilities, and run on an iPhone.

To reproduce training (Python 3.12; coremltools does not support 3.14):

```bash
python3.12 -m venv .venv312 && source .venv312/bin/activate
pip install torch torchaudio coremltools librosa soundfile numpy scikit-learn matplotlib

mkdir -p data/raw/speech_commands
git clone --depth 1 https://github.com/karolpiczak/ESC-50 data/raw/ESC-50
curl -L http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz | tar xz -C data/raw/speech_commands

python prepare_data.py   # optional: add your own clips to data/raw/own/<class>/*.wav first
python train.py
python convert.py        # macOS only
python benchmark.py      # macOS only
```

My own recordings are not in the repository, so a retrained model will score slightly differently.

## Limitations

- Five classes only; anything else is forced into one of them.
- Latency was read off the screen, not measured with a profiler.
- The test set shares microphones and rooms with the training data, so accuracy in a new environment will be lower.

## Data credits

- ESC-50: K. J. Piczak, "ESC: Dataset for Environmental Sound Classification" (CC BY-NC).
- Speech Commands v0.02: P. Warden, Google (CC BY 4.0).
