Test set: 1208 windows. Frontend.mlpackage (shared, float32): 0.681 MB.

| Model | Size (MB) | Test accuracy | Same answer as PyTorch |
|---|---|---|---|
| PyTorch (reference) | - | 93.8% | 100.0% |
| SoundCNN_fp32 | 0.254 | 93.8% | 100.0% |
| SoundCNN_fp16 | 0.134 | 93.8% | 100.0% |
| SoundCNN_int8 | 0.075 | 93.9% | 99.8% |
