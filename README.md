# Horn Sound Classification (Pass/Fail)

End-to-end horn quality classification from raw 4-second waveforms using a 1D CNN with residual blocks, depthwise separable convolutions, squeeze-and-excitation (SE) blocks, batch normalization, and dropout.

## Setup

```bash
# Recommended: Docker
make docker-build

# Or local venv (Python 3.10/3.11 recommended)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# Install CPU torch first on non-CUDA hosts
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1
pip install -r requirements.txt
```

## Data Layout

Expected directory structure:

```
DATA_ROOT/
  pass/
    sample_001.wav
    sample_002.wav
    ...
  fail/
    sample_101.wav
    ...
```

- Audio should be mono or stereo WAV at any sample rate; it will be resampled to the configured sample rate and trimmed/padded to the configured duration (default 4.0s).

## Training

```bash
# Docker (recommended)
make train DATA=$(pwd)/DATA ARTIFACTS=$(pwd)/artifacts

# Local
python -m horn_classifier.train \
  --data_dir /path/to/DATA_ROOT \
  --epochs 40 \
  --batch_size 32 \
  --lr 1e-3 \
  --sample_rate 16000 \
  --duration_sec 4.0 \
  --num_workers 4
```

Artifacts (best checkpoint and logs) are saved to `artifacts/` by default.

## Inference

```bash
# Docker (recommended)
make infer DATA=$(pwd)/DATA ARTIFACTS=$(pwd)/artifacts

# Local - Single file
python -m horn_classifier.infer \
  --checkpoint artifacts/best_model.pt \
  --audio /path/to/horn.wav \
  --sample_rate 16000 \
  --duration_sec 4.0

# Local - Directory of files
python -m horn_classifier.infer \
  --checkpoint artifacts/best_model.pt \
  --audio_dir /path/to/folder \
  --sample_rate 16000 \
  --duration_sec 4.0
```

Outputs class probabilities and PASS/FAIL decisions (threshold = 0.5).

## Notes

- Uses BCEWithLogitsLoss (single-logit binary classification).
- Mixed precision training is enabled automatically when CUDA is available.
- Early stopping and cosine LR schedule included.
- Minimal audio augmentations included (gain, noise, shift). Adjust in `horn_classifier/data.py`.