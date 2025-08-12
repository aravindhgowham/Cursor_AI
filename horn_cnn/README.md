# Horn Waveform Pass/Fail Classifier (1D CNN)

Advanced 1D CNN to classify horn direct waveforms as Pass/Fail. Includes data loader, augmentation, training loop with AMP, and inference.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data format

- Provide CSVs for train and validation with columns:
  - `filepath`: absolute or relative path to a `.npy`, `.wav`, or `.csv` file containing one mono waveform column
  - `label`: either `pass` or `fail` (you can customize in config)

Example `train.csv`:

```csv
filepath,label
/data/horn/train/p001.npy,pass
/data/horn/train/f104.wav,fail
```

## Config

Edit `configs/default.yaml`:
- `data.train_csv`, `data.val_csv`
- `data.labels`: mapping of class name to integer id
- `model`: channels and features
- `training`: hyperparameters

## Train

Run from the project root so relative imports work:
```bash
python -m src.train --config configs/default.yaml
```

Artifacts saved to `outputs/<timestamp>/`.

## Inference

Single file:
```bash
python -m src.predict --config configs/default.yaml --checkpoint outputs/<timestamp>/best.ckpt --input /path/to/sample.wav
```

Directory (recursively finds `.wav`/`.npy`/`.csv`):
```bash
python -m src.predict --config configs/default.yaml --checkpoint outputs/<timestamp>/best.ckpt --input /data/horn/test_dir --save_csv preds.csv
```