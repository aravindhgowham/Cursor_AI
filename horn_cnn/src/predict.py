import argparse
import glob
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from .utils import load_config, load_waveform, normalize_waveform, pad_or_truncate
from .model import HornWaveNet


SUPPORTED_EXT = {".wav", ".npy", ".csv"}


def collect_files(input_path: str) -> List[str]:
    input_path = os.path.abspath(input_path)
    if os.path.isfile(input_path):
        return [input_path]
    files: List[str] = []
    for ext in SUPPORTED_EXT:
        files.extend(glob.glob(os.path.join(input_path, f"**/*{ext}"), recursive=True))
    return sorted(set(files))


def predict_on_files(cfg: Dict, ckpt_path: str, inputs: List[str], threshold: float) -> List[Dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HornWaveNet(
        in_channels=cfg["model"].get("in_channels", 1),
        base_channels=cfg["model"].get("base_channels", 32),
        channel_multipliers=cfg["model"].get("channel_multipliers", [1, 2, 4, 8]),
        kernel_size=cfg["model"].get("kernel_size", 7),
        dropout=cfg["model"].get("dropout", 0.2),
        use_squeeze_excitation=cfg["model"].get("use_squeeze_excitation", True),
        use_temporal_attention=cfg["model"].get("use_temporal_attention", True),
        num_classes=cfg["model"].get("num_classes", 2),
    ).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])  # type: ignore
    model.eval()

    index_to_label = {int(v): k for k, v in cfg["data"]["labels"].items()}

    results: List[Dict] = []
    with torch.no_grad():
        for path in inputs:
            wave = load_waveform(path)
            wave = pad_or_truncate(wave, cfg["data"]["target_length"])
            wave = normalize_waveform(
                wave,
                standardize=cfg["data"].get("standardize", True),
                normalize=cfg["data"].get("normalize", True),
            )
            x = torch.from_numpy(wave).float().unsqueeze(0).unsqueeze(0).to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            prob_fail = float(probs[1])  # index 1 assumed to be 'fail'
            pred_index = int(np.argmax(probs))
            pred_label = index_to_label.get(pred_index, str(pred_index))
            is_fail = int(prob_fail >= threshold)
            results.append({
                "filepath": path,
                "prob_fail": prob_fail,
                "pred_label": pred_label,
                "pass_fail": "fail" if is_fail else "pass",
            })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict pass/fail for horn waveforms")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help="File or directory to predict on")
    parser.add_argument("--threshold", type=float, default=None, help="Optional decision threshold for 'fail' class")
    parser.add_argument("--save_csv", type=str, default=None, help="Optional path to save predictions as CSV")
    args = parser.parse_args()

    cfg = load_config(args.config)
    threshold = args.threshold if args.threshold is not None else float(cfg["training"].get("threshold", 0.5))

    files = collect_files(args.input)
    if not files:
        raise SystemExit(f"No supported files found in: {args.input}")

    results = predict_on_files(cfg, args.checkpoint, files, threshold)

    # Print summary
    for r in results[:5]:
        print(r)
    print(f"Total files: {len(results)}")

    if args.save_csv:
        import pandas as pd
        df = pd.DataFrame(results)
        df.to_csv(args.save_csv, index=False)
        print(f"Saved predictions to {args.save_csv}")


if __name__ == "__main__":
    main()