import os
import glob
import argparse
from typing import List

import torch

from .model import HornCNN1D
from .audio_utils import load_audio_mono


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer Horn Sound Classifier")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--audio", type=str, default=None)
    parser.add_argument("--audio_dir", type=str, default=None)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--duration_sec", type=float, default=4.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def load_model(checkpoint_path: str, device: torch.device) -> HornCNN1D:
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = HornCNN1D()
    model.load_state_dict(ckpt["model_state"])  # type: ignore
    model.to(device)
    model.eval()
    return model


def gather_files(audio: str, audio_dir: str) -> List[str]:
    files: List[str] = []
    if audio:
        files.append(audio)
    if audio_dir:
        files.extend(sorted(glob.glob(os.path.join(audio_dir, "**", "*.wav"), recursive=True)))
    return files


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)

    files = gather_files(args.audio, args.audio_dir)
    if not files:
        raise RuntimeError("No audio files provided.")

    with torch.no_grad():
        for path in files:
            wave = load_audio_mono(
                path,
                target_sample_rate=args.sample_rate,
                duration_seconds=args.duration_sec,
                normalize=True,
            )
            x = torch.from_numpy(wave).unsqueeze(0).unsqueeze(0).to(device)
            logits = model(x)
            prob = torch.sigmoid(logits).item()
            decision = "PASS" if prob >= args.threshold else "FAIL"
            print(f"{path}: prob={prob:.4f} -> {decision}")


if __name__ == "__main__":
    main()