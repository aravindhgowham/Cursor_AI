import os
import argparse
import numpy as np
import soundfile as sf


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--duration_sec", type=float, default=4.0)
    p.add_argument("--num_per_class", type=int, default=20)
    return p.parse_args()


def normalize(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    x /= (np.max(np.abs(x)) + 1e-8)
    return x


def synth_pass(sr: int, n: int) -> np.ndarray:
    t = np.linspace(0, n / sr, n, endpoint=False)
    # Strong fundamental and harmonics, smooth attack/decay
    f0 = 400.0
    x = 0.7 * np.sin(2 * np.pi * f0 * t)
    x += 0.3 * np.sin(2 * np.pi * 2 * f0 * t)
    x += 0.2 * np.sin(2 * np.pi * 3 * f0 * t)
    env = np.minimum(1.0, t / 0.2) * np.exp(-t / 3.5)
    x *= env
    return normalize(x)


def synth_fail(sr: int, n: int) -> np.ndarray:
    t = np.linspace(0, n / sr, n, endpoint=False)
    # Linear chirp from 300 Hz to 600 Hz
    f_start = 300.0
    f_end = 600.0
    T = n / sr
    k = (f_end - f_start) / T
    phase = 2 * np.pi * (f_start * t + 0.5 * k * t**2)
    x = 0.8 * np.sin(phase)
    x += 0.2 * np.random.normal(0, 0.5, size=n)
    # Fluttering envelope to simulate defects
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 5 * t)) * np.exp(-t / 3.0)
    x *= env
    return normalize(x)


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out_dir, "pass"), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "fail"), exist_ok=True)

    n = int(args.sample_rate * args.duration_sec)

    for i in range(args.num_per_class):
        x = synth_pass(args.sample_rate, n)
        sf.write(os.path.join(args.out_dir, "pass", f"p_{i:03d}.wav"), x, args.sample_rate, subtype="PCM_16")

    for i in range(args.num_per_class):
        x = synth_fail(args.sample_rate, n)
        sf.write(os.path.join(args.out_dir, "fail", f"f_{i:03d}.wav"), x, args.sample_rate, subtype="PCM_16")

    print(f"Dummy dataset written to {args.out_dir}")


if __name__ == "__main__":
    main()