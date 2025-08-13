import math
from typing import Optional, Tuple

import numpy as np

try:
    import soundfile as sf  # type: ignore
    _HAS_SF = True
except Exception:
    _HAS_SF = False

# Optional SciPy imports
try:
    from scipy.io import wavfile as scipy_wavfile  # type: ignore
    _HAS_SCIPY_WAV = True
except Exception:
    _HAS_SCIPY_WAV = False

try:
    from scipy.signal import resample_poly as scipy_resample_poly  # type: ignore
    _HAS_SCIPY_RESAMPLE = True
except Exception:
    _HAS_SCIPY_RESAMPLE = False

import wave


def _read_wav_builtin(path: str) -> Tuple[int, np.ndarray]:
    with wave.open(path, "rb") as wf:
        sample_rate = wf.getframerate()
        num_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        num_frames = wf.getnframes()
        raw = wf.readframes(num_frames)

    if sampwidth == 1:
        dtype = np.uint8  # WAV unsigned 8-bit
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        data = (data - 128.0) / 128.0
    elif sampwidth == 2:
        dtype = np.int16
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        dtype = np.int32
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if num_channels > 1:
        data = data.reshape(-1, num_channels)
        data = data.mean(axis=1)

    return sample_rate, data.astype(np.float32)


def _resample_numpy_linear(audio: np.ndarray, src_sr: int, tgt_sr: int) -> np.ndarray:
    if src_sr == tgt_sr:
        return audio.astype(np.float32)
    num_src = audio.shape[0]
    duration = num_src / float(src_sr)
    num_tgt = int(round(duration * tgt_sr))
    if num_src <= 1 or num_tgt <= 1:
        return np.zeros((num_tgt,), dtype=np.float32)
    t_src = np.linspace(0.0, duration, num_src, endpoint=False)
    t_tgt = np.linspace(0.0, duration, num_tgt, endpoint=False)
    resampled = np.interp(t_tgt, t_src, audio).astype(np.float32)
    return resampled


def load_audio_mono(
    path: str,
    target_sample_rate: int,
    duration_seconds: float,
    normalize: bool = True,
) -> np.ndarray:
    """
    Load an audio file as mono, resample to target_sample_rate, and
    trim/pad to duration_seconds. Returns float32 in [-1, 1].
    """
    if _HAS_SF:
        audio, sr = sf.read(path, always_2d=False)
        if isinstance(audio, np.ndarray) and audio.dtype.kind in ("i", "u"):
            max_int = np.iinfo(audio.dtype).max
            audio = audio.astype(np.float32) / float(max_int)
        else:
            audio = audio.astype(np.float32)
    elif _HAS_SCIPY_WAV:
        sr, audio_int = scipy_wavfile.read(path)  # type: ignore
        if audio_int.dtype.kind in ("i", "u"):
            max_int = np.iinfo(audio_int.dtype).max
            audio = audio_int.astype(np.float32) / float(max_int)
        else:
            audio = audio_int.astype(np.float32)
    else:
        sr, audio = _read_wav_builtin(path)

    # Convert to mono
    if isinstance(audio, np.ndarray) and audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    # Resample if needed
    if sr != target_sample_rate:
        if _HAS_SCIPY_RESAMPLE:
            gcd = math.gcd(sr, target_sample_rate)
            up = target_sample_rate // gcd
            down = sr // gcd
            audio = scipy_resample_poly(audio, up, down).astype(np.float32)
        else:
            audio = _resample_numpy_linear(audio, sr, target_sample_rate)
        sr = target_sample_rate

    num_target_samples = int(round(duration_seconds * target_sample_rate))

    # Trim or pad to exact length
    if audio.shape[0] > num_target_samples:
        audio = audio[:num_target_samples]
    elif audio.shape[0] < num_target_samples:
        pad_amount = num_target_samples - audio.shape[0]
        audio = np.pad(audio, (0, pad_amount), mode="constant")

    if normalize:
        peak = float(np.max(np.abs(audio)) + 1e-8)
        audio = audio / peak

    return audio.astype(np.float32)


def augment_gain(audio: np.ndarray, min_gain_db: float = -6.0, max_gain_db: float = 6.0) -> np.ndarray:
    gain_db = np.random.uniform(min_gain_db, max_gain_db)
    gain = 10.0 ** (gain_db / 20.0)
    return (audio * gain).astype(np.float32)


def augment_noise(audio: np.ndarray, snr_db: float = 30.0) -> np.ndarray:
    # Additive white Gaussian noise at a specified SNR
    rms_signal = np.sqrt(np.mean(audio ** 2) + 1e-12)
    rms_noise = rms_signal / (10.0 ** (snr_db / 20.0))
    noise = np.random.normal(0.0, rms_noise, size=audio.shape).astype(np.float32)
    return (audio + noise).astype(np.float32)


def augment_time_shift(audio: np.ndarray, max_shift_seconds: float, sample_rate: int) -> np.ndarray:
    max_shift = int(max_shift_seconds * sample_rate)
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift == 0:
        return audio
    if shift > 0:
        return np.pad(audio, (shift, 0), mode="constant")[: audio.shape[0]]
    else:
        shift = -shift
        return np.pad(audio, (0, shift), mode="constant")[shift:]