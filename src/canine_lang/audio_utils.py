"""Audio I/O, resampling, RMS normalization, and log-Mel spectrogram utilities.

Gracefully uses `soundfile` when installed (Colab / `[audio]` extra) and falls back
to `scipy.io.wavfile` so local environments work without extra binary dependencies.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from scipy import signal
from scipy.io import wavfile

try:
    import soundfile as sf  # type: ignore

    _HAS_SOUNDFILE = True
except ImportError:
    sf = None
    _HAS_SOUNDFILE = False

try:
    import librosa  # type: ignore

    _HAS_LIBROSA = True
except ImportError:
    librosa = None
    _HAS_LIBROSA = False


def _to_float32_mono(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        arr = arr.astype(np.float32) / 2147483648.0
    elif arr.dtype == np.uint8:
        arr = (arr.astype(np.float32) - 128.0) / 128.0
    else:
        arr = arr.astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)


def resample_audio(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resampling with exact GCD reduction."""
    if orig_sr == target_sr or waveform.size == 0:
        return waveform.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    resampled = signal.resample_poly(waveform, up, down)
    return np.clip(resampled, -1.0, 1.0).astype(np.float32, copy=False)


def _read_audio_ffmpeg(path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Decode arbitrary audio formats (e.g., .mp3) via ffmpeg into mono float32."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"ffmpeg not available to decode {path}")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"ffmpeg failed decoding {path}: {res.stderr.decode('utf-8', errors='replace')[:200]}")
    arr = np.frombuffer(res.stdout, dtype=np.float32).copy()
    return _to_float32_mono(arr), int(target_sr)


def read_audio_raw(path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """Read waveform as mono float32 in [-1, 1] and original sample rate.

    Supports WAV natively and MP3/M4A/FLAC via soundfile -> librosa -> ffmpeg fallbacks.
    """
    p = str(path)
    suffix = Path(p).suffix.lower()

    if _HAS_SOUNDFILE:
        try:
            data, sr = sf.read(p, dtype="float32", always_2d=False)
            return _to_float32_mono(data), int(sr)
        except Exception:
            pass

    if suffix == ".wav":
        sr, data = wavfile.read(p)
        return _to_float32_mono(data), int(sr)

    if _HAS_LIBROSA:
        try:
            data, sr = librosa.load(p, sr=None, mono=True)
            return _to_float32_mono(data), int(sr)
        except Exception:
            pass

    return _read_audio_ffmpeg(p, target_sr=16000)


def get_audio_duration(path: Union[str, Path]) -> float:
    """Return audio clip duration in seconds safely."""
    p = str(path)
    try:
        if _HAS_SOUNDFILE:
            try:
                info = sf.info(p)
                return float(info.duration)
            except Exception:
                pass
        if Path(p).suffix.lower() == ".wav":
            sr, data = wavfile.read(p)
            if sr <= 0:
                return 0.0
            return float(data.shape[0]) / float(sr)
        wav, sr = read_audio_raw(p)
        return float(wav.shape[0]) / float(sr) if sr > 0 else 0.0
    except Exception:
        return 0.0


def load_audio(
    path: Union[str, Path],
    target_sr: int = 16000,
    max_duration_sec: Optional[float] = None,
    random_crop: bool = False,
    rng: Optional[np.random.Generator] = None,
    normalize: bool = False,
) -> np.ndarray:
    """Load audio file, resample to `target_sr`, optionally crop/normalize.

    Returns a short zero array if the file is unreadable or empty so training batches
    do not crash on rare corrupt in-the-wild clips.
    """
    try:
        wav, sr = read_audio_raw(path)
    except Exception:
        min_len = int(target_sr * 0.25)
        return np.zeros(min_len, dtype=np.float32)

    if wav.size == 0:
        return np.zeros(int(target_sr * 0.25), dtype=np.float32)

    wav = resample_audio(wav, sr, target_sr)

    if max_duration_sec is not None:
        max_len = int(round(max_duration_sec * target_sr))
        if wav.shape[0] > max_len and max_len > 0:
            if random_crop:
                generator = rng if rng is not None else np.random.default_rng()
                start = int(generator.integers(0, wav.shape[0] - max_len + 1))
            else:
                start = (wav.shape[0] - max_len) // 2
            wav = wav[start : start + max_len]

    if normalize:
        wav = rms_normalize(wav)

    return np.ascontiguousarray(wav, dtype=np.float32)


def save_audio(path: Union[str, Path], waveform: np.ndarray, sr: int = 24000) -> Path:
    """Save mono float32 waveform to disk as WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wav = np.clip(_to_float32_mono(waveform), -1.0, 1.0)
    if _HAS_SOUNDFILE:
        sf.write(str(out), wav, int(sr), subtype="PCM_16")
    else:
        pcm16 = np.round(wav * 32767.0).astype(np.int16)
        wavfile.write(str(out), int(sr), pcm16)
    return out


def rms_normalize(
    waveform: np.ndarray,
    target_rms: float = 0.08,
    peak_limit: float = 0.95,
    eps: float = 1e-6,
) -> np.ndarray:
    """Normalize waveform energy to target RMS while preventing clipping."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size == 0:
        return wav
    rms = float(np.sqrt(np.mean(wav * wav) + eps))
    if rms < 1e-4:
        return wav
    scaled = wav * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > peak_limit:
        scaled = scaled * (peak_limit / peak)
    return np.ascontiguousarray(scaled, dtype=np.float32)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = 16000,
    n_fft: int = 512,
    n_mels: int = 64,
    fmin: float = 50.0,
    fmax: Optional[float] = None,
) -> np.ndarray:
    """Construct a triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    if fmax is None:
        fmax = sr / 2.0
    mel_points = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax)), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center == left:
            center += 1
        if right == center:
            right += 1
        for k in range(max(0, left), min(center, n_freqs)):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(max(0, center), min(right, n_freqs)):
            fb[m - 1, k] = (right - k) / float(right - center)
    return fb


def compute_log_mel(
    waveform: np.ndarray,
    sr: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    n_mels: int = 64,
) -> np.ndarray:
    """Compute log-Mel spectrogram (shape: n_mels x frames) using SciPy STFT."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.size < n_fft:
        wav = np.pad(wav, (0, n_fft - wav.size))
    noverlap = max(0, n_fft - hop_length)
    _, _, zxx = signal.stft(wav, fs=sr, nperseg=n_fft, noverlap=noverlap, boundary=None, padded=False)
    power = (np.abs(zxx) ** 2).astype(np.float32)
    fb = build_mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel = fb @ power
    return np.log(np.maximum(mel, 1e-8)).astype(np.float32)
