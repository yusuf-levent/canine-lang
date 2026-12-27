"""Pure NumPy/SciPy acoustic quality assessment and filtering for CanineLang v3.

Produces two complementary dataset views without external binary dependencies:
1. `is_valid_stt`: removes corrupt, unreadable, ultra-short, silent, or heavily clipped clips.
2. `is_clean_tts`: stricter high-SNR, low-flatness, low-clipping subset for TTS & ablations.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import signal

from canine_lang.audio_utils import read_audio_raw, resample_audio


@dataclass
class ClipQuality:
    duration_sec: float
    rms_db: float
    peak_abs: float
    clipping_ratio: float
    snr_db: float
    active_ratio: float
    spectral_flatness: float
    speech_music_ratio: float
    quality_score: float
    is_valid_stt: bool
    is_clean_tts: bool
    reject_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _unreadable_quality(reason: str = "unreadable") -> ClipQuality:
    return ClipQuality(
        duration_sec=0.0,
        rms_db=-120.0,
        peak_abs=0.0,
        clipping_ratio=0.0,
        snr_db=0.0,
        active_ratio=0.0,
        spectral_flatness=1.0,
        speech_music_ratio=0.0,
        quality_score=0.0,
        is_valid_stt=False,
        is_clean_tts=False,
        reject_reason=reason,
    )


def analyze_waveform_quality(wav: np.ndarray, sr: int = 16000) -> ClipQuality:
    """Compute acoustic quality metrics for a mono float32 waveform in [-1, 1]."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    if arr.size == 0 or sr <= 0:
        return _unreadable_quality("empty")

    duration_sec = float(arr.size) / float(sr)
    peak_abs = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-6)))
    clipping_ratio = float(np.mean(np.abs(arr) >= 0.99))

    # Frame-level RMS (25 ms window, 10 ms hop)
    win = max(16, int(round(0.025 * sr)))
    hop = max(8, int(round(0.010 * sr)))
    if arr.size >= win:
        n_frames = 1 + (arr.size - win) // hop
        idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = arr[idx]
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    else:
        frame_rms = np.array([rms], dtype=np.float32)

    p15 = float(np.percentile(frame_rms, 15))
    p90 = float(np.percentile(frame_rms, 90))
    snr_db = float(20.0 * np.log10((p90 + 1e-8) / (p15 + 1e-8)))

    active_thresh = max(p15 * 2.5, 0.015)
    active_mask = frame_rms > active_thresh
    active_ratio = float(np.mean(active_mask))

    # Spectral flatness & steady low-mid band proxy via STFT
    n_fft = min(512, max(64, 1 << int(np.floor(np.log2(max(64, arr.size))))))
    noverlap = n_fft // 2
    if arr.size >= n_fft:
        freqs, _, zxx = signal.stft(
            arr,
            fs=sr,
            nperseg=n_fft,
            noverlap=noverlap,
            boundary=None,
            padded=False,
        )
        power = (np.abs(zxx) ** 2).astype(np.float64) + 1e-12  # (F, T_stft)
        frame_energy = power.sum(axis=0)
        stft_thresh = max(float(np.percentile(frame_energy, 15)) * 2.0, 1e-7)
        stft_active = frame_energy > stft_thresh
        active_power = power[:, stft_active] if np.any(stft_active) else power

        geo_mean = np.exp(np.mean(np.log(active_power), axis=0))
        arith_mean = np.mean(active_power, axis=0) + 1e-12
        spectral_flatness = float(np.clip(np.mean(geo_mean / arith_mean), 0.0, 1.0))

        # Transparent acoustic proxy for steady background speech/music (100-350 Hz dominance
        # weighted by low frame-to-frame spectral flux).
        band_mask = (freqs >= 100.0) & (freqs <= 350.0)
        if np.any(band_mask):
            band_energy_ratio = float(
                np.mean(power[band_mask, :].sum(axis=0) / np.maximum(frame_energy, 1e-12))
            )
        else:
            band_energy_ratio = 0.0

        if power.shape[1] >= 2:
            norm_pow = power / np.maximum(frame_energy[None, :], 1e-12)
            flux = float(np.mean(np.sqrt(np.sum(np.diff(norm_pow, axis=1) ** 2, axis=0))))
            steadiness = float(np.clip(1.0 - (flux / 0.35), 0.0, 1.0))
        else:
            steadiness = 0.0
        speech_music_ratio = float(np.clip(band_energy_ratio * (0.4 + 0.6 * steadiness), 0.0, 1.0))
    else:
        spectral_flatness = 1.0
        speech_music_ratio = 0.0

    # Composite quality score in [0, 1]
    snr_score = float(np.clip(snr_db / 30.0, 0.0, 1.0))
    clip_score = float(np.clip(1.0 - clipping_ratio / 0.05, 0.0, 1.0))
    act_score = float(np.clip(active_ratio / 0.40, 0.0, 1.0))
    tonal_score = float(np.clip(1.0 - spectral_flatness / 0.60, 0.0, 1.0))
    bg_score = float(np.clip(1.0 - speech_music_ratio / 0.80, 0.0, 1.0))
    quality_score = float(
        np.clip(
            0.35 * snr_score
            + 0.20 * clip_score
            + 0.15 * act_score
            + 0.20 * tonal_score
            + 0.10 * bg_score,
            0.0,
            1.0,
        )
    )

    reject_reason: Optional[str] = None
    if duration_sec < 0.15:
        reject_reason = "too_short"
    elif rms_db <= -48.0:
        reject_reason = "silent"
    elif clipping_ratio >= 0.05:
        reject_reason = "clipped"
    elif active_ratio < 0.05:
        reject_reason = "inactive"

    is_valid_stt = reject_reason is None
    is_clean_tts = bool(
        is_valid_stt
        and 0.35 <= duration_sec <= 6.0
        and snr_db >= 12.0
        and clipping_ratio < 0.01
        and spectral_flatness < 0.35
        and quality_score >= 0.60
    )

    return ClipQuality(
        duration_sec=round(duration_sec, 4),
        rms_db=round(rms_db, 3),
        peak_abs=round(peak_abs, 4),
        clipping_ratio=round(clipping_ratio, 6),
        snr_db=round(snr_db, 3),
        active_ratio=round(active_ratio, 4),
        spectral_flatness=round(spectral_flatness, 4),
        speech_music_ratio=round(speech_music_ratio, 4),
        quality_score=round(quality_score, 4),
        is_valid_stt=is_valid_stt,
        is_clean_tts=is_clean_tts,
        reject_reason=reject_reason,
    )


def analyze_file_quality(audio_path: str | Path, target_sr: int = 16000) -> ClipQuality:
    """Read an audio file from disk and evaluate its acoustic quality safely."""
    p = Path(audio_path)
    if not p.exists():
        return _unreadable_quality("unreadable")
    try:
        wav, sr = read_audio_raw(p)
        if wav.size == 0 or sr <= 0:
            return _unreadable_quality("unreadable")
        if sr != target_sr:
            wav = resample_audio(wav, sr, target_sr)
        return analyze_waveform_quality(wav, sr=target_sr)
    except Exception:
        return _unreadable_quality("unreadable")


def annotate_manifest_quality(
    df: pd.DataFrame,
    target_sr: int = 16000,
    max_workers: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Annotate every row in a manifest DataFrame with acoustic quality metrics."""
    out = df.copy()
    quality_cols = [
        "rms_db",
        "snr_db",
        "clipping_ratio",
        "active_ratio",
        "spectral_flatness",
        "speech_music_ratio",
        "quality_score",
        "is_valid_stt",
        "is_clean_tts",
        "reject_reason",
    ]
    if out.empty:
        for col in quality_cols:
            out[col] = pd.Series(dtype="object")
        return out, {
            "total_clips": 0,
            "valid_stt_count": 0,
            "valid_stt_rate": 0.0,
            "clean_tts_count": 0,
            "clean_tts_rate": 0.0,
            "reject_reasons": {},
            "by_dataset": {},
        }

    workers = int(max_workers) if max_workers is not None else min(8, os.cpu_count() or 4)
    paths = out["audio_path"].astype(str).tolist()
    total_paths = len(paths)
    if workers > 1 and total_paths > 16:
        results: List[ClipQuality] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, res in enumerate(
                pool.map(lambda p: analyze_file_quality(p, target_sr=target_sr), paths, chunksize=64),
                start=1,
            ):
                results.append(res)
                if idx % 15000 == 0 or idx == total_paths:
                    print(f"[clean] processed {idx}/{total_paths} clips...", flush=True)
    else:
        results = []
        for idx, p in enumerate(paths, start=1):
            results.append(analyze_file_quality(p, target_sr=target_sr))
            if idx % 15000 == 0:
                print(f"[clean] processed {idx}/{total_paths} clips...", flush=True)

    for col in quality_cols:
        out[col] = [getattr(r, col) for r in results]

    total = len(out)
    valid_cnt = int(out["is_valid_stt"].astype(bool).sum())
    clean_cnt = int(out["is_clean_tts"].astype(bool).sum())
    reject_counts = out["reject_reason"].dropna().astype(str).value_counts().to_dict()

    by_dataset: Dict[str, Dict[str, object]] = {}
    if "dataset" in out.columns:
        for ds_name, grp in out.groupby("dataset"):
            n_ds = len(grp)
            v_ds = int(grp["is_valid_stt"].astype(bool).sum())
            c_ds = int(grp["is_clean_tts"].astype(bool).sum())
            by_dataset[str(ds_name)] = {
                "total": n_ds,
                "valid_stt": v_ds,
                "valid_stt_rate": round(v_ds / max(1, n_ds), 4),
                "clean_tts": c_ds,
                "clean_tts_rate": round(c_ds / max(1, n_ds), 4),
                "rejected_rate": round((n_ds - v_ds) / max(1, n_ds), 4),
                "mean_quality_score": round(float(grp["quality_score"].astype(float).mean()), 4),
                "mean_snr_db": round(float(grp["snr_db"].astype(float).mean()), 3),
                "reject_reasons": {
                    str(k): int(v) for k, v in grp["reject_reason"].dropna().astype(str).value_counts().items()
                },
            }

    summary: Dict[str, object] = {
        "total_clips": total,
        "valid_stt_count": valid_cnt,
        "valid_stt_rate": round(valid_cnt / max(1, total), 4),
        "clean_tts_count": clean_cnt,
        "clean_tts_rate": round(clean_cnt / max(1, total), 4),
        "rejected_rate": round((total - valid_cnt) / max(1, total), 4),
        "reject_reasons": {str(k): int(v) for k, v in reject_counts.items()},
        "by_dataset": by_dataset,
    }
    return out, summary
