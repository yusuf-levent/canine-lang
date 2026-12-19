"""Multimodal video + audio analyzer combining OpenCV motion energy with CanineSTT predictions."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from canine_lang.audio_utils import load_audio
from canine_lang.models.stt_model import CanineSTTModel


def compute_motion_energy_series(
    video_path: str | Path,
    sample_fps: float = 4.0,
    max_seconds: float = 60.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute normalized frame-difference motion energy timeline using OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    step = max(1, int(round(native_fps / max(0.5, sample_fps))))
    max_frames = int(round(native_fps * max_seconds))

    prev_gray: Optional[np.ndarray] = None
    times: List[float] = []
    energies: List[float] = []

    frame_idx = 0
    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            if prev_gray is not None:
                diff = float(np.mean(np.abs(gray - prev_gray)))
                times.append(frame_idx / native_fps)
                energies.append(diff)
            prev_gray = gray
        frame_idx += 1

    cap.release()
    if not energies:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    e_arr = np.asarray(energies, dtype=np.float32)
    peak = float(np.max(e_arr))
    if peak > 1e-5:
        e_arr = e_arr / peak
    return np.asarray(times, dtype=np.float32), e_arr


def extract_audio_ffmpeg(video_path: str | Path, out_wav: Path, sr: int = 16000) -> bool:
    """Extract mono PCM16 WAV from a video file using ffmpeg if available."""
    if shutil.which("ffmpeg") is None:
        return False
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "wav",
        str(out_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return res.returncode == 0 and out_wav.exists()


def fuse_audio_and_motion(
    audio_pred: Dict[str, object],
    mean_motion: float,
    peak_motion: float,
) -> str:
    """Fuse vocal intent/arousal with physical motion level into Turkish context note."""
    if peak_motion >= 0.65 or mean_motion >= 0.35:
        motion_level = "yüksek hareket (aktif/koşma/zıplama)"
    elif mean_motion >= 0.15:
        motion_level = "orta hareket (yürüme/yönelme)"
    else:
        motion_level = "düşük hareket (sabit/bekleme)"

    arousal = str(audio_pred["arousal"]["label"])  # type: ignore[index]
    activity = str(audio_pred["activity"]["label"])  # type: ignore[index]
    if arousal == "high" and mean_motion >= 0.3:
        note = "Ses enerjisi ve beden hareketi birlikte yüksek — güçlü oyun veya uyarı tepkisi."
    elif arousal == "high" and mean_motion < 0.15:
        note = "Ses yüksek ama gövde sabit — uzaktan bir şeye odaklanma veya havlayarak alarm verme olabilir."
    else:
        note = f"Hareket yoğunluğu ile ses uyumu normal görünüyor (tahmini bağlam: {activity})."
    return f"Hareket Seviyesi: {motion_level} (ort={mean_motion:.2f}, tepe={peak_motion:.2f})\nÇok Modlu Yorum: {note}"


def analyze_video(
    video_path: str | Path,
    stt_model: CanineSTTModel,
    window_sec: float = 3.0,
    device: str = "cpu",
) -> Dict[str, object]:
    """Analyze a video file by fusing sliding-window visual motion energy with CanineSTT predictions."""
    times, motion = compute_motion_energy_series(video_path)
    mean_motion = float(np.mean(motion)) if motion.size else 0.0
    peak_motion = float(np.max(motion)) if motion.size else 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        has_audio = extract_audio_ffmpeg(video_path, wav_path, sr=16000)
        if not has_audio:
            return {
                "has_audio": False,
                "motion_mean": round(mean_motion, 4),
                "motion_peak": round(peak_motion, 4),
                "segments": [],
                "summary_tr": "ffmpeg bulunamadı veya videoda ses kanalı yok; yalnızca hareket enerjisi hesaplandı.",
            }
        wav = load_audio(wav_path, target_sr=16000, max_duration_sec=60.0)

    win_samples = int(round(window_sec * 16000))
    segments: List[Dict[str, object]] = []
    for start in range(0, len(wav), win_samples):
        end = min(len(wav), start + win_samples)
        if end - start < 4000:
            continue
        t0 = start / 16000.0
        t1 = end / 16000.0
        m_mask = (times >= t0) & (times <= t1) if times.size else np.zeros(0, dtype=bool)
        seg_motion = float(np.mean(motion[m_mask])) if m_mask.any() else 0.0
        pred = stt_model.predict_waveform(wav[start:end], sr=16000, device=device)
        segments.append(
            {
                "start_sec": round(t0, 2),
                "end_sec": round(t1, 2),
                "motion_energy": round(seg_motion, 3),
                "activity": pred["activity"]["label"],  # type: ignore[index]
                "arousal": pred["arousal"]["label"],  # type: ignore[index]
                "valence": pred["valence"]["label"],  # type: ignore[index]
                "edbu_tokens": pred["edbu_tokens"],
            }
        )

    global_pred = stt_model.predict_waveform(wav[: min(len(wav), 6 * 16000)], sr=16000, device=device)
    fusion_note = fuse_audio_and_motion(global_pred, mean_motion=mean_motion, peak_motion=peak_motion)
    return {
        "has_audio": True,
        "motion_mean": round(mean_motion, 4),
        "motion_peak": round(peak_motion, 4),
        "global_prediction": global_pred,
        "segments": segments,
        "summary_tr": f"{global_pred['summary_tr']}\n\n{fusion_note}",
    }
