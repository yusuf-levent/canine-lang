"""Multimodal video + audio analyzer combining OpenCV motion energy with CanineSTT predictions."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from canine_lang.audio_utils import load_audio
from canine_lang.constants import INTERACTION_BEHAVIOR_LABELS, format_multimodal_tr
from canine_lang.models.multimodal_model import CanineMultimodalModel, VisionFeatureExtractor
from canine_lang.models.stt_model import CanineSTTModel
from canine_lang.training.extract_mm_features import _pool_sequence, extract_audio_backbone_feats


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
    mm_model: Optional[CanineMultimodalModel] = None,
    vision_extractor: Optional[VisionFeatureExtractor] = None,
    window_sec: float = 4.0,
    video_fps: float = 2.0,
    device: str = "cpu",
) -> Dict[str, object]:
    """Analyze a video file combining:
    - Audio decoding via `stt_model` (EDBU + intent/emotion)
    - Learned RGB Video + Audio (+ optional 3D) fusion via `mm_model` + CLIP `vision_extractor`
    - OpenCV frame-diff motion energy timeline
    """
    times, motion = compute_motion_energy_series(video_path)
    mean_motion = float(np.mean(motion)) if motion.size else 0.0
    peak_motion = float(np.max(motion)) if motion.size else 0.0

    # Pre-extract CLIP/SigLIP RGB features if either trained mm_model OR zero-shot vision_extractor is active
    v_ts = np.zeros(0, dtype=np.float32)
    v_feats_full = np.zeros((0, 768), dtype=np.float32)
    if vision_extractor is not None:
        v_ts, v_feats_full = vision_extractor.extract_video_features(
            video_path, target_fps=video_fps, max_seconds=60.0
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        has_audio = extract_audio_ffmpeg(video_path, wav_path, sr=16000)
        if not has_audio:
            mm_only = None
            if mm_model is not None and v_feats_full.shape[0] > 0:
                dummy_a = np.zeros((max(4, int(round(window_sec * 10))), mm_model.audio_dim), dtype=np.float32)
                zs_only = vision_extractor.zero_shot_behavior_probs(v_feats_full[:8]) if vision_extractor is not None else None
                mm_only = mm_model.predict_multimodal(dummy_a, vision_feats=v_feats_full[:8], zero_shot_probs=zs_only, device=device)
            return {
                "has_audio": False,
                "motion_mean": round(mean_motion, 4),
                "motion_peak": round(peak_motion, 4),
                "multimodal_prediction": mm_only,
                "segments": [],
                "summary_tr": (
                    mm_only["summary_tr"]
                    if mm_only is not None
                    else "ffmpeg bulunamadı veya videoda ses kanalı yok; yalnızca hareket enerjisi hesaplandı."
                ),
            }
        wav = load_audio(wav_path, target_sr=16000, max_duration_sec=60.0)

    win_samples = int(round(window_sec * 16000))
    a_steps = max(4, int(round(window_sec * 10.0)))
    v_steps = max(2, int(round(window_sec * video_fps)))
    segments: List[Dict[str, object]] = []

    for start in range(0, len(wav), win_samples):
        end = min(len(wav), start + win_samples)
        if end - start < 4000:
            continue
        t0 = start / 16000.0
        t1 = end / 16000.0
        seg_wav = wav[start:end]
        m_mask = (times >= t0) & (times <= t1) if times.size else np.zeros(0, dtype=bool)
        seg_motion = float(np.mean(motion[m_mask])) if m_mask.any() else 0.0
        pred = stt_model.predict_waveform(seg_wav, sr=16000, device=device)

        seg_entry: Dict[str, object] = {
            "start_sec": round(t0, 2),
            "end_sec": round(t1, 2),
            "motion_energy": round(seg_motion, 3),
            "activity": pred["activity"]["label"],  # type: ignore[index]
            "arousal": pred["arousal"]["label"],  # type: ignore[index]
            "valence": pred["valence"]["label"],  # type: ignore[index]
            "edbu_tokens": pred["edbu_tokens"],
        }
        if mm_model is not None:
            a_feats = extract_audio_backbone_feats(seg_wav, stt_model, target_steps=a_steps, device=device)
            v_win = None
            zs_win = None
            if v_ts.size > 0:
                vm = (v_ts >= t0) & (v_ts <= t1)
                if vm.any():
                    raw_v = v_feats_full[vm]
                    v_win = _pool_sequence(raw_v, v_steps)
                    if vision_extractor is not None:
                        zs_win = vision_extractor.zero_shot_behavior_probs(raw_v)
            mm_seg = mm_model.predict_multimodal(
                a_feats,
                vision_feats=v_win,
                zero_shot_probs=zs_win,
                device=device,
            )
            seg_entry["behaviors"] = mm_seg["top_behaviors"]
            seg_entry["av_alignment"] = mm_seg["audio_vision_alignment"]
        elif vision_extractor is not None and v_ts.size > 0:
            vm = (v_ts >= t0) & (v_ts <= t1)
            if vm.any():
                zs_win = vision_extractor.zero_shot_behavior_probs(v_feats_full[vm])
                if zs_win is not None:
                    ranked_zs = sorted(zs_win.items(), key=lambda kv: -kv[1])
                    seg_entry["behaviors"] = [{"label": k, "prob": round(v, 4)} for k, v in ranked_zs[:3]]
        segments.append(seg_entry)

    global_wav = wav[: min(len(wav), int(round(window_sec * 16000)))]
    global_pred = stt_model.predict_waveform(global_wav, sr=16000, device=device)
    fusion_note = fuse_audio_and_motion(global_pred, mean_motion=mean_motion, peak_motion=peak_motion)

    mm_global = None
    summary_tr = f"{global_pred['summary_tr']}\n\n{fusion_note}"
    if mm_model is not None:
        ga = extract_audio_backbone_feats(global_wav, stt_model, target_steps=a_steps, device=device)
        raw_gv = v_feats_full[v_ts <= window_sec] if (v_ts.size > 0 and (v_ts <= window_sec).any()) else None
        gv = _pool_sequence(raw_gv, v_steps) if raw_gv is not None else None
        zs_global = vision_extractor.zero_shot_behavior_probs(raw_gv) if (vision_extractor is not None and raw_gv is not None) else None
        mm_global = mm_model.predict_multimodal(
            ga,
            vision_feats=gv,
            stt_pred=global_pred,
            zero_shot_probs=zs_global,
            device=device,
        )
        summary_tr = f"{mm_global['summary_tr']}\n\n{fusion_note}"
    elif vision_extractor is not None and v_feats_full.shape[0] > 0:
        zs_global = vision_extractor.zero_shot_behavior_probs(v_feats_full)
        if zs_global is not None:
            ranked_zs = sorted(zs_global.items(), key=lambda kv: -kv[1])
            mm_global = {
                "active_modalities": ["audio", "siglip_zero_shot"],
                "behavior_probs": zs_global,
                "top_behaviors": [{"label": k, "prob": round(v, 4)} for k, v in ranked_zs[:4]],
            }
            mm_global["summary_tr"] = format_multimodal_tr(mm_global, stt_pred=global_pred)
            summary_tr = f"{mm_global['summary_tr']}\n\n{fusion_note}"

    return {
        "has_audio": True,
        "motion_mean": round(mean_motion, 4),
        "motion_peak": round(peak_motion, 4),
        "global_prediction": global_pred,
        "multimodal_prediction": mm_global,
        "segments": segments,
        "summary_tr": summary_tr,
    }
