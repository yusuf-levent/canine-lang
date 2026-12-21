"""Extract aligned Tri-Modal windows from InterPet4D:
- Audio features (WavLM / trained CanineSTT encoder, 10 Hz, 768D)
- RGB Video features (CLIP ViT-B/32, 2 FPS, 512D)
- 3D Dog Skeleton features (cleanup_smal feature, 10 Hz, 213D) + 3D dynamics targets
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from canine_lang.audio_utils import load_audio
from canine_lang.constants import INTERACTION_BEHAVIOR_LABELS, INTERACTION_BEHAVIOR_TO_ID
from canine_lang.models.multimodal_model import VisionFeatureExtractor
from canine_lang.models.stt_model import CanineSTTModel


def _pool_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Temporally resample/pool a 2D array `[T, D]` -> `[target_len, D]` cleanly."""
    if seq.shape[0] == 0:
        return np.zeros((target_len, seq.shape[1]), dtype=np.float32)
    if seq.shape[0] == target_len:
        return seq.astype(np.float32, copy=False)
    edges = np.linspace(0, seq.shape[0], target_len + 1, dtype=int)
    out = np.zeros((target_len, seq.shape[1]), dtype=np.float32)
    for i in range(target_len):
        s, e = edges[i], max(edges[i] + 1, edges[i + 1])
        out[i] = seq[s:min(e, seq.shape[0])].mean(axis=0)
    return out


def compute_3d_dynamics(motion_win: np.ndarray) -> np.ndarray:
    """Compute [root_speed, rotation_energy, vertical_delta] from cleaned SMAL (T, 213)."""
    if motion_win.shape[0] < 2 or motion_win.shape[1] < 213:
        return np.zeros(3, dtype=np.float32)
    root_t = motion_win[:, 210:213]  # [x, y, z]
    vel = np.diff(root_t, axis=0)
    root_speed = float(np.mean(np.linalg.norm(vel, axis=-1)))
    rot_diff = np.diff(motion_win[:, :210], axis=0)
    rot_energy = float(np.mean(np.abs(rot_diff)))
    vertical_delta = float(root_t[-1, 2] - root_t[0, 2])
    return np.asarray([root_speed, rot_energy, vertical_delta], dtype=np.float32)


def load_smal_features(smal_path: str | Path, clip_duration: float) -> Tuple[np.ndarray, np.ndarray]:
    """Load `feature (T, 213)` and approximate timestamps from InterPet4D cleanup_smal `.npz`."""
    p = Path(smal_path)
    if not p.exists():
        return np.zeros(0, dtype=np.float32), np.zeros((0, 213), dtype=np.float32)
    data = np.load(str(p), allow_pickle=False)
    feat = np.asarray(data["feature"], dtype=np.float32)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    t_len = feat.shape[0]
    if t_len == 0:
        return np.zeros(0, dtype=np.float32), np.zeros((0, 213), dtype=np.float32)
    if clip_duration > 0:
        ts = np.linspace(0.0, clip_duration, t_len, endpoint=False, dtype=np.float32)
    else:
        ts = np.arange(t_len, dtype=np.float32) / 30.0
    return ts, feat


@torch.no_grad()
def extract_audio_backbone_feats(
    wav: np.ndarray,
    stt_model: CanineSTTModel,
    target_steps: int,
    device: str = "cpu",
) -> np.ndarray:
    """Run WavLM/dummy backbone on a 16 kHz window and pool frames to `[target_steps, 768]`."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.shape[0] < 640:
        wav = np.pad(wav, (0, 640 - wav.shape[0]))
    wav_t = torch.from_numpy(wav).unsqueeze(0).to(device)
    mask_t = torch.ones_like(wav_t, dtype=torch.long)
    use_cuda_bf16 = str(device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
        out = stt_model.backbone(input_values=wav_t, attention_mask=mask_t, output_hidden_states=True)
    hs = out.last_hidden_state[0].float().cpu().numpy()  # (T_a, H)
    return _pool_sequence(hs, target_steps)


def extract_interpet_windows(
    manifest_df: pd.DataFrame,
    stt_model: CanineSTTModel,
    vision_extractor: Optional[VisionFeatureExtractor] = None,
    window_sec: float = 4.0,
    hop_sec: float = 2.0,
    audio_fps: float = 10.0,
    video_fps: float = 2.0,
    motion_fps: float = 10.0,
    device: str = "cpu",
) -> List[Dict[str, object]]:
    """Slice InterPet4D clips into aligned Tri-Modal feature windows."""
    a_steps = max(4, int(round(window_sec * audio_fps)))
    v_steps = max(2, int(round(window_sec * video_fps)))
    m_steps = max(4, int(round(window_sec * motion_fps)))
    sr = 16000
    win_samples = int(round(window_sec * sr))
    hop_samples = int(round(hop_sec * sr))
    num_beh = len(INTERACTION_BEHAVIOR_LABELS)

    records: List[Dict[str, object]] = []
    for _, row in tqdm(manifest_df.iterrows(), total=len(manifest_df), desc="Extracting Tri-Modal windows"):
        wav = load_audio(row["audio_path"], target_sr=sr, max_duration_sec=60.0)
        clip_dur = max(float(row.get("duration_sec", 0.0) or 0.0), wav.shape[0] / sr)

        # Behavior multi-hot vector
        beh_vec = np.zeros(num_beh, dtype=np.float32)
        for b in str(row.get("behaviors", "") or "").split("|"):
            idx = INTERACTION_BEHAVIOR_TO_ID.get(b.strip())
            if idx is not None:
                beh_vec[idx] = 1.0

        # Pre-extract video CLIP embeddings for full clip once
        v_ts = np.zeros(0, dtype=np.float32)
        v_feats_full = np.zeros((0, 512), dtype=np.float32)
        vid_path = str(row.get("video_path", "") or "")
        if vision_extractor is not None and vid_path and Path(vid_path).exists():
            v_ts, v_feats_full = vision_extractor.extract_video_features(
                vid_path, target_fps=video_fps, max_seconds=60.0
            )

        # Load cleaned 3D SMAL skeleton features
        m_ts, m_feats_full = load_smal_features(str(row.get("smal_path", "") or ""), clip_duration=clip_dur)

        # Slide windows across audio
        starts = list(range(0, max(1, wav.shape[0] - win_samples + 1), hop_samples))
        if wav.shape[0] < win_samples:
            starts = [0]

        for w_idx, s_sample in enumerate(starts):
            e_sample = min(wav.shape[0], s_sample + win_samples)
            if e_sample - s_sample < sr // 2:
                continue
            t0 = s_sample / sr
            t1 = e_sample / sr

            a_feats = extract_audio_backbone_feats(wav[s_sample:e_sample], stt_model, target_steps=a_steps, device=device)

            has_v = False
            v_win = np.zeros((v_steps, v_feats_full.shape[1] if v_feats_full.ndim == 2 and v_feats_full.shape[1] > 0 else 512), dtype=np.float32)
            if v_ts.size > 0:
                vm = (v_ts >= t0) & (v_ts <= t1)
                if vm.any():
                    v_win = _pool_sequence(v_feats_full[vm], v_steps)
                    has_v = True

            has_m = False
            m_win = np.zeros((m_steps, 213), dtype=np.float32)
            dyn = np.zeros(3, dtype=np.float32)
            if m_ts.size > 0:
                mm = (m_ts >= t0) & (m_ts <= t1)
                if mm.sum() >= 2:
                    raw_m = m_feats_full[mm]
                    m_win = _pool_sequence(raw_m, m_steps)
                    dyn = compute_3d_dynamics(raw_m)
                    has_m = True

            records.append(
                {
                    "clip_id": str(row["clip_id"]),
                    "dog_id": str(row["dog_id"]),
                    "window_idx": w_idx,
                    "audio_feats": torch.from_numpy(a_feats.astype(np.float16)),
                    "vision_feats": torch.from_numpy(v_win.astype(np.float16)),
                    "motion_feats": torch.from_numpy(m_win.astype(np.float16)),
                    "has_vision": has_v,
                    "has_motion": has_m,
                    "has_dynamics": has_m,
                    "dynamics_targets": torch.from_numpy(dyn),
                    "behavior_targets": torch.from_numpy(beh_vec),
                }
            )
    return records


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Extract aligned InterPet4D Tri-Modal feature windows.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--stt-ckpt", type=str, default=None, help="Optional trained CanineSTT checkpoint.")
    parser.add_argument("--backbone-type", type=str, default="wavlm", choices=["wavlm", "dummy"])
    parser.add_argument("--vision-type", type=str, default="siglip", choices=["siglip", "clip", "dummy", "none"])
    parser.add_argument("--clip-model-name", type=str, default="google/siglip-base-patch16-224")
    parser.add_argument("--window-sec", type=float, default=4.0)
    parser.add_argument("--hop-sec", type=float, default=2.0)
    args = parser.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.stt_ckpt and Path(args.stt_ckpt).exists():
        from canine_lang.evaluation.evaluate import load_stt_from_checkpoint

        print(f"[load] Using trained STT backbone from {args.stt_ckpt}")
        stt_model = load_stt_from_checkpoint(args.stt_ckpt, device=device)
    else:
        print(f"[load] Using base backbone_type={args.backbone_type}")
        stt_model = CanineSTTModel(
            backbone_type=args.backbone_type,
            neck_dim=128 if args.backbone_type == "dummy" else 512,
            neck_layers=1 if args.backbone_type == "dummy" else 2,
            neck_heads=4 if args.backbone_type == "dummy" else 8,
            unfreeze_top_k_layers=0,
        ).to(device)
    stt_model.eval()

    vision_ext = None
    if args.vision_type != "none":
        vision_ext = VisionFeatureExtractor(
            model_name=args.clip_model_name,
            vision_type=args.vision_type,
            device=device,
        )

    df = pd.read_csv(args.manifest)
    for split in ("train", "val", "test"):
        sdf = df[df["split"] == split].reset_index(drop=True)
        if sdf.empty:
            continue
        recs = extract_interpet_windows(
            sdf,
            stt_model=stt_model,
            vision_extractor=vision_ext,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            device=device,
        )
        save_path = out / f"mm_features_{split}.pt"
        torch.save(recs, save_path)
        print(f"[done] Saved {len(recs)} {split} tri-modal windows -> {save_path}")


if __name__ == "__main__":
    main()
