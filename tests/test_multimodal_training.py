from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from canine_lang.audio_utils import save_audio
from canine_lang.config import get_multimodal_config
from canine_lang.constants import INTERACTION_BEHAVIOR_LABELS, extract_interpet_behaviors
from canine_lang.data.interpet import build_interpet_manifest
from canine_lang.models.multimodal_model import CanineMultimodalModel, VisionFeatureExtractor
from canine_lang.models.stt_model import CanineSTTModel
from canine_lang.multimodal import analyze_video
from canine_lang.training.extract_mm_features import extract_interpet_windows
from canine_lang.training.train_multimodal import train_multimodal


def _make_synth_video(path: Path, frames: int = 16, fps: float = 8.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 90))
    for i in range(frames):
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        x = (i * 7) % 120
        cv2.rectangle(frame, (x, 20), (x + 28, 68), (220, 180, 120), -1)
        writer.write(frame)
    writer.release()


def test_extract_interpet_behaviors():
    cap = "The woman calls the dog over, asks it to sit and give a high five, then pets it gently."
    beh = extract_interpet_behaviors(cap)
    assert "call_approach" in beh
    assert "sit" in beh
    assert "paw_shake" in beh
    assert "petting_affection" in beh
    assert extract_interpet_behaviors("") == []
    assert extract_interpet_behaviors(None) == []


def test_build_interpet_manifest_speaker_disjoint(tmp_path: Path):
    ip_dir = tmp_path / "interpet4d"
    (ip_dir / "interpet_audio").mkdir(parents=True)
    (ip_dir / "cleanup_smal" / "clips").mkdir(parents=True)
    (ip_dir / "pet_npy").mkdir(parents=True)
    (ip_dir / "video_caption").mkdir(parents=True)

    captions = []
    for d in range(6):
        clip_id = f"interpet_dog0{d}_p01_take01_ego_001"
        cleanup_id = clip_id.removeprefix("interpet_")
        # Audio wav (accepted alongside mp3 in local test)
        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        save_audio(ip_dir / "interpet_audio" / f"{clip_id}.wav", 0.2 * np.sin(2 * np.pi * 400 * t), sr=16000)
        # Cleaned SMAL omits 'interpet_' prefix!
        np.savez(ip_dir / "cleanup_smal" / "clips" / f"{cleanup_id}.npz", feature=np.random.randn(30, 213).astype(np.float32))
        np.save(ip_dir / "pet_npy" / f"{clip_id}.npy", np.random.randn(30, 20, 4).astype(np.float32))
        vid_folder = ip_dir / "video" / clip_id
        vid_folder.mkdir(parents=True)
        _make_synth_video(vid_folder / "sync_ego_cam.mp4", frames=12, fps=6.0)
        captions.append(
            {
                "recording_id": clip_id,
                "caption": "The owner calls the dog to sit and shake paw." if d % 2 == 0 else "The dog lies down while being petted.",
                "duration_seconds": 1.0,
            }
        )
    pd.DataFrame(captions).to_csv(ip_dir / "video_caption" / "captions.csv", index=False)

    df, summary = build_interpet_manifest(ip_dir, out_dir=tmp_path / "out", seed=42)
    assert len(df) == 6
    assert summary["with_smal_3d"] == 6
    assert summary["with_video"] == 6
    assert summary["with_pet_npy"] == 6
    t_dogs = set(df.loc[df["split"] == "train", "dog_id"])
    v_dogs = set(df.loc[df["split"] == "val", "dog_id"])
    te_dogs = set(df.loc[df["split"] == "test", "dog_id"])
    assert t_dogs.isdisjoint(v_dogs)
    assert t_dogs.isdisjoint(te_dogs)
    assert v_dogs.isdisjoint(te_dogs)


def test_multimodal_model_forward_loss_and_missing_modalities():
    model = CanineMultimodalModel(d_model=64, n_layers=1, n_heads=4)
    bsz = 4
    audio = torch.randn(bsz, 20, 768)
    vision = torch.randn(bsz, 8, 512)
    motion = torch.randn(bsz, 20, 213)
    hv = torch.tensor([1.0, 1.0, 0.0, 1.0])
    hm = torch.tensor([1.0, 0.0, 1.0, 1.0])

    out = model(audio, vision_feats=vision, motion_feats=motion, has_vision=hv, has_motion=hm)
    assert out["behavior_logits"].shape == (bsz, len(INTERACTION_BEHAVIOR_LABELS))
    assert out["dynamics_pred"].shape == (bsz, 3)

    beh = torch.zeros(bsz, len(INTERACTION_BEHAVIOR_LABELS))
    beh[:, 0] = 1.0
    batch = {
        "behavior_targets": beh,
        "has_vision": hv,
        "has_motion": hm,
        "has_dynamics": hm,
        "dynamics_targets": torch.randn(bsz, 3),
    }
    loss, metrics = model.compute_loss(out, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert "loss_clip_av" in metrics

    # Simulate phone-video mode (Audio + RGB Vision only, NO 3D mocap)
    pred_phone = model.predict_multimodal(
        audio_feats=np.random.randn(20, 768).astype(np.float32),
        vision_feats=np.random.randn(8, 512).astype(np.float32),
        motion_feats=None,
    )
    assert pred_phone["active_modalities"] == ["audio", "rgb_video"]
    assert pred_phone["audio_vision_alignment"] is not None
    assert "Çok Modlu" in str(pred_phone["summary_tr"])


def test_extract_train_resume_and_analyze_video_smoke(tmp_path: Path):
    # Create mini InterPet4D windows directly from extract_interpet_windows
    wav_p = tmp_path / "clip.wav"
    t = np.linspace(0, 1.2, int(16000 * 1.2), endpoint=False, dtype=np.float32)
    save_audio(wav_p, 0.25 * np.sin(2 * np.pi * 440 * t), sr=16000)
    vid_p = tmp_path / "clip.avi"
    _make_synth_video(vid_p, frames=12, fps=10.0)
    smal_p = tmp_path / "clip.npz"
    np.savez(smal_p, feature=np.random.randn(36, 213).astype(np.float32))

    df = pd.DataFrame(
        [
            {
                "clip_id": f"interpet_dog0{i}_p01_take01_ego_001",
                "dog_id": f"dog0{i}",
                "split": "train" if i < 4 else "val",
                "duration_sec": 1.2,
                "audio_path": str(wav_p),
                "video_path": str(vid_p),
                "smal_path": str(smal_p),
                "behaviors": "sit|paw_shake" if i % 2 == 0 else "petting_affection",
            }
            for i in range(6)
        ]
    )

    stt_model = CanineSTTModel(backbone_type="dummy", neck_dim=64, neck_layers=1, neck_heads=4)
    vision_ext = VisionFeatureExtractor(vision_type="dummy", vision_dim=512, device="cpu")
    recs = extract_interpet_windows(
        df,
        stt_model=stt_model,
        vision_extractor=vision_ext,
        window_sec=1.0,
        hop_sec=1.0,
        device="cpu",
    )
    assert len(recs) == 6
    assert recs[0]["has_vision"] is True
    assert recs[0]["has_motion"] is True

    fdir = tmp_path / "mm_feats"
    fdir.mkdir()
    torch.save(recs[:4], fdir / "mm_features_train.pt")
    torch.save(recs[4:], fdir / "mm_features_val.pt")

    out_dir = tmp_path / "mm_run"
    cfg = get_multimodal_config("smoke")
    cfg.epochs = 1
    train_multimodal(fdir, out_dir, cfg, resume=False)
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "best.pt").exists()

    cfg.epochs = 2
    train_multimodal(fdir, out_dir, cfg, resume=True)
    ckpt = torch.load(out_dir / "latest.pt", weights_only=False)
    assert ckpt["epoch"] == 2

    # Upgraded analyze_video runs cleanly with mm_model + vision_extractor
    mm_model = CanineMultimodalModel(d_model=64, n_layers=1, n_heads=4)
    analysis = analyze_video(vid_p, stt_model=stt_model, mm_model=mm_model, vision_extractor=vision_ext, device="cpu")
    assert "motion_mean" in analysis and "summary_tr" in analysis
