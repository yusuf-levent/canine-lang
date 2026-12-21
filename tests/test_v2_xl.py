from pathlib import Path

import numpy as np
import pandas as pd
import torch

from canine_lang.audio_utils import save_audio
from canine_lang.config import get_multimodal_config, get_stt_config, get_tts_config
from canine_lang.constants import INTERACTION_BEHAVIOR_LABELS
from canine_lang.data.prepare import build_manifest_from_local
from canine_lang.models.multimodal_model import CanineMultimodalModel
from canine_lang.models.stt_model import CanineSTTModel, decode_ctc_greedy
from canine_lang.models.tts_model import CanineCodecLM, ConditionVocab
from canine_lang.training.train_tts import build_tts_balanced_sampler


def _make_wav(path: Path, sr: int = 16000, sec: float = 0.5) -> None:
    t = np.linspace(0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    save_audio(path, 0.25 * np.sin(2 * np.pi * 440.0 * t), sr=sr)


def test_v2_xl_presets():
    stt_a = get_stt_config("a100_xl")
    assert stt_a.backbone_name == "microsoft/wavlm-large"
    assert stt_a.hidden_size == 1024 and stt_a.ema_decay > 0.99

    mm_a = get_multimodal_config("a100_xl")
    assert mm_a.vision_type == "siglip" and mm_a.vision_dim == 768 and mm_a.audio_dim == 1024

    tts_a = get_tts_config("a100_xl")
    assert tts_a.d_model == 768 and tts_a.n_layers == 16 and tts_a.balance_conditions is True
    assert tts_a.min_new_tokens >= 50


def test_catvd_include_both_is_speaker_disjoint(tmp_path: Path):
    catvd_dir = tmp_path / "catvd"
    rows = []
    for d in range(6):
        seq_rel = f"audio_barkseqs/dog_{d:06d}/seq_{d}.wav"
        bu_rel = f"audio_barkunits/dog_{d:06d}/bu_{d}.wav"
        _make_wav(catvd_dir / seq_rel)
        _make_wav(catvd_dir / bu_rel)
        rows.append(
            {
                "barkunit_audio": bu_rel,
                "barkseq_audio": seq_rel,
                "has_barkseq_audio": 1,
                "dog_id": f"dog_{d:06d}",
                "video_id": f"vid_{d}",
                "barkseq_id": f"bs_{d}",
                "bark_unit_id": f"bu_{d}",
                "breed": "husky" if d % 2 == 0 else "pitbull",
                "age_months": 24,
                "age_group": "adult",
                "barkunit_duration_seconds": 0.5,
                "barkseq_duration_seconds": 0.5,
                "sub_bark_start_seconds": 0.0,
                "sub_bark_end_seconds": 0.5,
                "gmm_transcript_full": "0 0 1 3",
                "gmm_transcript_collapsed": "0 1 3",
            }
        )
    catvd_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(catvd_dir / "barkunit_metadata.tsv", sep="\t", index=False)

    manifest, summary = build_manifest_from_local(catvd_dir=catvd_dir, include_both_catvd=True)
    assert len(manifest) == 12  # 6 barkseqs + 6 barkunits
    assert summary["catvd_speaker_counts"]["train_val_overlap"] == 0
    assert summary["catvd_speaker_counts"]["train_test_overlap"] == 0
    assert summary["catvd_speaker_counts"]["val_test_overlap"] == 0


def test_stt_blank_penalty_and_label_smoothing():
    logits = torch.full((1, 4, 16), -4.0)
    logits[0, :, 15] = 0.8  # blank slightly ahead
    logits[0, 1, 3] = 0.2
    logits[0, 2, 7] = 0.1
    assert decode_ctc_greedy(logits, torch.tensor([4]), blank_penalty=0.0) == [[]]
    assert decode_ctc_greedy(logits, torch.tensor([4]), blank_penalty=1.0) == [[3, 7]]

    model = CanineSTTModel(backbone_type="dummy", neck_dim=64, neck_layers=1, neck_heads=4, label_smoothing=0.05)
    out = model(torch.randn(2, 8000))
    batch = {
        "activity": torch.tensor([0, 1]),
        "environment": torch.tensor([-100, -100]),
        "arousal": torch.tensor([-100, -100]),
        "valence": torch.tensor([-100, -100]),
        "breed": torch.tensor([0, 1]),
        "age_group": torch.tensor([0, 1]),
        "edbu_lengths": torch.tensor([2, 2]),
        "edbu_lists": [[0, 1], [2, 3]],
    }
    loss, _ = model.compute_loss(out, batch)
    assert torch.isfinite(loss)


def test_multimodal_softplus_pos_weight_and_zero_shot_fusion():
    model = CanineMultimodalModel(audio_dim=1024, vision_dim=768, d_model=64, n_layers=1, n_heads=4)
    a = torch.randn(3, 10, 1024)
    v = torch.randn(3, 4, 768)
    m = torch.randn(3, 10, 213)
    hv = torch.ones(3)
    hm = torch.ones(3)
    out = model(a, vision_feats=v, motion_feats=m, has_vision=hv, has_motion=hm)
    # root_speed and rotation_energy MUST be strictly >= 0 via softplus
    assert (out["dynamics_pred"][:, 0] >= 0.0).all()
    assert (out["dynamics_pred"][:, 1] >= 0.0).all()

    beh = torch.zeros(3, len(INTERACTION_BEHAVIOR_LABELS))
    beh[:, 0] = 1.0
    pw = torch.full((len(INTERACTION_BEHAVIOR_LABELS),), 2.0)
    loss, _ = model.compute_loss(
        out,
        {"behavior_targets": beh, "has_vision": hv, "has_motion": hm, "has_dynamics": hm, "dynamics_targets": torch.rand(3, 3)},
        pos_weight=pw,
    )
    assert torch.isfinite(loss)

    zs = {lbl: (0.95 if lbl == "jump_play" else 0.05) for lbl in INTERACTION_BEHAVIOR_LABELS}
    pred = model.predict_multimodal(
        audio_feats=np.random.randn(10, 1024).astype(np.float32),
        vision_feats=np.random.randn(4, 768).astype(np.float32),
        zero_shot_probs=zs,
        zero_shot_weight=0.8,
    )
    assert "siglip_zero_shot" in pred["active_modalities"]
    assert pred["top_behaviors"][0]["label"] == "jump_play"


def test_tts_min_new_tokens_and_balanced_sampler():
    vocab = ConditionVocab()
    model = CanineCodecLM(cond_vocab_size=vocab.size, d_model=64, n_layers=2, n_heads=4, max_seq_len=96)
    cond = torch.tensor(vocab.encode_condition({"breed": "husky"}), dtype=torch.long).unsqueeze(0)
    uncond = torch.tensor(vocab.unconditional_ids(), dtype=torch.long).unsqueeze(0)
    gen = model.generate(cond, uncond_ids=uncond, max_new_tokens=30, min_new_tokens=16, repetition_penalty=1.05)
    assert gen.shape[0] == 4 and gen.shape[1] >= 10

    recs = [
        {"activity": None, "arousal": None, "valence": None},
        {"activity": "playing with human", "arousal": None, "valence": None},
        {"activity": None, "arousal": "high", "valence": "positive"},
    ]
    sampler = build_tts_balanced_sampler(recs)
    assert sampler is not None
    w = list(sampler.weights)
    assert w[1] > w[0] and w[2] > w[0]
