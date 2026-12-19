from pathlib import Path

import numpy as np
import pandas as pd
import torch

from canine_lang.audio_utils import save_audio
from canine_lang.config import get_stt_config
from canine_lang.models.stt_model import CanineSTTModel, WeightedLayerPool, compute_uer, decode_ctc_greedy
from canine_lang.training.train_stt import train_stt


def test_stt_forward_loss_and_prediction():
    model = CanineSTTModel(
        backbone_type="dummy",
        hidden_size=768,
        neck_dim=128,
        neck_layers=1,
        neck_heads=4,
    )
    wavs = torch.randn(2, 16000)
    mask = torch.ones(2, 16000, dtype=torch.long)
    lens = torch.tensor([16000, 12000], dtype=torch.long)

    outputs = model(wavs, attention_mask=mask, waveform_lengths=lens)
    assert outputs["edbu_logits"].shape[0] == 2
    assert outputs["edbu_logits"].shape[2] == 16
    assert outputs["activity"].shape == (2, 8)
    assert outputs["environment"].shape == (2, 7)
    assert outputs["arousal"].shape == (2, 3)
    assert outputs["valence"].shape == (2, 3)
    assert outputs["breed"].shape == (2, 6)
    assert outputs["age_group"].shape == (2, 5)

    batch = {
        "activity": torch.tensor([0, -100]),
        "environment": torch.tensor([1, -100]),
        "arousal": torch.tensor([-100, 2]),
        "valence": torch.tensor([-100, 1]),
        "breed": torch.tensor([2, 3]),
        "age_group": torch.tensor([3, -100]),
        "edbu_lengths": torch.tensor([3, 0]),
        "edbu_lists": [[0, 1, 3], []],
    }
    loss, metrics = model.compute_loss(outputs, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert metrics["loss_total"] > 0.0

    pred = model.predict_waveform(np.random.randn(8000).astype(np.float32), sr=16000, device="cpu")
    assert "summary_tr" in pred and "summary_en" in pred


def test_ctc_decode_and_uer():
    logits = torch.full((1, 6, 16), -5.0)
    seq = [0, 0, 15, 1, 1, 3]
    for t, tok in enumerate(seq):
        logits[0, t, tok] = 5.0
    decoded = decode_ctc_greedy(logits, torch.tensor([6]))
    assert decoded == [[0, 1, 3]]
    assert compute_uer(decoded, [[0, 1, 3]]) == 0.0
    assert compute_uer([[0, 2, 3]], [[0, 1, 3]]) > 0.0


def test_stt_train_and_resume_smoke(tmp_path: Path):
    rows = []
    for i in range(6):
        p = tmp_path / f"clip_{i}.wav"
        t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
        save_audio(p, 0.25 * np.sin(2 * np.pi * (300 + 40 * i) * t), sr=16000)
        rows.append(
            {
                "sample_id": f"s_{i}",
                "dataset": "catvd" if i < 4 else "bpae",
                "split": "train" if i < 4 else "val",
                "audio_path": str(p),
                "dog_id": f"d_{i}",
                "duration_sec": 0.5,
                "breed": "husky" if i % 2 == 0 else "shiba_inu",
                "age_group": "adult",
                "activity": "playing with human" if i >= 4 else None,
                "environment": "indoor (general)" if i >= 4 else None,
                "arousal": "high" if i % 2 == 0 else "low",
                "valence": "positive" if i % 2 == 0 else "neutral",
                "edbu_collapsed": "0 1 3",
                "edbu_full": "0 0 1 3",
            }
        )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    out_dir = tmp_path / "stt_run"
    cfg = get_stt_config("smoke")
    cfg.epochs = 1
    res1 = train_stt(manifest, out_dir, cfg, resume=False)
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "best.pt").exists()
    assert res1["best_score"] >= 0.0

    # Resume to epoch 2
    cfg.epochs = 2
    res2 = train_stt(manifest, out_dir, cfg, resume=True)
    ckpt = torch.load(out_dir / "latest.pt", weights_only=False)
    assert ckpt["epoch"] == 2
    assert res2["best_score"] >= 0.0


def test_weighted_layer_pool_handles_fewer_hidden_states():
    pool = WeightedLayerPool(num_layers=13)
    # Simulate a dropped layer (12 instead of 13)
    states = [torch.randn(2, 10, 16) for _ in range(12)]
    out = pool(states)
    assert out.shape == (2, 10, 16)
    assert torch.isfinite(out).all()
