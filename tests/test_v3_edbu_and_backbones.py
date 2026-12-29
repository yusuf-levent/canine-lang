import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from canine_lang.audio_utils import save_audio
from canine_lang.config import get_stt_config
from canine_lang.constants import CTC_BLANK_ID
from canine_lang.data.dataset import CanineSTTDataset, collate_stt_batch
from canine_lang.evaluation.edbu_debug import run_edbu_diagnostics
from canine_lang.models.stt_model import (
    CanineSTTModel,
    decode_ctc_beam,
    decode_ctc_greedy,
    fit_edbu_bigram_prior,
)
from canine_lang.training.train_stt import evaluate_stt, train_stt


def _write_wav(path: Path, sec: float = 0.6, sr: int = 16000, freq: float = 440.0) -> None:
    t = np.linspace(0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    save_audio(path, 0.3 * np.sin(2 * np.pi * freq * t), sr=sr)


def test_mask_edbu_on_crop(tmp_path: Path):
    long_wav = tmp_path / "long.wav"
    short_wav = tmp_path / "short.wav"
    _write_wav(long_wav, sec=3.0)
    _write_wav(short_wav, sec=0.8)

    df = pd.DataFrame(
        [
            {
                "sample_id": "long_seq",
                "dataset": "catvd",
                "catvd_granularity": "barkseq",
                "audio_path": str(long_wav),
                "duration_sec": 3.0,
                "edbu_collapsed": "0 1 2 3 4",
            },
            {
                "sample_id": "short_unit",
                "dataset": "catvd",
                "catvd_granularity": "barkunit",
                "audio_path": str(short_wav),
                "duration_sec": 0.8,
                "edbu_collapsed": "2 5",
            },
        ]
    )
    ds_masked = CanineSTTDataset(df, max_duration_sec=1.5, is_train=True, mask_edbu_on_crop=True)
    assert ds_masked[0]["edbu_ids"] == []
    assert ds_masked[1]["edbu_ids"] == [2, 5]

    ds_unmasked = CanineSTTDataset(df, max_duration_sec=1.5, is_train=True, mask_edbu_on_crop=False)
    assert ds_unmasked[0]["edbu_ids"] == [0, 1, 2, 3, 4]


def test_ctc_blank_bias_spec_augment_and_repeat_safety():
    model = CanineSTTModel(
        backbone_type="dummy",
        neck_dim=64,
        neck_layers=1,
        neck_heads=4,
        ctc_blank_bias_init=-1.5,
        spec_augment=True,
        time_mask_prob=1.0,
        freq_mask_prob=1.0,
    )
    assert abs(float(model.edbu_head.bias[CTC_BLANK_ID].item()) - (-1.5)) < 1e-5
    model.train()
    wavs = torch.randn(2, 4800)
    out = model(wavs)
    # Force a repeated-token sequence whose min_req_frames exceeds ilen (should be safely masked out, not inf/NaN)
    long_repeat = [1] * 20
    batch = {
        "activity": torch.tensor([0, 1]),
        "environment": torch.tensor([-100, -100]),
        "arousal": torch.tensor([-100, -100]),
        "valence": torch.tensor([-100, -100]),
        "breed": torch.tensor([0, 1]),
        "age_group": torch.tensor([0, 1]),
        "edbu_lengths": torch.tensor([len(long_repeat), 2]),
        "edbu_lists": [long_repeat, [0, 1]],
    }
    loss, metrics = model.compute_loss(out, batch)
    assert torch.isfinite(loss)
    assert "loss_edbu_ctc" in metrics


def test_beam_search_and_bigram_prior():
    logits = torch.full((1, 5, 16), -6.0)
    for t, tok in enumerate([2, 2, CTC_BLANK_ID, 4, 4]):
        logits[0, t, tok] = 6.0
    lens = torch.tensor([5])
    assert decode_ctc_greedy(logits, lens) == [[2, 4]]
    assert decode_ctc_beam(logits, lens, beam_width=5) == [[2, 4]]

    bigram = fit_edbu_bigram_prior([[2, 4], [2, 4], [1, 3]], vocab_size=15, alpha=0.5)
    assert bigram.shape == (16, 15)
    assert np.all(np.isfinite(bigram))
    beam_lm = decode_ctc_beam(logits, lens, beam_width=5, bigram_log_probs=bigram, lm_weight=0.3)
    assert beam_lm == [[2, 4]]


def test_single_task_modes_and_ema_resume(tmp_path: Path):
    rows = []
    for i in range(8):
        p = tmp_path / f"clip_{i}.wav"
        _write_wav(p, sec=0.5, freq=350.0 + 30 * i)
        rows.append(
            {
                "sample_id": f"s_{i}",
                "dataset": "catvd" if i < 4 else "bpae",
                "catvd_granularity": "barkunit" if i < 4 else None,
                "split": "train" if i % 2 == 0 else "val",
                "audio_path": str(p),
                "dog_id": f"d_{i}",
                "duration_sec": 0.5,
                "breed": "husky" if i < 4 else None,
                "age_group": "adult" if i < 4 else None,
                "activity": "rest" if i >= 4 else None,
                "environment": "indoor (general)" if i >= 4 else None,
                "arousal": None,
                "valence": None,
                "edbu_collapsed": "0 2" if i < 4 else None,
                "is_valid_stt": True,
            }
        )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    # Activity-only single task
    cfg_act = get_stt_config("v3_smoke")
    cfg_act.active_heads = ["activity"]
    cfg_act.enable_edbu_ctc = False
    cfg_act.epochs = 1
    out_act = tmp_path / "st_act"
    res = train_stt(manifest, out_act, cfg_act, resume=False)
    assert (out_act / "latest.pt").exists()
    ckpt = torch.load(out_act / "latest.pt", weights_only=False)
    assert ckpt["ema_state"] is not None
    assert "activity_macro_f1" in res["last_metrics"]
    assert "edbu_uer" not in res["last_metrics"]

    # Resume activity-only to epoch 2
    cfg_act.epochs = 2
    train_stt(manifest, out_act, cfg_act, resume=True)
    ckpt2 = torch.load(out_act / "latest.pt", weights_only=False)
    assert ckpt2["epoch"] == 2

    # EDBU-only single task
    cfg_edbu = get_stt_config("v3_smoke")
    cfg_edbu.active_heads = []
    cfg_edbu.enable_edbu_ctc = True
    cfg_edbu.epochs = 1
    out_edbu = tmp_path / "st_edbu"
    res_e = train_stt(manifest, out_edbu, cfg_edbu, resume=False)
    assert "edbu_uer" in res_e["last_metrics"]
    assert res_e["best_score"] >= 0.0


def test_evaluate_stt_respects_blank_penalty_and_edbu_debug(tmp_path: Path):
    rows = []
    for i in range(4):
        p = tmp_path / f"e_{i}.wav"
        _write_wav(p, sec=0.5, freq=400.0 + 40 * i)
        rows.append(
            {
                "sample_id": f"e_{i}",
                "dataset": "catvd",
                "catvd_granularity": "barkunit" if i < 2 else "barkseq",
                "split": "val",
                "audio_path": str(p),
                "duration_sec": 0.5,
                "breed": "husky",
                "age_group": "adult",
                "edbu_collapsed": "0 1 3",
            }
        )
    ds = CanineSTTDataset(pd.DataFrame(rows), max_duration_sec=2.0, is_train=False)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_stt_batch)
    model = CanineSTTModel(backbone_type="dummy", neck_dim=64, neck_layers=1, neck_heads=4, blank_penalty=0.5)

    ev = evaluate_stt(model, loader, torch.device("cpu"), decode_mode="beam", beam_width=4, return_predictions=True)
    assert "metrics" in ev and "predictions" in ev
    assert len(ev["predictions"]) == 4

    dbg_path = tmp_path / "edbu_debug_report.json"
    dbg = run_edbu_diagnostics(
        model=model,
        loader=loader,
        device=torch.device("cpu"),
        train_edbu_sequences=[[0, 1, 3], [0, 2, 3]],
        blank_penalties=(0.0, 1.0),
        beam_width=4,
        out_path=dbg_path,
    )
    assert dbg_path.exists()
    loaded = json.loads(dbg_path.read_text(encoding="utf-8"))
    assert loaded["n_samples"] == 4
    assert "barkunit" in loaded["by_granularity"]
    assert "barkseq" in loaded["by_granularity"]
    assert loaded["beam_bigram_uer"] is not None
    assert len(dbg["examples"]) == 4


def test_length_bucket_batch_sampler_and_class_weight_power():
    from canine_lang.data.dataset import LengthBucketBatchSampler, compute_class_weights

    durations = [0.3, 4.5, 0.35, 4.2, 0.4, 4.8, 0.32, 4.6]
    sampler = LengthBucketBatchSampler(durations=durations, batch_size=4, mega_batch_mult=4, seed=42)
    batches = list(sampler)
    assert len(batches) == 2
    # Each batch should cluster either short clips or long clips together
    flat = [idx for b in batches for idx in b]
    assert sorted(flat) == list(range(8))
    b_spreads = [max(durations[i] for i in b) - min(durations[i] for i in b) for b in batches]
    assert max(b_spreads) < 1.0

    df = pd.DataFrame({"env": ["indoor"] * 90 + ["outdoor"] * 10})
    w_sqrt = compute_class_weights(df, "env", ["indoor", "outdoor"], max_weight=8.0, power=0.5)
    w_strong = compute_class_weights(df, "env", ["indoor", "outdoor"], max_weight=8.0, power=0.75)
    assert w_sqrt is not None and w_strong is not None
    assert float(w_strong[1] / w_strong[0]) > float(w_sqrt[1] / w_sqrt[0])


def test_ctc_upsample_2x_doubles_edbu_frames():
    m1 = CanineSTTModel(backbone_type="dummy", neck_dim=64, neck_layers=1, neck_heads=4, ctc_upsample_factor=1)
    m2 = CanineSTTModel(backbone_type="dummy", neck_dim=64, neck_layers=1, neck_heads=4, ctc_upsample_factor=2)
    wavs = torch.randn(2, 8000)
    lens = torch.tensor([8000, 5600], dtype=torch.long)
    out1 = m1(wavs, waveform_lengths=lens)
    out2 = m2(wavs, waveform_lengths=lens)
    assert out2["edbu_logits"].shape[1] == out1["edbu_logits"].shape[1] * 2
    assert torch.equal(out2["frame_lengths"], out1["frame_lengths"] * 2)
    # Utterance-level heads remain identical shape
    assert out2["activity"].shape == out1["activity"].shape
