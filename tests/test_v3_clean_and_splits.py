import json
from pathlib import Path

import numpy as np
import pandas as pd

from canine_lang.audio_utils import save_audio
from canine_lang.data.clean import analyze_waveform_quality, annotate_manifest_quality
from canine_lang.data.prepare import (
    _extract_recording_group_id,
    build_manifest_from_local,
    split_grouped_stratified,
)


def _make_clean_bark_like(sr: int = 16000, sec: float = 1.0) -> np.ndarray:
    t = np.linspace(0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    env = np.where((t % 0.35) < 0.14, 1.0, 0.02).astype(np.float32)
    sig = env * (0.45 * np.sin(2 * np.pi * 650.0 * t) + 0.20 * np.sin(2 * np.pi * 1300.0 * t))
    return np.clip(sig, -1.0, 1.0).astype(np.float32)


def test_waveform_quality_distinguishes_clean_silent_clipped_noise():
    sr = 16000
    clean = _make_clean_bark_like(sr=sr, sec=1.2)
    q_clean = analyze_waveform_quality(clean, sr=sr)
    assert q_clean.is_valid_stt is True
    assert q_clean.is_clean_tts is True
    assert q_clean.reject_reason is None
    assert q_clean.snr_db >= 12.0

    silent = np.zeros(sr, dtype=np.float32)
    q_silent = analyze_waveform_quality(silent, sr=sr)
    assert q_silent.is_valid_stt is False
    assert q_silent.is_clean_tts is False
    assert q_silent.reject_reason == "silent"

    clipped = np.full(sr, 1.0, dtype=np.float32)
    q_clipped = analyze_waveform_quality(clipped, sr=sr)
    assert q_clipped.is_valid_stt is False
    assert q_clipped.reject_reason == "clipped"

    short = np.ones(int(0.05 * sr), dtype=np.float32) * 0.3
    q_short = analyze_waveform_quality(short, sr=sr)
    assert q_short.is_valid_stt is False
    assert q_short.reject_reason == "too_short"

    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.15, size=sr).astype(np.float32)
    noise = np.clip(noise, -1.0, 1.0)
    q_noise = analyze_waveform_quality(noise, sr=sr)
    assert q_noise.is_clean_tts is False
    assert q_noise.spectral_flatness > 0.35


def test_extract_recording_group_id_guards_generic_prefixes():
    # Do NOT collapse generic split/breed stems into a single group!
    assert _extract_recording_group_id("emotional_canines", "husky_train_00001") == "emotional_canines_husky_train_00001"
    assert _extract_recording_group_id("emotional_canines", "husky_train_00002") == "emotional_canines_husky_train_00002"
    assert _extract_recording_group_id("bpae", "audio_00001") == "bpae_audio_00001"
    # DO collapse actual multi-segment clip IDs from the same recording
    assert _extract_recording_group_id("bpae", "vidabc_seg01") == _extract_recording_group_id("bpae", "vidabc_seg02")
    assert _extract_recording_group_id("emotional_canines", "husky_dog03_001") == _extract_recording_group_id(
        "emotional_canines", "husky_dog03_002"
    )
    # Explicit speaker column wins
    assert _extract_recording_group_id("bpae", "audio_1", {"video_id": "YT_999"}) == "bpae_YT_999"


def test_strict_v3_splits_and_cleaning_zero_overlap_all_datasets(tmp_path: Path):
    sr = 16000
    clean_wav = _make_clean_bark_like(sr=sr, sec=0.8)

    # Synthetic CATVD (9 dogs, both barkseq & barkunit)
    catvd_dir = tmp_path / "catvd"
    catvd_rows = []
    for d in range(9):
        seq_rel = f"audio_barkseqs/dog_{d:06d}/seq_{d}.wav"
        bu_rel = f"audio_barkunits/dog_{d:06d}/bu_{d}.wav"
        save_audio(catvd_dir / seq_rel, clean_wav, sr=sr)
        save_audio(catvd_dir / bu_rel, clean_wav[: int(0.4 * sr)], sr=sr)
        catvd_rows.append(
            {
                "barkunit_audio": bu_rel,
                "barkseq_audio": seq_rel,
                "has_barkseq_audio": 1,
                "dog_id": f"dog_{d:06d}",
                "video_id": f"vid_{d}",
                "barkseq_id": f"bs_{d}",
                "bark_unit_id": f"bu_{d}",
                "breed": ["husky", "pitbull", "labrador"][d % 3],
                "age_months": 24,
                "age_group": "adult",
                "barkunit_duration_seconds": 0.4,
                "barkseq_duration_seconds": 0.8,
                "sub_bark_start_seconds": 0.0,
                "sub_bark_end_seconds": 0.4,
                "gmm_transcript_full": "0 0 1 3",
                "gmm_transcript_collapsed": "0 1 3",
            }
        )
    catvd_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(catvd_rows).to_csv(catvd_dir / "barkunit_metadata.tsv", sep="\t", index=False)

    # Synthetic BpAE (12 clips across 6 source recordings)
    bpae_dir = tmp_path / "bpae"
    bpae_train = bpae_dir / "train"
    bpae_val = bpae_dir / "validation"
    bpae_train.mkdir(parents=True, exist_ok=True)
    bpae_val.mkdir(parents=True, exist_ok=True)
    t_rows, v_rows = [], []
    for i in range(10):
        aid = f"rec{i // 2}_seg0{i % 2}"
        save_audio(bpae_train / f"{aid}.wav", clean_wav, sr=sr)
        t_rows.append({"audio_id": aid, "environement": "Indoor (General)", "activity": "Rest" if i % 2 == 0 else "Playing with Human"})
    # One silent corrupt clip to verify cleaning flags it
    save_audio(bpae_train / "silentrec_seg01.wav", np.zeros(sr, dtype=np.float32), sr=sr)
    t_rows.append({"audio_id": "silentrec_seg01", "environement": "Indoor (General)", "activity": "Rest"})
    for i in range(2):
        aid = f"valrec{i}_seg01"
        save_audio(bpae_val / f"{aid}.wav", clean_wav, sr=sr)
        v_rows.append({"audio_id": aid, "environement": "Bathroom", "activity": "Taking Shower"})
    pd.DataFrame(t_rows).to_csv(bpae_train / "train_label.csv", index=False)
    pd.DataFrame(v_rows).to_csv(bpae_val / "valid_labels.csv", index=False)

    # Synthetic EmotionalCanines (9 clips with distinct generic train stems)
    emo_dir = tmp_path / "emo"
    (emo_dir / "train" / "husky").mkdir(parents=True, exist_ok=True)
    emo_rows = []
    for i in range(9):
        aid = f"husky_train_{i:05d}"
        save_audio(emo_dir / "train" / "husky" / f"{aid}.wav", clean_wav, sr=sr)
        emo_rows.append({"audio_id": aid, "arousal": ["low", "medium", "high"][i % 3], "valence": "positive"})
    pd.DataFrame(emo_rows).to_csv(emo_dir / "husky_train_labels.csv", index=False)

    # Synthetic ESC-50 (6 dog clips + 1 non-dog clip)
    esc_dir = tmp_path / "esc50"
    (esc_dir / "meta").mkdir(parents=True, exist_ok=True)
    (esc_dir / "audio").mkdir(parents=True, exist_ok=True)
    esc_rows = []
    for i in range(6):
        fn = f"1-{1000 + i}-A-0.wav"
        save_audio(esc_dir / "audio" / fn, clean_wav, sr=sr)
        esc_rows.append({"filename": fn, "category": "dog", "src_file": 1000 + i})
    save_audio(esc_dir / "audio" / "cat.wav", clean_wav, sr=sr)
    esc_rows.append({"filename": "cat.wav", "category": "cat", "src_file": 9999})
    pd.DataFrame(esc_rows).to_csv(esc_dir / "meta" / "esc50.csv", index=False)

    out_dir = tmp_path / "prepared"
    manifest, summary = build_manifest_from_local(
        catvd_dir=catvd_dir,
        bpae_dir=bpae_dir,
        emo_dir=emo_dir,
        esc50_dir=esc_dir,
        out_dir=out_dir,
        include_both_catvd=True,
        strict_v3_splits=True,
        run_cleaning=True,
        seed=42,
    )

    assert (out_dir / "data_audit.json").exists()
    assert (out_dir / "manifest_clean_tts.csv").exists()
    audit = json.loads((out_dir / "data_audit.json").read_text(encoding="utf-8"))
    assert audit["all_overlaps_zero"] is True
    assert summary["all_overlaps_zero"] is True

    for ds in ("catvd", "bpae", "emotional_canines", "esc50"):
        ov = audit["group_overlap"][ds]
        assert ov["train_val_overlap"] == 0
        assert ov["train_test_overlap"] == 0
        assert ov["val_test_overlap"] == 0
        ds_splits = set(manifest.loc[manifest["dataset"] == ds, "split"])
        assert ds_splits == {"train", "val", "test"}, f"Missing split for {ds}: {ds_splits}"

    clean_tts = pd.read_csv(out_dir / "manifest_clean_tts.csv")
    assert len(clean_tts) > 0
    assert (clean_tts["is_clean_tts"].astype(bool)).all()
    # Silent clip must be excluded from clean_tts & flagged invalid
    silent_row = manifest[manifest["sample_id"].str.contains("silentrec")].iloc[0]
    assert bool(silent_row["is_valid_stt"]) is False
    assert bool(silent_row["is_clean_tts"]) is False


def test_split_grouped_stratified_nonempty_global_splits():
    df = pd.DataFrame(
        [{"group_id": f"g_{i}", "label": f"cls_{i}"} for i in range(5)]
    )
    out = split_grouped_stratified(df, group_col="group_id", stratify_col="label", seed=7)
    assert set(out["split"]) == {"train", "val", "test"}


def test_annotate_manifest_handles_unreadable_file(tmp_path: Path):
    df = pd.DataFrame([{"sample_id": "bad", "dataset": "catvd", "audio_path": str(tmp_path / "missing.wav")}])
    ann, summary = annotate_manifest_quality(df)
    assert bool(ann.iloc[0]["is_valid_stt"]) is False
    assert ann.iloc[0]["reject_reason"] == "unreadable"
    assert summary["valid_stt_count"] == 0
