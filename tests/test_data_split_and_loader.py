from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from canine_lang.audio_utils import compute_log_mel, load_audio, rms_normalize, save_audio
from canine_lang.constants import ACTIVITY_LABELS
from canine_lang.data.dataset import (
    CanineSTTDataset,
    build_balanced_sampler,
    collate_stt_batch,
    compute_class_weights,
)
from canine_lang.data.prepare import build_manifest_from_local, split_catvd_by_dog_id


def _make_wav(path: Path, sr: int = 16000, sec: float = 0.6, freq: float = 440.0) -> None:
    t = np.linspace(0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    wav = 0.3 * np.sin(2 * np.pi * freq * t)
    save_audio(path, wav, sr=sr)


def test_audio_utils_roundtrip_and_mel(tmp_path: Path):
    p = tmp_path / "tone.wav"
    _make_wav(p, sr=24000, sec=0.5, freq=500.0)
    wav = load_audio(p, target_sr=16000, normalize=True)
    assert wav.dtype == np.float32
    assert abs(wav.shape[0] - 8000) <= 5
    normed = rms_normalize(wav)
    assert float(np.max(np.abs(normed))) <= 0.96
    mel = compute_log_mel(wav, sr=16000, n_fft=512, hop_length=160, n_mels=64)
    assert mel.shape[0] == 64 and mel.shape[1] > 10


def test_speaker_disjoint_split_has_zero_leakage():
    rows = []
    for i in range(18):
        breed = ["husky", "pitbull", "shiba_inu"][i % 3]
        for j in range(3):
            rows.append({"dog_id": f"dog_{i:03d}", "breed": breed, "sample_id": f"{i}_{j}"})
    df = pd.DataFrame(rows)
    split_df = split_catvd_by_dog_id(df, val_ratio=0.15, test_ratio=0.15, seed=42)
    train_dogs = set(split_df.loc[split_df["split"] == "train", "dog_id"])
    val_dogs = set(split_df.loc[split_df["split"] == "val", "dog_id"])
    test_dogs = set(split_df.loc[split_df["split"] == "test", "dog_id"])
    assert len(train_dogs) > 0 and len(val_dogs) > 0 and len(test_dogs) > 0
    assert train_dogs.isdisjoint(val_dogs)
    assert train_dogs.isdisjoint(test_dogs)
    assert val_dogs.isdisjoint(test_dogs)


def test_build_manifest_and_dataloader(tmp_path: Path):
    # Synthetic CATVD
    catvd_dir = tmp_path / "catvd"
    catvd_rows = []
    for d in range(6):
        seq_rel = f"audio_barkseqs/dog_{d:06d}/seq_{d}.wav"
        _make_wav(catvd_dir / seq_rel, sr=16000, sec=0.6)
        catvd_rows.append(
            {
                "barkunit_audio": f"audio_barkunits/dog_{d:06d}/bu_{d}.wav",
                "barkseq_audio": seq_rel,
                "has_barkseq_audio": 1,
                "dog_id": f"dog_{d:06d}",
                "video_id": f"vid_{d}",
                "barkseq_id": f"bs_{d}",
                "bark_unit_id": f"bu_{d}",
                "breed": "husky" if d % 2 == 0 else "pitbull",
                "age_months": 24,
                "age_group": "adult",
                "barkunit_duration_seconds": 0.3,
                "barkseq_duration_seconds": 0.6,
                "sub_bark_start_seconds": 0.0,
                "sub_bark_end_seconds": 0.3,
                "gmm_transcript_full": "0 0 1 1 3",
                "gmm_transcript_collapsed": "0 1 3",
            }
        )
    catvd_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(catvd_rows).to_csv(catvd_dir / "barkunit_metadata.tsv", sep="\t", index=False)

    # Synthetic BpAE (with intentional typo column 'environement' & mixed casing + VLM noise)
    bpae_dir = tmp_path / "bpae"
    for sp, csv_name in [("train", "train_label.csv"), ("validation", "valid_labels.csv")]:
        sp_dir = bpae_dir / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        _make_wav(sp_dir / "audio_00001.wav", sr=16000, sec=0.5)
        _make_wav(sp_dir / "audio_00002.wav", sr=16000, sec=0.7)
        pd.DataFrame(
            [
                {"audio_id": "audio_00001", "environement": "Indoor (General)", "activity": "Playing with Human"},
                {"audio_id": "audio_00002", "environement": "Mid-Union Sled Ha", "activity": "Rest"},
            ]
        ).to_csv(sp_dir / csv_name, index=False)

    # Synthetic EmotionalCanines
    emo_dir = tmp_path / "emo"
    (emo_dir / "train" / "husky").mkdir(parents=True, exist_ok=True)
    _make_wav(emo_dir / "train" / "husky" / "husky_train_00001.wav", sr=16000, sec=0.5)
    pd.DataFrame(
        [{"audio_id": "husky_train_00001", "arousal": "High", "valence": "Positive"}]
    ).to_csv(emo_dir / "husky_train_labels.csv", index=False)

    manifest, summary = build_manifest_from_local(
        catvd_dir=catvd_dir, bpae_dir=bpae_dir, emo_dir=emo_dir, out_dir=tmp_path / "out"
    )
    assert len(manifest) == 11
    assert summary["catvd_speaker_counts"]["train_val_overlap"] == 0
    assert summary["catvd_speaker_counts"]["train_test_overlap"] == 0
    # Verify VLM garbage was nulled while valid activity kept
    bad_row = manifest[manifest["sample_id"] == "bpae_train_audio_00002"].iloc[0]
    assert pd.isna(bad_row["environment"])
    assert bad_row["activity"] == "rest"

    ds = CanineSTTDataset(manifest, max_duration_sec=2.0, is_train=True)
    sampler = build_balanced_sampler(manifest)
    assert sampler is not None
    cw = compute_class_weights(manifest, "activity", ACTIVITY_LABELS)
    assert cw is not None and cw.shape == (8,)

    loader = DataLoader(ds, batch_size=4, collate_fn=collate_stt_batch)
    batch = next(iter(loader))
    assert batch["waveforms"].ndim == 2
    assert batch["activity"].shape == (4,)
    assert "edbu_lists" in batch
