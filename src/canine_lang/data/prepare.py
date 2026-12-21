"""Download, normalize, and build a unified speaker-disjoint manifest from:
1. ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset (CATVD)
2. ArlingtonCL2/Barkopedia_Dog_Act_Env (BpAE)
3. ArlingtonCL2/BarkopediaDogEmotionClassification_Data (EmotionalCanines)
"""

from __future__ import annotations

import argparse
import json
import random
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import pandas as pd

from canine_lang.audio_utils import get_audio_duration
from canine_lang.constants import (
    AGE_GROUP_LABELS,
    AROUSAL_LABELS,
    BREED_LABELS,
    DATASET_BPAE,
    DATASET_CATVD,
    DATASET_EMOTION,
    VALENCE_LABELS,
    normalize_activity,
    normalize_environment,
    normalize_label,
)

CATVD_REPO = "ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset"
BPAE_REPO = "ArlingtonCL2/Barkopedia_Dog_Act_Env"
EMOTION_REPO = "ArlingtonCL2/BarkopediaDogEmotionClassification_Data"

CATVD_BARKSEQ_SHARD = "shards/audio_barkseqs_all.tar"
CATVD_BARKUNIT_SHARDS = [
    "shards/audio_barkunits_dogs_000001_000025.tar",
    "shards/audio_barkunits_dogs_000026_000050.tar",
    "shards/audio_barkunits_dogs_000051_000075.tar",
    "shards/audio_barkunits_dogs_000076_000100.tar",
    "shards/audio_barkunits_dogs_000101_000125.tar",
]

MANIFEST_COLUMNS = [
    "sample_id",
    "dataset",
    "split",
    "audio_path",
    "dog_id",
    "duration_sec",
    "breed",
    "age_group",
    "activity",
    "environment",
    "arousal",
    "valence",
    "edbu_collapsed",
    "edbu_full",
]


def _safe_extract_tar(tar_path: Path, dest_dir: Path, marker_name: str) -> None:
    marker = dest_dir / f".extracted_{marker_name}"
    if marker.exists():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] tar {tar_path.name} -> {dest_dir}")
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            # Prevent path traversal
            if member.name.startswith("/") or ".." in Path(member.name).parts:
                continue
            tf.extract(member, path=dest_dir)
    marker.write_text("ok\n", encoding="utf-8")


def _safe_extract_zip(zip_path: Path, dest_dir: Path, marker_name: str) -> None:
    marker = dest_dir / f".extracted_{marker_name}"
    if marker.exists():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] zip {zip_path.name} -> {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.startswith("/") or ".." in Path(member).parts:
                continue
            zf.extract(member, path=dest_dir)
    marker.write_text("ok\n", encoding="utf-8")


def index_wavs_by_stem(root_dir: Path) -> Dict[str, Path]:
    """Recursively map lowercase stem -> full path for all .wav files."""
    mapping: Dict[str, Path] = {}
    if not root_dir.exists():
        return mapping
    for p in root_dir.rglob("*.wav"):
        mapping[p.stem.lower()] = p.resolve()
    return mapping


def split_catvd_by_dog_id(
    df: pd.DataFrame,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Stratified speaker-disjoint split by `dog_id` grouped by each dog's primary breed.

    Asserts strict zero overlap of `dog_id` across train / val / test.
    """
    out = df.copy()
    if out.empty:
        out["split"] = pd.Series(dtype="object")
        return out

    rng = random.Random(seed)
    breed_to_dogs: Dict[str, List[str]] = defaultdict(list)

    for dog_id, grp in out.groupby("dog_id"):
        breed_counts = grp["breed"].dropna().value_counts()
        primary_breed = str(breed_counts.index[0]) if len(breed_counts) > 0 else "unknown"
        breed_to_dogs[primary_breed].append(str(dog_id))

    dog_to_split: Dict[str, str] = {}
    for _, dogs in sorted(breed_to_dogs.items()):
        dogs_shuffled = list(dogs)
        rng.shuffle(dogs_shuffled)
        n = len(dogs_shuffled)
        if n <= 2:
            for d in dogs_shuffled:
                dog_to_split[d] = "train"
            continue
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_val + n_test >= n:
            n_val = max(0, min(n_val, n - 2))
            n_test = max(1, min(n_test, n - n_val - 1))

        for d in dogs_shuffled[:n_test]:
            dog_to_split[d] = "test"
        for d in dogs_shuffled[n_test : n_test + n_val]:
            dog_to_split[d] = "val"
        for d in dogs_shuffled[n_test + n_val :]:
            dog_to_split[d] = "train"

    # Guarantee non-empty val/test if there are enough dogs globally
    all_dogs = sorted(dog_to_split.keys())
    if len(all_dogs) >= 3:
        if "val" not in dog_to_split.values():
            dog_to_split[all_dogs[-1]] = "val"
        if "test" not in dog_to_split.values():
            dog_to_split[all_dogs[-2]] = "test"

    out["split"] = out["dog_id"].astype(str).map(dog_to_split)

    # Strict leakage assertion
    train_dogs = set(out.loc[out["split"] == "train", "dog_id"].astype(str))
    val_dogs = set(out.loc[out["split"] == "val", "dog_id"].astype(str))
    test_dogs = set(out.loc[out["split"] == "test", "dog_id"].astype(str))
    assert train_dogs.isdisjoint(val_dogs), "Leakage detected between train and val dog_ids!"
    assert train_dogs.isdisjoint(test_dogs), "Leakage detected between train and test dog_ids!"
    assert val_dogs.isdisjoint(test_dogs), "Leakage detected between val and test dog_ids!"

    return out


def _read_bpae_env_column(df: pd.DataFrame) -> Optional[str]:
    for candidate in ("environement", "environment", "env_category"):
        if candidate in df.columns:
            return candidate
    return None


def _parse_catvd(
    catvd_dir: Path,
    max_dogs: Optional[int] = None,
    use_barkunits: bool = False,
    include_both: bool = False,
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> pd.DataFrame:
    meta_path = catvd_dir / "barkunit_metadata.tsv"
    if not meta_path.exists():
        print(f"[warn] CATVD metadata not found at {meta_path}, skipping.")
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    meta = pd.read_csv(meta_path, sep="\t")
    if max_dogs is not None and max_dogs > 0:
        keep_dogs = sorted(meta["dog_id"].astype(str).unique())[:max_dogs]
        meta = meta[meta["dog_id"].astype(str).isin(keep_dogs)].copy()

    rows: List[Dict[str, object]] = []
    want_seqs = include_both or (not use_barkunits)
    want_units = include_both or use_barkunits

    if want_seqs:
        # Group by parent barkseq when audio exists; concatenate child EDBU transcripts in time order.
        has_seq = meta[meta.get("has_barkseq_audio", 1).astype(int) == 1].copy()
        if "sub_bark_start_seconds" in has_seq.columns:
            has_seq = has_seq.sort_values(["barkseq_audio", "sub_bark_start_seconds"])
        for seq_rel, grp in has_seq.groupby("barkseq_audio", sort=False):
            audio_file = (catvd_dir / str(seq_rel)).resolve()
            if not audio_file.exists():
                continue
            first = grp.iloc[0]
            collapsed_tokens = " ".join(
                str(x).strip() for x in grp["gmm_transcript_collapsed"].dropna().tolist() if str(x).strip()
            )
            full_tokens = " ".join(
                str(x).strip() for x in grp["gmm_transcript_full"].dropna().tolist() if str(x).strip()
            )
            dur = float(first.get("barkseq_duration_seconds", 0.0) or 0.0)
            if dur <= 0.0:
                dur = get_audio_duration(audio_file)
            rows.append(
                {
                    "sample_id": f"catvd_{first['dog_id']}_{first['barkseq_id']}",
                    "dataset": DATASET_CATVD,
                    "split": "",
                    "audio_path": str(audio_file),
                    "dog_id": str(first["dog_id"]),
                    "duration_sec": round(dur, 4),
                    "breed": normalize_label(first.get("breed"), BREED_LABELS),
                    "age_group": normalize_label(first.get("age_group"), AGE_GROUP_LABELS),
                    "activity": None,
                    "environment": None,
                    "arousal": None,
                    "valence": None,
                    "edbu_collapsed": collapsed_tokens if collapsed_tokens else None,
                    "edbu_full": full_tokens if full_tokens else None,
                }
            )
    if want_units:
        for _, row in meta.iterrows():
            audio_file = (catvd_dir / str(row["barkunit_audio"])).resolve()
            if not audio_file.exists():
                continue
            dur = float(row.get("barkunit_duration_seconds", 0.0) or 0.0)
            if dur <= 0.0:
                dur = get_audio_duration(audio_file)
            collapsed = str(row.get("gmm_transcript_collapsed", "")).strip()
            full = str(row.get("gmm_transcript_full", "")).strip()
            rows.append(
                {
                    "sample_id": f"catvd_{row['dog_id']}_{row['barkseq_id']}_{row['bark_unit_id']}",
                    "dataset": DATASET_CATVD,
                    "split": "",
                    "audio_path": str(audio_file),
                    "dog_id": str(row["dog_id"]),
                    "duration_sec": round(dur, 4),
                    "breed": normalize_label(row.get("breed"), BREED_LABELS),
                    "age_group": normalize_label(row.get("age_group"), AGE_GROUP_LABELS),
                    "activity": None,
                    "environment": None,
                    "arousal": None,
                    "valence": None,
                    "edbu_collapsed": collapsed if collapsed else None,
                    "edbu_full": full if full else None,
                }
            )

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    # Single shared dog_id-disjoint split guarantees ZERO leakage across Barkseqs and Bark Units!
    return split_catvd_by_dog_id(df, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)


def _parse_bpae(bpae_dir: Path, seed: int = 42) -> pd.DataFrame:
    if not bpae_dir.exists():
        print(f"[warn] BpAE dir not found at {bpae_dir}, skipping.")
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    rows: List[Dict[str, object]] = []
    split_specs = [
        ("train", bpae_dir / "train", bpae_dir / "train" / "train_label.csv"),
        ("val", bpae_dir / "validation", bpae_dir / "validation" / "valid_labels.csv"),
    ]
    for split_name, audio_root, csv_path in split_specs:
        if not csv_path.exists():
            continue
        wav_index = index_wavs_by_stem(audio_root)
        df = pd.read_csv(csv_path)
        env_col = _read_bpae_env_column(df)
        act_col = "activity" if "activity" in df.columns else ("act_category" if "act_category" in df.columns else None)

        for _, row in df.iterrows():
            aid = str(row["audio_id"]).strip()
            stem = Path(aid).stem.lower()
            wav_path = wav_index.get(stem)
            if wav_path is None:
                continue
            act = normalize_activity(row[act_col]) if act_col else None
            env = normalize_environment(row[env_col]) if env_col else None
            if act is None and env is None:
                continue
            rows.append(
                {
                    "sample_id": f"bpae_{split_name}_{stem}",
                    "dataset": DATASET_BPAE,
                    "split": split_name,
                    "audio_path": str(wav_path),
                    "dog_id": f"bpae_{stem}",
                    "duration_sec": round(get_audio_duration(wav_path), 4),
                    "breed": None,
                    "age_group": None,
                    "activity": act,
                    "environment": env,
                    "arousal": None,
                    "valence": None,
                    "edbu_collapsed": None,
                    "edbu_full": None,
                }
            )

    out = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    # Also carve a deterministic small test slice from train? No — keep official train/val intact
    # and mark missing test explicitly if user wants; evaluate.py handles val/test cleanly.
    return out


def _parse_emotional_canines(emo_dir: Path) -> pd.DataFrame:
    if not emo_dir.exists():
        print(f"[warn] EmotionalCanines dir not found at {emo_dir}, skipping.")
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    wav_index = index_wavs_by_stem(emo_dir)
    rows: List[Dict[str, object]] = []

    for csv_path in sorted(emo_dir.rglob("*.csv")):
        name_lower = csv_path.name.lower()
        if "train" in name_lower:
            split_name = "train"
        elif "val" in name_lower:
            split_name = "val"
        elif "test" in name_lower:
            split_name = "test"
        else:
            continue

        breed_hint: Optional[str] = None
        if "husky" in name_lower:
            breed_hint = "husky"
        elif "shiba" in name_lower:
            breed_hint = "shiba_inu"

        df = pd.read_csv(csv_path)
        if "audio_id" not in df.columns:
            continue
        for _, row in df.iterrows():
            aid = str(row["audio_id"]).strip()
            stem = Path(aid).stem.lower()
            wav_path = wav_index.get(stem)
            if wav_path is None:
                continue
            aro = normalize_label(row.get("arousal"), AROUSAL_LABELS)
            val = normalize_label(row.get("valence"), VALENCE_LABELS)
            if aro is None and val is None:
                continue
            rows.append(
                {
                    "sample_id": f"emo_{split_name}_{stem}",
                    "dataset": DATASET_EMOTION,
                    "split": split_name,
                    "audio_path": str(wav_path),
                    "dog_id": f"emo_{stem}",
                    "duration_sec": round(get_audio_duration(wav_path), 4),
                    "breed": breed_hint,
                    "age_group": None,
                    "activity": None,
                    "environment": None,
                    "arousal": aro,
                    "valence": val,
                    "edbu_collapsed": None,
                    "edbu_full": None,
                }
            )

    return pd.DataFrame(rows, columns=MANIFEST_COLUMNS)


def summarize_manifest(df: pd.DataFrame) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "total_samples": int(len(df)),
        "by_dataset": df["dataset"].value_counts().to_dict() if not df.empty else {},
        "by_split": df["split"].value_counts().to_dict() if not df.empty else {},
        "by_dataset_and_split": {},
        "label_counts": {},
    }
    if not df.empty:
        ds_split = df.groupby(["dataset", "split"]).size().to_dict()
        summary["by_dataset_and_split"] = {f"{k[0]}_{k[1]}": int(v) for k, v in ds_split.items()}
        for col in ("breed", "age_group", "activity", "environment", "arousal", "valence"):
            counts = df[col].dropna().value_counts().to_dict()
            summary["label_counts"][col] = {str(k): int(v) for k, v in counts.items()}
        # Verify CATVD speaker disjointness in summary
        catvd_df = df[df["dataset"] == DATASET_CATVD]
        if not catvd_df.empty:
            t_dogs = set(catvd_df.loc[catvd_df["split"] == "train", "dog_id"].astype(str))
            v_dogs = set(catvd_df.loc[catvd_df["split"] == "val", "dog_id"].astype(str))
            te_dogs = set(catvd_df.loc[catvd_df["split"] == "test", "dog_id"].astype(str))
            summary["catvd_speaker_counts"] = {
                "train": len(t_dogs),
                "val": len(v_dogs),
                "test": len(te_dogs),
                "train_val_overlap": len(t_dogs & v_dogs),
                "train_test_overlap": len(t_dogs & te_dogs),
                "val_test_overlap": len(v_dogs & te_dogs),
            }
    return summary


def build_manifest_from_local(
    catvd_dir: Optional[Path] = None,
    bpae_dir: Optional[Path] = None,
    emo_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    max_catvd_dogs: Optional[int] = None,
    use_barkunits: bool = False,
    include_both_catvd: bool = False,
    seed: int = 42,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Build the unified manifest from already-extracted local directories (test-friendly)."""
    frames: List[pd.DataFrame] = []
    if catvd_dir is not None:
        frames.append(
            _parse_catvd(
                Path(catvd_dir),
                max_dogs=max_catvd_dogs,
                use_barkunits=use_barkunits,
                include_both=include_both_catvd,
                seed=seed,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
            )
        )
    if bpae_dir is not None:
        frames.append(_parse_bpae(Path(bpae_dir), seed=seed))
    if emo_dir is not None:
        frames.append(_parse_emotional_canines(Path(emo_dir)))

    non_empty = [f for f in frames if not f.empty]
    if non_empty:
        manifest = pd.concat(non_empty, ignore_index=True)
    else:
        manifest = pd.DataFrame(columns=MANIFEST_COLUMNS)

    # Filter out obviously zero/corrupt clips
    if not manifest.empty:
        manifest = manifest[manifest["duration_sec"].fillna(0.0) >= 0.05].reset_index(drop=True)

    summary = summarize_manifest(manifest)

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(out_path / "manifest.csv", index=False)
        (out_path / "dataset_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[done] Saved manifest ({len(manifest)} rows) -> {out_path / 'manifest.csv'}")

    return manifest, summary


def download_all_datasets(
    data_dir: Path,
    include_barkunits: bool = False,
    skip_catvd: bool = False,
    skip_bpae: bool = False,
    skip_emotion: bool = False,
) -> Mapping[str, Optional[Path]]:
    """Download and extract all three ungated Hugging Face canine datasets."""
    from huggingface_hub import hf_hub_download, snapshot_download

    raw_dir = data_dir / "raw"
    extracted_dir = data_dir / "extracted"
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    catvd_out: Optional[Path] = None
    if not skip_catvd:
        catvd_out = extracted_dir / "catvd"
        catvd_out.mkdir(parents=True, exist_ok=True)
        print(f"[download] {CATVD_REPO} metadata + shards...")
        meta_file = hf_hub_download(
            repo_id=CATVD_REPO,
            filename="barkunit_metadata.tsv",
            repo_type="dataset",
            local_dir=str(catvd_out),
        )
        assert Path(meta_file).exists()
        seq_tar = hf_hub_download(
            repo_id=CATVD_REPO,
            filename=CATVD_BARKSEQ_SHARD,
            repo_type="dataset",
            local_dir=str(raw_dir / "catvd"),
        )
        _safe_extract_tar(Path(seq_tar), catvd_out, "barkseqs_all")
        if include_barkunits:
            for idx, shard in enumerate(CATVD_BARKUNIT_SHARDS):
                bu_tar = hf_hub_download(
                    repo_id=CATVD_REPO,
                    filename=shard,
                    repo_type="dataset",
                    local_dir=str(raw_dir / "catvd"),
                )
                _safe_extract_tar(Path(bu_tar), catvd_out, f"barkunits_{idx}")

    bpae_out: Optional[Path] = None
    if not skip_bpae:
        bpae_out = extracted_dir / "bpae"
        (bpae_out / "train").mkdir(parents=True, exist_ok=True)
        (bpae_out / "validation").mkdir(parents=True, exist_ok=True)
        print(f"[download] {BPAE_REPO}...")
        for rel in ("train/train_label.csv", "validation/valid_labels.csv"):
            hf_hub_download(
                repo_id=BPAE_REPO,
                filename=rel,
                repo_type="dataset",
                local_dir=str(bpae_out),
            )
        for rel, dest, marker in [
            ("train/split1.zip", bpae_out / "train", "split1"),
            ("train/split2.zip", bpae_out / "train", "split2"),
            ("validation/valid_audios.zip", bpae_out / "validation", "valid_audios"),
        ]:
            zp = hf_hub_download(
                repo_id=BPAE_REPO,
                filename=rel,
                repo_type="dataset",
                local_dir=str(raw_dir / "bpae"),
            )
            _safe_extract_zip(Path(zp), dest, marker)

    emo_out: Optional[Path] = None
    if not skip_emotion:
        emo_out = extracted_dir / "emotional_canines"
        print(f"[download] {EMOTION_REPO}...")
        snapshot_download(
            repo_id=EMOTION_REPO,
            repo_type="dataset",
            local_dir=str(emo_out),
            allow_patterns=["*.csv", "train/**/*.wav", "validation/**/*.wav", "README.md"],
        )

    return {"catvd": catvd_out, "bpae": bpae_out, "emo": emo_out}


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Download and prepare unified CanineLang manifest.")
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--include-barkunits", action="store_true", help="Also extract CATVD Bark Unit tar shards.")
    parser.add_argument("--use-barkunits", action="store_true", help="Use Bark Units instead of parent Barkseqs.")
    parser.add_argument("--include-both-catvd", action="store_true", help="Include BOTH Bark Units and Barkseqs with shared dog_id split.")
    parser.add_argument("--max-catvd-dogs", type=int, default=None, help="Limit number of CATVD dogs (for fast tests).")
    parser.add_argument("--skip-catvd", action="store_true")
    parser.add_argument("--skip-bpae", action="store_true")
    parser.add_argument("--skip-emotion", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    paths = download_all_datasets(
        data_dir=data_dir,
        include_barkunits=args.include_barkunits or args.use_barkunits or args.include_both_catvd,
        skip_catvd=args.skip_catvd,
        skip_bpae=args.skip_bpae,
        skip_emotion=args.skip_emotion,
    )
    _, summary = build_manifest_from_local(
        catvd_dir=paths["catvd"],
        bpae_dir=paths["bpae"],
        emo_dir=paths["emo"],
        out_dir=data_dir,
        max_catvd_dogs=args.max_catvd_dogs,
        use_barkunits=args.use_barkunits,
        include_both_catvd=args.include_both_catvd,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
