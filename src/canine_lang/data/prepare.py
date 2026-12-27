"""Download, normalize, and build a unified speaker-disjoint manifest from:
1. ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset (CATVD)
2. ArlingtonCL2/Barkopedia_Dog_Act_Env (BpAE)
3. ArlingtonCL2/BarkopediaDogEmotionClassification_Data (EmotionalCanines)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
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
from canine_lang.data.clean import annotate_manifest_quality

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
    "group_id",
    "catvd_granularity",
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

_GENERIC_GROUP_PREFIXES = {
    "train",
    "val",
    "valid",
    "validation",
    "test",
    "audio",
    "clip",
    "clips",
    "sample",
    "samples",
    "dog",
    "husky",
    "shiba",
    "shiba_inu",
    "pitbull",
    "labrador",
    "chihuahua",
    "german_shepherd",
    "husky_train",
    "husky_val",
    "husky_validation",
    "husky_test",
    "shiba_train",
    "shiba_val",
    "shiba_validation",
    "shiba_test",
    "shiba_inu_train",
    "shiba_inu_val",
    "shiba_inu_test",
    "bpae_train",
    "bpae_val",
    "bpae_test",
}

_TRAILING_CLIP_SUFFIX_RE = re.compile(
    r"^(?P<prefix>.+?)(?:_(?:seg|segment|clip|chunk|part|crop|slice|sub)[-_]?\d+|[-_]\d{1,6})$",
    re.IGNORECASE,
)


def _extract_recording_group_id(
    dataset: str,
    stem: str,
    row: Optional[Mapping[str, object]] = None,
) -> str:
    """Derive a leakage-safe recording/speaker group ID without collapsing generic prefixes."""
    if dataset == DATASET_CATVD:
        if row is not None and row.get("dog_id") is not None:
            return str(row["dog_id"]).strip()
        return f"catvd_{stem}"

    if row is not None:
        if dataset == DATASET_BPAE:
            col_candidates = ("video_id", "source_id", "recording_id", "dog_id")
        else:
            col_candidates = ("dog_id", "speaker_id", "session_id", "subject_id", "video_id", "recording_id")
        for col in col_candidates:
            if col in row:
                raw_val = row.get(col)
                if raw_val is not None and not (isinstance(raw_val, float) and np.isnan(raw_val)):
                    val = str(raw_val).strip()
                    if val and val.lower() not in {"nan", "none", "null", "unknown"}:
                        return f"{dataset}_{val}"

    clean_stem = Path(str(stem)).stem.lower().strip()
    m = _TRAILING_CLIP_SUFFIX_RE.match(clean_stem)
    if m:
        prefix = m.group("prefix").strip("_- ")
        # Guard against collapsing e.g. `husky_train_00001` or `audio_00001` into one huge group
        if prefix and prefix not in _GENERIC_GROUP_PREFIXES and not re.fullmatch(r"\d+", prefix):
            return f"{dataset}_{prefix}"
    return f"{dataset}_{clean_stem}"


def split_grouped_stratified(
    df: pd.DataFrame,
    group_col: str = "group_id",
    stratify_col: Optional[str] = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Group-disjoint stratified split with strict zero-overlap assertion."""
    out = df.copy()
    if out.empty:
        out["split"] = pd.Series(dtype="object")
        return out

    rng = random.Random(seed)
    strata_to_groups: Dict[str, List[str]] = defaultdict(list)
    for gid, grp in out.groupby(group_col):
        if stratify_col and stratify_col in grp.columns:
            counts = grp[stratify_col].dropna().astype(str).value_counts()
            key = str(counts.index[0]) if len(counts) > 0 else "_none"
        else:
            key = "_all"
        strata_to_groups[key].append(str(gid))

    group_to_split: Dict[str, str] = {}
    for _, groups in sorted(strata_to_groups.items()):
        groups_shuffled = list(groups)
        rng.shuffle(groups_shuffled)
        n = len(groups_shuffled)
        if n <= 2:
            for g in groups_shuffled:
                group_to_split[g] = "train"
            continue
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_val + n_test >= n:
            n_val = max(0, min(n_val, n - 2))
            n_test = max(1, min(n_test, n - n_val - 1))

        for g in groups_shuffled[:n_test]:
            group_to_split[g] = "test"
        for g in groups_shuffled[n_test : n_test + n_val]:
            group_to_split[g] = "val"
        for g in groups_shuffled[n_test + n_val :]:
            group_to_split[g] = "train"

    all_groups = sorted(group_to_split.keys())
    if len(all_groups) >= 3:
        # Ensure global non-empty val and test splits even when every stratum is tiny
        split_counts = defaultdict(int)
        for s in group_to_split.values():
            split_counts[s] += 1
        train_candidates = [g for g in all_groups if group_to_split[g] == "train"]
        rng.shuffle(train_candidates)
        if split_counts["test"] == 0 and train_candidates:
            picked = train_candidates.pop()
            group_to_split[picked] = "test"
            split_counts["test"] += 1
            split_counts["train"] -= 1
        if split_counts["val"] == 0 and train_candidates:
            picked = train_candidates.pop()
            group_to_split[picked] = "val"
            split_counts["val"] += 1
            split_counts["train"] -= 1

    out["split"] = out[group_col].astype(str).map(group_to_split)

    train_g = set(out.loc[out["split"] == "train", group_col].astype(str))
    val_g = set(out.loc[out["split"] == "val", group_col].astype(str))
    test_g = set(out.loc[out["split"] == "test", group_col].astype(str))
    assert train_g.isdisjoint(val_g), f"Leakage between train and val on {group_col}!"
    assert train_g.isdisjoint(test_g), f"Leakage between train and test on {group_col}!"
    assert val_g.isdisjoint(test_g), f"Leakage between val and test on {group_col}!"
    return out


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

    out = split_grouped_stratified(
        df,
        group_col="dog_id",
        stratify_col="breed",
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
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
                    "group_id": str(first["dog_id"]),
                    "catvd_granularity": "barkseq",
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
                    "group_id": str(row["dog_id"]),
                    "catvd_granularity": "barkunit",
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


def _parse_bpae(bpae_dir: Path, seed: int = 42, strict_v3_splits: bool = False) -> pd.DataFrame:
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
            gid = _extract_recording_group_id(DATASET_BPAE, stem, row.to_dict())
            rows.append(
                {
                    "sample_id": f"bpae_{split_name}_{stem}",
                    "dataset": DATASET_BPAE,
                    "split": split_name,
                    "audio_path": str(wav_path),
                    "dog_id": f"bpae_{stem}",
                    "group_id": gid,
                    "catvd_granularity": None,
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
    if strict_v3_splits and not out.empty:
        out = split_grouped_stratified(
            out,
            group_col="group_id",
            stratify_col="activity",
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
        )
    return out


def _parse_emotional_canines(
    emo_dir: Path,
    seed: int = 42,
    strict_v3_splits: bool = False,
) -> pd.DataFrame:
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
            gid = _extract_recording_group_id(DATASET_EMOTION, stem, row.to_dict())
            rows.append(
                {
                    "sample_id": f"emo_{split_name}_{stem}",
                    "dataset": DATASET_EMOTION,
                    "split": split_name,
                    "audio_path": str(wav_path),
                    "dog_id": f"emo_{stem}",
                    "group_id": gid,
                    "catvd_granularity": None,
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

    out = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if strict_v3_splits and not out.empty:
        out = split_grouped_stratified(
            out,
            group_col="group_id",
            stratify_col="arousal",
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
        )
    return out


def _parse_esc50_dogs(esc50_dir: Path, seed: int = 42) -> pd.DataFrame:
    """Parse dog clips from an open-licensed local ESC-50 directory (optional source)."""
    meta_path = esc50_dir / "meta" / "esc50.csv"
    audio_dir = esc50_dir / "audio"
    if not meta_path.exists() or not audio_dir.exists():
        print(f"[warn] ESC-50 metadata/audio not found under {esc50_dir}, skipping.")
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    df = pd.read_csv(meta_path)
    if "category" not in df.columns or "filename" not in df.columns:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    dog_df = df[df["category"].astype(str).str.lower().str.strip() == "dog"].copy()
    if dog_df.empty:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    rows: List[Dict[str, object]] = []
    for _, row in dog_df.iterrows():
        wav_path = (audio_dir / str(row["filename"])).resolve()
        if not wav_path.exists():
            continue
        stem = wav_path.stem.lower()
        src_file = str(row.get("src_file", stem)).strip()
        rows.append(
            {
                "sample_id": f"esc50_{stem}",
                "dataset": "esc50",
                "split": "",
                "audio_path": str(wav_path),
                "dog_id": f"esc50_{src_file}",
                "group_id": f"esc50_{src_file}",
                "catvd_granularity": None,
                "duration_sec": round(get_audio_duration(wav_path), 4),
                "breed": None,
                "age_group": None,
                "activity": None,
                "environment": None,
                "arousal": None,
                "valence": None,
                "edbu_collapsed": None,
                "edbu_full": None,
            }
        )

    out = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if not out.empty:
        out = split_grouped_stratified(
            out,
            group_col="group_id",
            stratify_col=None,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
        )
    return out


def _parse_external_csv(csv_path: Path, dataset_name: str, seed: int = 42) -> pd.DataFrame:
    """Parse an optional open-licensed Zenodo/Kaggle CSV manifest into canonical schema."""
    if not csv_path.exists():
        print(f"[warn] External CSV not found at {csv_path}, skipping.")
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    df = pd.read_csv(csv_path)
    if "audio_path" not in df.columns:
        return pd.DataFrame(columns=MANIFEST_COLUMNS)

    rows: List[Dict[str, object]] = []
    for idx, row in df.iterrows():
        wav_path = Path(str(row["audio_path"])).resolve()
        if not wav_path.exists():
            continue
        stem = wav_path.stem.lower()
        gid = _extract_recording_group_id(dataset_name, stem, row.to_dict())
        rows.append(
            {
                "sample_id": str(row.get("sample_id", f"{dataset_name}_{idx}_{stem}")),
                "dataset": dataset_name,
                "split": "",
                "audio_path": str(wav_path),
                "dog_id": gid,
                "group_id": gid,
                "catvd_granularity": None,
                "duration_sec": round(get_audio_duration(wav_path), 4),
                "breed": normalize_label(row.get("breed"), BREED_LABELS),
                "age_group": normalize_label(row.get("age_group"), AGE_GROUP_LABELS),
                "activity": normalize_activity(row.get("activity")),
                "environment": normalize_environment(row.get("environment")),
                "arousal": normalize_label(row.get("arousal"), AROUSAL_LABELS),
                "valence": normalize_label(row.get("valence"), VALENCE_LABELS),
                "edbu_collapsed": None,
                "edbu_full": None,
            }
        )
    out = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if not out.empty:
        out = split_grouped_stratified(
            out,
            group_col="group_id",
            stratify_col="activity" if out["activity"].notna().any() else ("arousal" if out["arousal"].notna().any() else None),
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
        )
    return out


def build_data_audit(
    df: pd.DataFrame,
    quality_summary: Optional[Dict[str, object]] = None,
    assert_zero_overlap: bool = False,
) -> Dict[str, object]:
    """Build a referee-ready dataset audit including overlap checks across every dataset."""
    audit: Dict[str, object] = {
        "total_samples": int(len(df)),
        "by_dataset": {},
        "by_split": df["split"].value_counts().to_dict() if not df.empty and "split" in df.columns else {},
        "group_overlap": {},
        "all_overlaps_zero": True,
        "quality_summary": quality_summary,
    }
    if df.empty:
        return audit

    group_col = "group_id" if "group_id" in df.columns else "dog_id"
    for ds_name, ds_df in df.groupby("dataset"):
        ds_key = str(ds_name)
        durations = ds_df["duration_sec"].dropna().astype(float).to_numpy()
        dur_stats = (
            {
                "min": round(float(np.min(durations)), 4),
                "median": round(float(np.median(durations)), 4),
                "p95": round(float(np.percentile(durations, 95)), 4),
                "max": round(float(np.max(durations)), 4),
            }
            if durations.size > 0
            else {}
        )
        split_counts = {str(k): int(v) for k, v in ds_df["split"].value_counts().items()}
        label_counts: Dict[str, Dict[str, int]] = {}
        for col in ("breed", "age_group", "activity", "environment", "arousal", "valence"):
            if col in ds_df.columns:
                c = ds_df[col].dropna().value_counts().to_dict()
                if c:
                    label_counts[col] = {str(k): int(v) for k, v in c.items()}

        tr_g = set(ds_df.loc[ds_df["split"] == "train", group_col].dropna().astype(str))
        va_g = set(ds_df.loc[ds_df["split"] == "val", group_col].dropna().astype(str))
        te_g = set(ds_df.loc[ds_df["split"] == "test", group_col].dropna().astype(str))
        ov = {
            "group_col": group_col,
            "train_groups": len(tr_g),
            "val_groups": len(va_g),
            "test_groups": len(te_g),
            "train_val_overlap": len(tr_g & va_g),
            "train_test_overlap": len(tr_g & te_g),
            "val_test_overlap": len(va_g & te_g),
        }
        has_overlap = any(ov[k] > 0 for k in ("train_val_overlap", "train_test_overlap", "val_test_overlap"))
        if has_overlap:
            audit["all_overlaps_zero"] = False
        if assert_zero_overlap and has_overlap:
            raise AssertionError(f"Group leakage detected in dataset '{ds_key}': {ov}")

        audit["group_overlap"][ds_key] = ov
        audit["by_dataset"][ds_key] = {
            "total": int(len(ds_df)),
            "splits": split_counts,
            "duration_sec": dur_stats,
            "label_counts": label_counts,
        }

    return audit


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
    strict_v3_splits: bool = False,
    run_cleaning: bool = False,
    esc50_dir: Optional[Path] = None,
    external_csvs: Optional[List[Tuple[str, Path]]] = None,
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
        frames.append(_parse_bpae(Path(bpae_dir), seed=seed, strict_v3_splits=strict_v3_splits))
    if emo_dir is not None:
        frames.append(_parse_emotional_canines(Path(emo_dir), seed=seed, strict_v3_splits=strict_v3_splits))
    if esc50_dir is not None:
        frames.append(_parse_esc50_dogs(Path(esc50_dir), seed=seed))
    if external_csvs:
        for ds_name, csv_path in external_csvs:
            frames.append(_parse_external_csv(Path(csv_path), ds_name, seed=seed))

    non_empty = [f for f in frames if not f.empty]
    if non_empty:
        manifest = pd.concat(non_empty, ignore_index=True)
    else:
        manifest = pd.DataFrame(columns=MANIFEST_COLUMNS)

    # Filter out obviously zero/corrupt clips
    if not manifest.empty:
        manifest = manifest[manifest["duration_sec"].fillna(0.0) >= 0.05].reset_index(drop=True)

    quality_summary: Optional[Dict[str, object]] = None
    if run_cleaning and not manifest.empty:
        manifest, quality_summary = annotate_manifest_quality(manifest)

    summary = summarize_manifest(manifest)
    audit: Optional[Dict[str, object]] = None
    if strict_v3_splits or run_cleaning:
        audit = build_data_audit(
            manifest,
            quality_summary=quality_summary,
            assert_zero_overlap=strict_v3_splits,
        )
        summary["all_overlaps_zero"] = audit["all_overlaps_zero"]
        summary["group_overlap"] = audit["group_overlap"]
        if quality_summary is not None:
            summary["quality_summary"] = quality_summary

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(out_path / "manifest.csv", index=False)
        (out_path / "dataset_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if audit is not None:
            (out_path / "data_audit.json").write_text(
                json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        if run_cleaning and "is_clean_tts" in manifest.columns:
            clean_df = manifest[manifest["is_clean_tts"].astype(bool)].reset_index(drop=True)
            clean_df.to_csv(out_path / "manifest_clean_tts.csv", index=False)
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
    parser.add_argument("--strict-v3-splits", action="store_true", help="Create zero-leakage grouped train/val/test splits for ALL datasets.")
    parser.add_argument("--run-cleaning", action="store_true", help="Compute acoustic quality metrics, data_audit.json, and manifest_clean_tts.csv.")
    parser.add_argument("--v3-research", action="store_true", help="Preset enabling --include-both-catvd, --strict-v3-splits, and --run-cleaning.")
    parser.add_argument("--esc50-dir", type=str, default=None, help="Optional local ESC-50 directory for dog clips.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    include_both = args.include_both_catvd or args.v3_research
    strict_splits = args.strict_v3_splits or args.v3_research
    run_cleaning = args.run_cleaning or args.v3_research

    data_dir = Path(args.data_dir)
    paths = download_all_datasets(
        data_dir=data_dir,
        include_barkunits=args.include_barkunits or args.use_barkunits or include_both,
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
        include_both_catvd=include_both,
        seed=args.seed,
        strict_v3_splits=strict_splits,
        run_cleaning=run_cleaning,
        esc50_dir=Path(args.esc50_dir) if args.esc50_dir else None,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
