"""Download and prepare the InterPet4D tri-modal dataset (Audio + RGB Ego Video + 3D Dog Skeleton)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from canine_lang.constants import extract_interpet_behaviors

INTERPET_REPO = "ohicarip/interpet4d"

INTERPET_MANIFEST_COLUMNS = [
    "clip_id",
    "dog_id",
    "split",
    "duration_sec",
    "audio_path",
    "video_path",
    "smal_path",
    "pet_npy_path",
    "caption",
    "behaviors",
]


def _extract_dog_id(clip_id: str) -> str:
    # Format: interpet_dog01_p01_take01_ego_001
    parts = clip_id.split("_")
    for p in parts:
        if p.startswith("dog") and len(p) >= 4:
            return p
    return clip_id


def split_interpet_by_dog_id(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Strict speaker-disjoint split across InterPet4D dogs (`dog00`..`dog12`)."""
    out = df.copy()
    if out.empty:
        out["split"] = pd.Series(dtype="object")
        return out

    dogs = sorted(out["dog_id"].astype(str).unique().tolist())
    rng = random.Random(seed)
    rng.shuffle(dogs)
    n = len(dogs)

    dog_to_split: Dict[str, str] = {}
    if n < 3:
        for d in dogs:
            dog_to_split[d] = "train"
    else:
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_val + n_test >= n:
            n_val = 1
            n_test = max(0, n - 2)
        for d in dogs[:n_test]:
            dog_to_split[d] = "test"
        for d in dogs[n_test : n_test + n_val]:
            dog_to_split[d] = "val"
        for d in dogs[n_test + n_val :]:
            dog_to_split[d] = "train"

    out["split"] = out["dog_id"].astype(str).map(dog_to_split)

    t_dogs = set(out.loc[out["split"] == "train", "dog_id"].astype(str))
    v_dogs = set(out.loc[out["split"] == "val", "dog_id"].astype(str))
    te_dogs = set(out.loc[out["split"] == "test", "dog_id"].astype(str))
    assert t_dogs.isdisjoint(v_dogs), "InterPet4D train/val dog_id leakage!"
    assert t_dogs.isdisjoint(te_dogs), "InterPet4D train/test dog_id leakage!"
    assert v_dogs.isdisjoint(te_dogs), "InterPet4D val/test dog_id leakage!"
    return out


def build_interpet_manifest(
    interpet_dir: Path,
    out_dir: Optional[Path] = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Join InterPet4D audio, ego RGB video, cleaned 3D SMAL motion, 20-joint skeleton, and captions."""
    root = Path(interpet_dir)
    caption_csv = root / "video_caption" / "captions.csv"
    caption_map: Dict[str, Dict[str, object]] = {}
    if caption_csv.exists():
        cdf = pd.read_csv(caption_csv)
        for _, row in cdf.iterrows():
            rid = str(row.get("recording_id", "")).strip()
            if rid:
                caption_map[rid] = {
                    "caption": str(row.get("caption", "")).strip(),
                    "duration_sec": float(row.get("duration_seconds", 0.0) or 0.0),
                }

    audio_dir = root / "interpet_audio"
    audio_files = sorted(audio_dir.glob("*.mp3")) + sorted(audio_dir.glob("*.wav")) if audio_dir.exists() else []
    smal_dir = root / "cleanup_smal" / "clips"
    pet_dir = root / "pet_npy"
    video_dir = root / "video"

    rows: List[Dict[str, object]] = []
    for audio_path in audio_files:
        clip_id = audio_path.stem
        # Crucial InterPet4D convention: cleanup_smal filenames omit the leading 'interpet_' prefix!
        cleanup_id = clip_id.removeprefix("interpet_")
        smal_path = smal_dir / f"{cleanup_id}.npz"
        pet_path = pet_dir / f"{clip_id}.npy"
        vid_path = video_dir / clip_id / "sync_ego_cam.mp4"

        cap_info = caption_map.get(clip_id, {})
        caption = str(cap_info.get("caption", ""))
        dur = float(cap_info.get("duration_sec", 0.0) or 0.0)
        behaviors = extract_interpet_behaviors(caption)

        rows.append(
            {
                "clip_id": clip_id,
                "dog_id": _extract_dog_id(clip_id),
                "split": "",
                "duration_sec": round(dur, 3),
                "audio_path": str(audio_path.resolve()),
                "video_path": str(vid_path.resolve()) if vid_path.exists() else "",
                "smal_path": str(smal_path.resolve()) if smal_path.exists() else "",
                "pet_npy_path": str(pet_path.resolve()) if pet_path.exists() else "",
                "caption": caption,
                "behaviors": "|".join(behaviors),
            }
        )

    df = pd.DataFrame(rows, columns=INTERPET_MANIFEST_COLUMNS)
    df = split_interpet_by_dog_id(df, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

    behavior_counts: Dict[str, int] = {}
    for bstr in df["behaviors"].fillna("").tolist():
        for b in str(bstr).split("|"):
            if b:
                behavior_counts[b] = behavior_counts.get(b, 0) + 1

    summary: Dict[str, object] = {
        "total_clips": int(len(df)),
        "with_video": int((df["video_path"].astype(str).str.len() > 0).sum()) if not df.empty else 0,
        "with_smal_3d": int((df["smal_path"].astype(str).str.len() > 0).sum()) if not df.empty else 0,
        "with_pet_npy": int((df["pet_npy_path"].astype(str).str.len() > 0).sum()) if not df.empty else 0,
        "by_split": df["split"].value_counts().to_dict() if not df.empty else {},
        "unique_dogs": int(df["dog_id"].nunique()) if not df.empty else 0,
        "behavior_counts": dict(sorted(behavior_counts.items(), key=lambda kv: -kv[1])),
    }

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "interpet_manifest.csv", index=False)
        (out / "interpet_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[done] Saved InterPet4D manifest ({len(df)} clips) -> {out / 'interpet_manifest.csv'}")

    return df, summary


def download_interpet4d(data_dir: Path, include_video: bool = True) -> Path:
    """Download InterPet4D compact tri-modal subset (~6.4 GB with ego video, ~375 MB without)."""
    from huggingface_hub import snapshot_download

    target_dir = Path(data_dir) / "interpet4d"
    target_dir.mkdir(parents=True, exist_ok=True)
    patterns = [
        "README.md",
        "video_caption/captions.csv",
        "interpet_audio/*.mp3",
        "cleanup_smal/clips/*.npz",
        "pet_npy/*.npy",
    ]
    if include_video:
        # Only pull the single ego-centric RGB view (~6 GB total instead of 60+ GB multi-cam!)
        patterns.append("video/*/sync_ego_cam.mp4")

    print(f"[download] {INTERPET_REPO} (include_video={include_video}) -> {target_dir}")
    snapshot_download(
        repo_id=INTERPET_REPO,
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=patterns,
    )
    return target_dir


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Download and prepare InterPet4D tri-modal manifest.")
    parser.add_argument("--data-dir", type=str, default="/content/data")
    parser.add_argument("--no-video", action="store_true", help="Skip downloading sync_ego_cam.mp4.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    interpet_dir = download_interpet4d(data_dir, include_video=not args.no_video)
    _, summary = build_interpet_manifest(interpet_dir, out_dir=data_dir, seed=args.seed)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
