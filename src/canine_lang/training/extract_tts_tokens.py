"""Extract EnCodec 24 kHz 4-codebook discrete tokens for fast CanineCodecLM training."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from canine_lang.audio_utils import load_audio
from canine_lang.models.tts_model import CanineCodec, NUM_CODEBOOKS


def extract_split_tokens(
    df: pd.DataFrame,
    codec: CanineCodec,
    max_duration_sec: float = 4.0,
    min_duration_sec: float = 0.25,
    batch_size: int = 16,
) -> List[Dict[str, object]]:
    """Batch-encode audio clips into compact int16 EnCodec token arrays + condition metadata."""
    filtered = df[
        (df["duration_sec"].fillna(0.0) >= min_duration_sec)
        & (df["duration_sec"].fillna(0.0) <= max_duration_sec + 2.0)
    ].reset_index(drop=True)

    records: List[Dict[str, object]] = []
    sr = codec.sample_rate
    max_samples = int(round(max_duration_sec * sr))

    for start in tqdm(range(0, len(filtered), batch_size), desc="Encoding EnCodec tokens"):
        chunk = filtered.iloc[start : start + batch_size]
        wavs: List[np.ndarray] = []
        frame_caps: List[int] = []
        for _, row in chunk.iterrows():
            wav = load_audio(row["audio_path"], target_sr=sr, max_duration_sec=max_duration_sec, normalize=True)
            if wav.shape[0] < int(min_duration_sec * sr):
                wav = np.pad(wav, (0, int(min_duration_sec * sr) - wav.shape[0]))
            wavs.append(wav)
            # 75 Hz frame rate at 24 kHz
            frame_caps.append(max(4, int(round(wav.shape[0] / sr * 75.0))))

        max_len = min(max_samples, max(w.shape[0] for w in wavs))
        batch_t = torch.zeros((len(wavs), max_len), dtype=torch.float32)
        for i, w in enumerate(wavs):
            n = min(w.shape[0], max_len)
            batch_t[i, :n] = torch.from_numpy(w[:n])

        codes_batch = codec.encode_waveform(batch_t)  # (B, 4, F)

        for i, (_, row) in enumerate(chunk.iterrows()):
            cap = min(frame_caps[i], codes_batch.shape[-1])
            codes = codes_batch[i, :NUM_CODEBOOKS, :cap].to(torch.int16).contiguous()
            records.append(
                {
                    "sample_id": str(row.get("sample_id", "")),
                    "codes": codes,
                    "breed": None if pd.isna(row.get("breed")) else str(row.get("breed")),
                    "age_group": None if pd.isna(row.get("age_group")) else str(row.get("age_group")),
                    "activity": None if pd.isna(row.get("activity")) else str(row.get("activity")),
                    "arousal": None if pd.isna(row.get("arousal")) else str(row.get("arousal")),
                    "valence": None if pd.isna(row.get("valence")) else str(row.get("valence")),
                    "edbu_collapsed": None if pd.isna(row.get("edbu_collapsed")) else str(row.get("edbu_collapsed")),
                }
            )
    return records


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pre-extract EnCodec 24kHz tokens for Canine TTS.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="facebook/encodec_24khz")
    parser.add_argument("--bandwidth", type=float, default=3.0)
    parser.add_argument("--max-duration", type=float, default=4.0)
    parser.add_argument("--min-duration", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    args = parser.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    codec = CanineCodec(model_name=args.model_name, bandwidth=args.bandwidth, device=device)

    df = pd.read_csv(args.manifest, low_memory=False)
    for split in ("train", "val"):
        split_df = df[df["split"] == split].reset_index(drop=True)
        limit = args.max_train if split == "train" else args.max_val
        if limit is not None and len(split_df) > limit:
            split_df = split_df.sample(n=limit, random_state=42).reset_index(drop=True)
        if split_df.empty:
            continue
        recs = extract_split_tokens(
            split_df,
            codec=codec,
            max_duration_sec=args.max_duration,
            min_duration_sec=args.min_duration,
            batch_size=args.batch_size,
        )
        save_path = out / f"tts_tokens_{split}.pt"
        torch.save(recs, save_path)
        print(f"[done] Saved {len(recs)} {split} token sequences -> {save_path}")


if __name__ == "__main__":
    main()
