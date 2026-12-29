"""PyTorch Dataset, collator, balanced sampler, and class-weight helpers for Canine STT."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler, WeightedRandomSampler

from canine_lang.audio_utils import get_audio_duration, load_audio
from canine_lang.constants import HEAD_TO_ID, parse_edbu_sequence


class CanineSTTDataset(Dataset):
    """Multi-task dataset yielding 16 kHz waveforms and sparse labels (-100 when missing)."""

    def __init__(
        self,
        df: pd.DataFrame,
        target_sr: int = 16000,
        max_duration_sec: float = 6.0,
        is_train: bool = True,
        seed: int = 42,
        mask_edbu_on_crop: bool = True,
        edbu_field: str = "edbu_collapsed",
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.target_sr = int(target_sr)
        self.max_duration_sec = float(max_duration_sec)
        self.is_train = bool(is_train)
        self.seed = int(seed)
        self.mask_edbu_on_crop = bool(mask_edbu_on_crop)
        self.edbu_field = str(edbu_field)

    def __len__(self) -> int:
        return len(self.df)

    def _augment(self, wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # Random gain
        if rng.random() < 0.7:
            gain = float(rng.uniform(0.7, 1.3))
            wav = wav * gain
        # Mild Gaussian noise
        if rng.random() < 0.5:
            noise_std = float(rng.uniform(0.001, 0.015))
            wav = wav + rng.normal(0.0, noise_std, size=wav.shape).astype(np.float32)
        # Small time shift (up to 100 ms)
        if rng.random() < 0.5 and wav.shape[0] > 1600:
            max_shift = min(int(0.1 * self.target_sr), wav.shape[0] // 8)
            shift = int(rng.integers(-max_shift, max_shift + 1))
            if shift != 0:
                wav = np.roll(wav, shift)
        return np.clip(wav, -1.0, 1.0).astype(np.float32, copy=False)

    def _label_id(self, head: str, val: object) -> int:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return -100
        key = str(val).strip()
        if not key or key.lower() in {"nan", "none"}:
            return -100
        return HEAD_TO_ID[head].get(key, -100)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        rng = np.random.default_rng() if self.is_train else np.random.default_rng(self.seed + idx)
        raw_dur_val = row.get("duration_sec")
        orig_dur = float(raw_dur_val) if raw_dur_val is not None and not pd.isna(raw_dur_val) else 0.0
        if orig_dur <= 0.0:
            orig_dur = get_audio_duration(row["audio_path"])

        was_cropped = bool(
            self.max_duration_sec > 0.0 and orig_dur > (self.max_duration_sec + 0.05)
        )
        wav = load_audio(
            row["audio_path"],
            target_sr=self.target_sr,
            max_duration_sec=self.max_duration_sec,
            random_crop=self.is_train,
            rng=rng,
            normalize=False,
        )
        if self.is_train:
            wav = self._augment(wav, rng)

        # Guarantee minimum length for WavLM CNN encoder (>= 400 samples)
        if wav.shape[0] < 640:
            wav = np.pad(wav, (0, 640 - wav.shape[0]))

        if was_cropped and self.mask_edbu_on_crop:
            edbu_ids: List[int] = []
        else:
            edbu_ids = parse_edbu_sequence(row.get(self.edbu_field))

        gran_raw = row.get("catvd_granularity")
        granularity = "" if gran_raw is None or pd.isna(gran_raw) else str(gran_raw).strip()

        item: Dict[str, object] = {
            "sample_id": str(row.get("sample_id", idx)),
            "dataset": str(row.get("dataset", "unknown")),
            "granularity": granularity,
            "was_cropped": was_cropped,
            "waveform": torch.from_numpy(wav),
            "waveform_len": int(wav.shape[0]),
            "edbu_ids": edbu_ids,
        }
        for head in HEAD_TO_ID:
            item[head] = self._label_id(head, row.get(head))
        return item


def collate_stt_batch(batch: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Pad variable-length waveforms and pack CTC targets safely."""
    bsz = len(batch)
    lengths = torch.tensor([int(b["waveform_len"]) for b in batch], dtype=torch.long)
    max_len = int(lengths.max().item())

    waveforms = torch.zeros((bsz, max_len), dtype=torch.float32)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        wav = b["waveform"]
        assert isinstance(wav, torch.Tensor)
        n = wav.shape[0]
        waveforms[i, :n] = wav
        attention_mask[i, :n] = 1

    edbu_lists: List[List[int]] = [list(b["edbu_ids"]) for b in batch]  # type: ignore[arg-type]
    edbu_lengths = torch.tensor([len(x) for x in edbu_lists], dtype=torch.long)
    flat_edbu = [tok for seq in edbu_lists for tok in seq]
    edbu_targets = (
        torch.tensor(flat_edbu, dtype=torch.long)
        if flat_edbu
        else torch.empty(0, dtype=torch.long)
    )

    out: Dict[str, object] = {
        "sample_ids": [str(b["sample_id"]) for b in batch],
        "datasets": [str(b["dataset"]) for b in batch],
        "granularities": [str(b.get("granularity", "")) for b in batch],
        "waveforms": waveforms,
        "attention_mask": attention_mask,
        "waveform_lengths": lengths,
        "edbu_targets": edbu_targets,
        "edbu_lengths": edbu_lengths,
        "edbu_lists": edbu_lists,
    }
    for head in HEAD_TO_ID:
        out[head] = torch.tensor([int(b[head]) for b in batch], dtype=torch.long)
    return out


def build_balanced_sampler(
    df: pd.DataFrame,
    temperature: float = 0.5,
    num_samples: Optional[int] = None,
) -> Optional[WeightedRandomSampler]:
    """Temperature-scaled WeightedRandomSampler balancing datasets (CATVD, BpAE, Emotion)."""
    if df.empty or "dataset" not in df.columns:
        return None
    counts = df["dataset"].value_counts()
    if len(counts) <= 1 and (num_samples is None or num_samples >= len(df)):
        return None
    # Probability proportional to count^temperature
    ds_weights = {ds: (float(cnt) ** float(temperature)) / float(cnt) for ds, cnt in counts.items()}
    sample_weights = [ds_weights[str(ds)] for ds in df["dataset"]]
    target_n = min(len(df), int(num_samples)) if num_samples is not None and num_samples > 0 else len(df)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=target_n,
        replacement=True,
    )


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Groups sampled indices of similar duration into batches to eliminate padding waste.

    Preserves balanced sampling by drawing `indices` from an optional base sampler
    (e.g. `WeightedRandomSampler`) each epoch, sorting within mega-batches, forming
    mini-batches, and shuffling mini-batch order.
    """

    def __init__(
        self,
        durations: Sequence[float],
        batch_size: int,
        base_sampler: Optional[Sampler[int]] = None,
        mega_batch_mult: int = 24,
        seed: int = 42,
    ) -> None:
        self.durations = np.asarray(durations, dtype=np.float32)
        self.batch_size = max(1, int(batch_size))
        self.base_sampler = base_sampler
        self.mega_batch_size = max(self.batch_size, self.batch_size * int(mega_batch_mult))
        self.seed = int(seed)
        self._epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        if self.base_sampler is not None:
            indices = list(iter(self.base_sampler))
        else:
            indices = rng.permutation(len(self.durations)).tolist()

        batches: List[List[int]] = []
        for start in range(0, len(indices), self.mega_batch_size):
            chunk = indices[start : start + self.mega_batch_size]
            chunk.sort(key=lambda idx: float(self.durations[idx]) if 0 <= idx < len(self.durations) else 0.0)
            for b_start in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        total = len(self.base_sampler) if self.base_sampler is not None else len(self.durations)
        return (total + self.batch_size - 1) // self.batch_size


def compute_class_weights(
    df: pd.DataFrame,
    col: str,
    labels: Sequence[str],
    max_weight: float = 5.0,
    power: float = 0.5,
) -> Optional[torch.Tensor]:
    """Inverse-power class weights tensor clipped to [0.25, max_weight]."""
    if df.empty or col not in df.columns:
        return None
    counts = df[col].dropna().astype(str).value_counts().to_dict()
    if not counts:
        return None
    raw = []
    total = float(sum(counts.values()))
    n_cls = float(len(labels))
    for lbl in labels:
        c = float(counts.get(lbl, 0))
        if c <= 0:
            raw.append(1.0)
        else:
            raw.append((total / (n_cls * c)) ** float(power))
    weights = np.clip(np.array(raw, dtype=np.float32), 0.25, float(max_weight))
    weights = weights / max(float(weights.mean()), 1e-6)
    return torch.from_numpy(weights)
