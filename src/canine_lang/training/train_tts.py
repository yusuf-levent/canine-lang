"""Training loop for Conditional CanineCodecLM (Delay-Pattern EnCodec TTS with CFG)."""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from canine_lang.audio_utils import save_audio
from canine_lang.config import TTSConfig, get_tts_config
from canine_lang.models.tts_model import (
    CanineCodec,
    CanineCodecLM,
    ConditionVocab,
    NUM_CODEBOOKS,
    PAD_TOKEN,
    apply_delay_pattern,
)
from canine_lang.training.train_stt import atomic_torch_save, seed_everything, _get_amp_dtype


class CanineTokenDataset(Dataset):
    """Dataset wrapping pre-extracted EnCodec token records with CFG conditioning dropout."""

    def __init__(
        self,
        records: Sequence[Dict[str, object]],
        vocab: ConditionVocab,
        max_audio_frames: int = 300,
        cond_drop_prob: float = 0.15,
        full_uncond_prob: float = 0.10,
        is_train: bool = True,
    ) -> None:
        self.records = list(records)
        self.vocab = vocab
        self.max_audio_frames = int(max_audio_frames)
        self.cond_drop_prob = float(cond_drop_prob)
        self.full_uncond_prob = float(full_uncond_prob)
        self.is_train = bool(is_train)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        codes = rec["codes"]
        assert isinstance(codes, torch.Tensor)
        codes = codes[:NUM_CODEBOOKS, : self.max_audio_frames].long()
        delayed = apply_delay_pattern(codes, num_codebooks=NUM_CODEBOOKS)

        cond_ids = self.vocab.encode_condition(
            rec,
            drop_prob=self.cond_drop_prob if self.is_train else 0.0,
            full_uncond_prob=self.full_uncond_prob if self.is_train else 0.0,
        )
        return torch.tensor(cond_ids, dtype=torch.long), delayed


def build_tts_balanced_sampler(
    records: Sequence[Dict[str, object]],
    activity_boost: float = 3.5,
    emotion_boost: float = 3.0,
) -> Optional[WeightedRandomSampler]:
    """Boost BpAE activity & EmotionalCanines records so CATVD doesn't drown out intent/emotion conditioning."""
    if not records:
        return None
    weights: List[float] = []
    for rec in records:
        w = 1.0
        if rec.get("activity"):
            w = max(w, float(activity_boost))
        if rec.get("arousal") or rec.get("valence"):
            w = max(w, float(emotion_boost))
        weights.append(w)
    if len(set(weights)) <= 1:
        return None
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(records),
        replacement=True,
    )


def collate_tts_batch(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    pad_cond_id: int = 0,
    max_seq_len: int = 384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    max_c = max(item[0].shape[0] for item in batch)
    max_a = max(item[1].shape[1] for item in batch)
    if max_c + max_a > max_seq_len:
        max_a = max(8, max_seq_len - max_c)

    cond_t = torch.full((bsz, max_c), pad_cond_id, dtype=torch.long)
    audio_t = torch.full((bsz, NUM_CODEBOOKS, max_a), PAD_TOKEN, dtype=torch.long)
    for i, (c, a) in enumerate(batch):
        cond_t[i, : c.shape[0]] = c
        alen = min(a.shape[1], max_a)
        audio_t[i, :, :alen] = a[:, :alen]
    return cond_t, audio_t


@torch.no_grad()
def evaluate_tts(
    model: CanineCodecLM,
    loader: DataLoader,
    device: torch.device,
    codebook_weights: Sequence[float],
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    n_batches = 0
    cb_correct = [0] * NUM_CODEBOOKS
    cb_total = [0] * NUM_CODEBOOKS

    for cond_ids, delayed in loader:
        cond_ids = cond_ids.to(device)
        delayed = delayed.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, _ = model.compute_loss(cond_ids, delayed, codebook_weights=codebook_weights)
            logits = model(cond_ids, delayed[:, :, :-1])
        loss_sum += float(loss.item())
        n_batches += 1

        targets = delayed[:, :, 1:]
        for k in range(NUM_CODEBOOKS):
            mask = targets[:, k, :] != PAD_TOKEN
            if mask.any():
                pred = torch.argmax(logits[:, k, :, :], dim=-1)
                cb_correct[k] += int((pred[mask] == targets[:, k, :][mask]).sum().item())
                cb_total[k] += int(mask.sum().item())

    metrics: Dict[str, float] = {"val_loss": round(loss_sum / max(1, n_batches), 4)}
    for k in range(NUM_CODEBOOKS):
        metrics[f"val_acc_cb{k}"] = round(cb_correct[k] / max(1, cb_total[k]), 4)
    return metrics


def train_tts(
    tokens_dir: str | Path,
    out_dir: str | Path,
    cfg: TTSConfig,
    resume: bool = False,
) -> Dict[str, object]:
    seed_everything(cfg.seed)
    tdir = Path(tokens_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.profile != "smoke" else "cpu")
    amp_dtype = _get_amp_dtype(cfg.precision, device)

    train_records = torch.load(tdir / "tts_tokens_train.pt", weights_only=False)
    val_path = tdir / "tts_tokens_val.pt"
    if val_path.exists():
        val_records = torch.load(val_path, weights_only=False)
    else:
        val_records = train_records[: min(len(train_records), 32)]

    vocab = ConditionVocab()
    train_ds = CanineTokenDataset(
        train_records,
        vocab=vocab,
        max_audio_frames=cfg.max_audio_frames,
        cond_drop_prob=cfg.cond_drop_prob,
        full_uncond_prob=cfg.full_uncond_prob,
        is_train=True,
    )
    val_ds = CanineTokenDataset(
        val_records,
        vocab=vocab,
        max_audio_frames=cfg.max_audio_frames,
        is_train=False,
    )

    collate_fn = partial(collate_tts_batch, pad_cond_id=vocab.pad_id, max_seq_len=cfg.max_seq_len)
    sampler = build_tts_balanced_sampler(train_records) if cfg.balance_conditions else None
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    model = CanineCodecLM(
        cond_vocab_size=vocab.size,
        num_codebooks=cfg.num_codebooks,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        ffn_mult=cfg.ffn_mult,
        dropout=cfg.dropout,
        max_seq_len=cfg.max_seq_len,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, cfg.grad_accum)))
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_val_loss = float("inf")
    latest_path = out / "latest.pt"
    best_path = out / "best.pt"
    history_path = out / "history.jsonl"

    if resume and latest_path.exists():
        print(f"[resume] Loading TTS checkpoint from {latest_path}")
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    last_metrics: Dict[str, float] = {}
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"TTS Epoch {epoch}/{cfg.epochs}", leave=False)
        for step_idx, (cond_ids, delayed) in enumerate(pbar, start=1):
            cond_ids = cond_ids.to(device)
            delayed = delayed.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, loss_dict = model.compute_loss(cond_ids, delayed, codebook_weights=cfg.codebook_weights)
                scaled_loss = loss / max(1, cfg.grad_accum)

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if step_idx % cfg.grad_accum == 0 or step_idx == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(loss.detach().item())
            n_batches += 1
            pbar.set_postfix(loss=f"{loss_dict['loss_total']:.3f}")

        val_metrics = evaluate_tts(model, val_loader, device, cfg.codebook_weights, amp_dtype=amp_dtype)
        train_loss = loss_sum / max(1, n_batches)
        record = {"epoch": epoch, "train_loss": round(train_loss, 4), **val_metrics}
        last_metrics = val_metrics

        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"[TTS Ep {epoch}/{cfg.epochs}] train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | cb0_acc={val_metrics['val_acc_cb0']:.4f}"
        )

        atomic_torch_save(
            {
                "epoch": epoch,
                "best_val_loss": min(best_val_loss, val_metrics["val_loss"]),
                "config": cfg.to_dict(),
                "metrics": val_metrics,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
            },
            latest_path,
        )
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_val_loss": best_val_loss,
                    "config": cfg.to_dict(),
                    "metrics": val_metrics,
                    "model_state": model.state_dict(),
                },
                best_path,
            )
            print(f"  -> New best TTS checkpoint saved (val_loss={best_val_loss:.4f})")

        # Optional periodic audio preview on Colab GPUs
        if cfg.sample_every_epochs > 0 and epoch % cfg.sample_every_epochs == 0 and device.type == "cuda":
            try:
                codec = CanineCodec(model_name=cfg.encodec_model_name, bandwidth=cfg.bandwidth, device=str(device))
                sample_meta = {"breed": "husky", "activity": "playing with human", "arousal": "high", "valence": "positive"}
                c_ids = torch.tensor(vocab.encode_condition(sample_meta), dtype=torch.long, device=device)
                u_ids = torch.tensor(vocab.unconditional_ids(), dtype=torch.long, device=device)
                gen_codes = model.generate(
                    c_ids,
                    u_ids,
                    max_new_tokens=150,
                    min_new_tokens=cfg.min_new_tokens,
                    cfg_scale=2.0,
                    repetition_penalty=cfg.repetition_penalty,
                )
                wav = codec.decode_codes(gen_codes)
                save_audio(out / "samples" / f"epoch_{epoch:02d}_husky_play.wav", wav, sr=24000)
            except Exception as exc:
                print(f"[warn] Periodic sample synthesis skipped: {exc}")

    return {"best_val_loss": best_val_loss, "last_metrics": last_metrics, "best_ckpt": str(best_path)}


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Conditional CanineCodecLM (TTS).")
    parser.add_argument("--tokens-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument(
        "--profile",
        type=str,
        default="auto",
        choices=["auto", "h100", "a100", "l4", "t4", "cpu", "smoke", "h100_xl", "a100_xl", "l4_xl"],
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    cfg = get_tts_config(args.profile)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    train_tts(tokens_dir=args.tokens_dir, out_dir=args.out_dir, cfg=cfg, resume=args.resume)


if __name__ == "__main__":
    main()
