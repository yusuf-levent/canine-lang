"""Training loop for Multi-Task Canine STT with AMP, Drive-safe atomic checkpoints, and auto-resume."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from canine_lang.config import STTConfig, get_stt_config
from canine_lang.constants import HEAD_LABELS, HEAD_NUM_CLASSES
from canine_lang.data.dataset import (
    CanineSTTDataset,
    build_balanced_sampler,
    collate_stt_batch,
    compute_class_weights,
)
from canine_lang.models.stt_model import CanineSTTModel, compute_uer, decode_ctc_greedy


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj: object, target_path: Path) -> None:
    """Save checkpoint safely so interrupted Colab Drive writes never corrupt latest.pt."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


def _get_amp_dtype(precision: str, device: torch.device) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if precision == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if precision in ("bf16", "fp16"):
        return torch.float16
    return None


class ModelEMA:
    """Lightweight Exponential Moving Average tracker for smoother generalization."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().float().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def apply_to(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        backup: Dict[str, torch.Tensor] = {}
        state = model.state_dict()
        for k, s in self.shadow.items():
            backup[k] = state[k].detach().clone()
            state[k].copy_(s.to(dtype=state[k].dtype, device=state[k].device))
        return backup

    def restore(self, model: torch.nn.Module, backup: Dict[str, torch.Tensor]) -> None:
        state = model.state_dict()
        for k, b in backup.items():
            state[k].copy_(b)


@torch.no_grad()
def evaluate_stt(
    model: CanineSTTModel,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    model.eval()
    preds: Dict[str, List[int]] = {h: [] for h in HEAD_NUM_CLASSES}
    trues: Dict[str, List[int]] = {h: [] for h in HEAD_NUM_CLASSES}
    edbu_preds: List[List[int]] = []
    edbu_refs: List[List[int]] = []

    for batch in loader:
        wavs = batch["waveforms"].to(device)
        mask = batch["attention_mask"].to(device)
        lens = batch["waveform_lengths"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(wavs, attention_mask=mask, waveform_lengths=lens)

        for head in HEAD_NUM_CLASSES:
            tgt = batch[head].numpy()
            pred = torch.argmax(outputs[head], dim=-1).cpu().numpy()
            valid = tgt != -100
            if valid.any():
                trues[head].extend(tgt[valid].tolist())
                preds[head].extend(pred[valid].tolist())

        batch_decoded = decode_ctc_greedy(outputs["edbu_logits"], outputs["frame_lengths"])
        for p_seq, r_seq in zip(batch_decoded, batch["edbu_lists"]):
            if len(r_seq) > 0:
                edbu_preds.append(p_seq)
                edbu_refs.append(r_seq)

    metrics: Dict[str, float] = {}
    f1_scores: List[float] = []
    for head in HEAD_NUM_CLASSES:
        if trues[head]:
            f1 = float(f1_score(trues[head], preds[head], average="macro", zero_division=0))
            acc = float(np.mean(np.array(trues[head]) == np.array(preds[head])))
            metrics[f"{head}_macro_f1"] = round(f1, 4)
            metrics[f"{head}_acc"] = round(acc, 4)
            f1_scores.append(f1)

    uer = compute_uer(edbu_preds, edbu_refs) if edbu_refs else 1.0
    metrics["edbu_uer"] = round(uer, 4)
    mean_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    metrics["mean_macro_f1"] = round(mean_f1, 4)
    # Composite selection metric: higher is better
    edbu_bonus = max(0.0, 1.0 - min(uer, 1.0))
    metrics["composite_score"] = round(0.75 * mean_f1 + 0.25 * edbu_bonus, 4)
    return metrics


def train_stt(
    manifest_path: str | Path,
    out_dir: str | Path,
    cfg: STTConfig,
    resume: bool = False,
) -> Dict[str, object]:
    seed_everything(cfg.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.profile != "smoke" else "cpu")
    amp_dtype = _get_amp_dtype(cfg.precision, device)

    df = pd.read_csv(manifest_path, low_memory=False)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if val_df.empty:
        val_df = train_df.iloc[: min(len(train_df), 32)].copy()

    train_ds = CanineSTTDataset(train_df, max_duration_sec=cfg.max_duration_sec, is_train=True, seed=cfg.seed)
    val_ds = CanineSTTDataset(val_df, max_duration_sec=cfg.max_duration_sec, is_train=False, seed=cfg.seed)

    sampler = build_balanced_sampler(
        train_df,
        temperature=cfg.sampler_temperature,
        num_samples=cfg.max_epoch_samples,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_stt_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_stt_batch,
    )

    class_weights = {
        head: compute_class_weights(train_df, head, labels) for head, labels in HEAD_LABELS.items()
    }

    model = CanineSTTModel(
        backbone_name=cfg.backbone_name,
        backbone_type=cfg.backbone_type,
        hidden_size=cfg.hidden_size,
        neck_dim=cfg.neck_dim,
        neck_layers=cfg.neck_layers,
        neck_heads=cfg.neck_heads,
        dropout=cfg.dropout,
        unfreeze_top_k_layers=cfg.unfreeze_top_k_layers,
        gradient_checkpointing=cfg.gradient_checkpointing,
        label_smoothing=cfg.label_smoothing,
        blank_penalty=cfg.blank_penalty,
    ).to(device)
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay > 0.0 else None

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": cfg.backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.head_lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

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
    best_score = -1.0
    latest_path = out / "latest.pt"
    best_path = out / "best.pt"
    history_path = out / "history.jsonl"

    resume_path = latest_path if latest_path.exists() else (best_path if best_path.exists() else None)
    if resume and resume_path is not None:
        print(f"[resume] Loading checkpoint from {resume_path}", flush=True)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"[resume] Resuming from epoch {start_epoch}, best_score={best_score:.4f}", flush=True)

    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    last_metrics: Dict[str, float] = {}
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"STT Epoch {epoch}/{cfg.epochs}", leave=False)
        for step_idx, batch in enumerate(pbar, start=1):
            wavs = batch["waveforms"].to(device)
            mask = batch["attention_mask"].to(device)
            lens = batch["waveform_lengths"].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(wavs, attention_mask=mask, waveform_lengths=lens)
                loss, loss_dict = model.compute_loss(
                    outputs,
                    batch,
                    head_weights=cfg.head_loss_weights,
                    class_weights=class_weights,
                )
                scaled_loss = loss / max(1, cfg.grad_accum)

            if not scaled_loss.requires_grad or not torch.isfinite(scaled_loss):
                continue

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
                if ema is not None:
                    ema.update(model)

            running_loss += float(loss.detach().item())
            n_batches += 1
            pbar.set_postfix(loss=f"{loss_dict['loss_total']:.3f}")
            if step_idx % 200 == 0 or step_idx == len(train_loader):
                avg_l = running_loss / max(1, n_batches)
                print(
                    f"  [STT Ep {epoch}/{cfg.epochs} | batch {step_idx}/{len(train_loader)}] loss={avg_l:.4f}",
                    flush=True,
                )

        val_metrics = evaluate_stt(model, val_loader, device, amp_dtype=amp_dtype)
        used_ema = False
        ema_metrics: Optional[Dict[str, float]] = None
        if ema is not None:
            backup = ema.apply_to(model)
            ema_metrics = evaluate_stt(model, val_loader, device, amp_dtype=amp_dtype)
            if ema_metrics["composite_score"] >= val_metrics["composite_score"]:
                used_ema = True
            else:
                ema.restore(model, backup)
        chosen_metrics = ema_metrics if used_ema and ema_metrics is not None else val_metrics
        train_loss = running_loss / max(1, n_batches)
        record = {"epoch": epoch, "train_loss": round(train_loss, 4), "used_ema": used_ema, **chosen_metrics}
        last_metrics = chosen_metrics

        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"[STT Ep {epoch}/{cfg.epochs}] train_loss={train_loss:.4f} | "
            f"mean_F1={chosen_metrics['mean_macro_f1']:.4f} | edbu_UER={chosen_metrics['edbu_uer']:.4f} | "
            f"score={chosen_metrics['composite_score']:.4f}{' (EMA)' if used_ema else ''}"
        )

        # If we temporarily applied EMA for saving best, ensure latest holds the raw model weights
        raw_state = model.state_dict()
        if ema is not None and used_ema:
            # Save EMA as best if improved, then restore raw for continued training
            if chosen_metrics["composite_score"] > best_score:
                best_score = chosen_metrics["composite_score"]
                atomic_torch_save(
                    {
                        "epoch": epoch,
                        "best_score": best_score,
                        "config": cfg.to_dict(),
                        "metrics": chosen_metrics,
                        "model_state": model.state_dict(),
                    },
                    best_path,
                )
                print(f"  -> New best STT checkpoint saved (EMA, score={best_score:.4f})")
            ema.restore(model, backup)
            raw_state = model.state_dict()
        elif chosen_metrics["composite_score"] > best_score:
            best_score = chosen_metrics["composite_score"]
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_score": best_score,
                    "config": cfg.to_dict(),
                    "metrics": chosen_metrics,
                    "model_state": model.state_dict(),
                },
                best_path,
            )
            print(f"  -> New best STT checkpoint saved (score={best_score:.4f})")

        ckpt_payload = {
            "epoch": epoch,
            "best_score": best_score,
            "config": cfg.to_dict(),
            "metrics": chosen_metrics,
            "model_state": raw_state,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        }
        atomic_torch_save(ckpt_payload, latest_path)

    return {"best_score": best_score, "last_metrics": last_metrics, "best_ckpt": str(best_path)}


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Multi-Task Canine STT model.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument(
        "--profile",
        type=str,
        default="auto",
        choices=["auto", "h100", "a100", "l4", "t4", "cpu", "smoke", "h100_xl", "a100_xl", "l4_xl"],
    )
    parser.add_argument("--backbone-type", type=str, default=None, choices=["wavlm", "dummy"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epoch-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    cfg = get_stt_config(args.profile)
    if args.backbone_type is not None:
        cfg.backbone_type = args.backbone_type
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.max_epoch_samples is not None:
        cfg.max_epoch_samples = args.max_epoch_samples

    train_stt(manifest_path=args.manifest, out_dir=args.out_dir, cfg=cfg, resume=args.resume)


if __name__ == "__main__":
    main()
