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
from canine_lang.constants import CTC_BLANK_ID, HEAD_LABELS, HEAD_NUM_CLASSES
from canine_lang.data.dataset import (
    CanineSTTDataset,
    LengthBucketBatchSampler,
    build_balanced_sampler,
    collate_stt_batch,
    compute_class_weights,
)
from canine_lang.models.stt_model import (
    CanineSTTModel,
    compute_uer,
    decode_ctc_beam,
    decode_ctc_greedy,
)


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
    decode_mode: str = "greedy",
    beam_width: int = 10,
    blank_penalty: Optional[float] = None,
    return_predictions: bool = False,
) -> Dict[str, object]:
    model.eval()
    active_heads = list(getattr(model, "active_heads", HEAD_NUM_CLASSES.keys()))
    enable_edbu = bool(getattr(model, "enable_edbu_ctc", True))
    bp = float(getattr(model, "blank_penalty", 0.0)) if blank_penalty is None else float(blank_penalty)

    preds: Dict[str, List[int]] = {h: [] for h in HEAD_NUM_CLASSES}
    trues: Dict[str, List[int]] = {h: [] for h in HEAD_NUM_CLASSES}
    edbu_preds: List[List[int]] = []
    edbu_refs: List[List[int]] = []
    pred_records: List[Dict[str, object]] = []
    total_ctc_frames = 0
    blank_ctc_frames = 0

    for batch in loader:
        wavs = batch["waveforms"].to(device)
        mask = batch["attention_mask"].to(device)
        lens = batch["waveform_lengths"].to(device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(wavs, attention_mask=mask, waveform_lengths=lens)

        batch_head_preds: Dict[str, np.ndarray] = {}
        for head in active_heads:
            tgt = batch[head].numpy()
            pred = torch.argmax(outputs[head], dim=-1).cpu().numpy()
            batch_head_preds[head] = pred
            valid = tgt != -100
            if valid.any():
                trues[head].extend(tgt[valid].tolist())
                preds[head].extend(pred[valid].tolist())

        batch_decoded: List[List[int]] = []
        if enable_edbu:
            if decode_mode == "beam":
                batch_decoded = decode_ctc_beam(
                    outputs["edbu_logits"],
                    outputs["frame_lengths"],
                    beam_width=beam_width,
                    blank_penalty=bp,
                )
            else:
                batch_decoded = decode_ctc_greedy(
                    outputs["edbu_logits"],
                    outputs["frame_lengths"],
                    blank_penalty=bp,
                )
            for p_seq, r_seq, row_logits, flen in zip(
                batch_decoded,
                batch["edbu_lists"],
                outputs["edbu_logits"].detach(),
                outputs["frame_lengths"].detach().cpu().tolist(),
            ):
                if len(r_seq) > 0:
                    edbu_preds.append(p_seq)
                    edbu_refs.append(r_seq)
                    raw_top = torch.argmax(row_logits[: int(flen)], dim=-1)
                    total_ctc_frames += int(raw_top.numel())
                    blank_ctc_frames += int((raw_top == CTC_BLANK_ID).sum().item())

        if return_predictions:
            sids = batch.get("sample_ids", [])
            dss = batch.get("datasets", [])
            grans = batch.get("granularities", [""] * len(sids))
            for i in range(len(sids)):
                rec: Dict[str, object] = {
                    "sample_id": str(sids[i]),
                    "dataset": str(dss[i]) if i < len(dss) else "",
                    "granularity": str(grans[i]) if i < len(grans) else "",
                    "true": {},
                    "pred": {},
                }
                for head in active_heads:
                    t_val = int(batch[head][i].item())
                    p_val = int(batch_head_preds[head][i])
                    if t_val != -100:
                        rec["true"][head] = t_val  # type: ignore[index]
                        rec["pred"][head] = p_val  # type: ignore[index]
                if enable_edbu and i < len(batch["edbu_lists"]) and len(batch["edbu_lists"][i]) > 0:
                    rec["edbu_true"] = list(batch["edbu_lists"][i])
                    rec["edbu_pred"] = list(batch_decoded[i])
                pred_records.append(rec)

    metrics: Dict[str, float] = {}
    f1_scores: List[float] = []
    for head in active_heads:
        if trues[head]:
            f1 = float(f1_score(trues[head], preds[head], average="macro", zero_division=0))
            acc = float(np.mean(np.array(trues[head]) == np.array(preds[head])))
            metrics[f"{head}_macro_f1"] = round(f1, 4)
            metrics[f"{head}_acc"] = round(acc, 4)
            f1_scores.append(f1)

    if enable_edbu:
        uer = compute_uer(edbu_preds, edbu_refs) if edbu_refs else 1.0
        metrics["edbu_uer"] = round(uer, 4)
        if total_ctc_frames > 0:
            metrics["edbu_blank_frac"] = round(float(blank_ctc_frames) / float(total_ctc_frames), 4)
    else:
        uer = 1.0
    mean_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0
    metrics["mean_macro_f1"] = round(mean_f1, 4)
    edbu_bonus = max(0.0, 1.0 - min(uer, 1.0))

    # Composite selection metric: adapt cleanly for single-task runs (e.g., edbu-only or cls-only)
    if active_heads and enable_edbu:
        metrics["composite_score"] = round(0.75 * mean_f1 + 0.25 * edbu_bonus, 4)
    elif enable_edbu and not active_heads:
        metrics["composite_score"] = round(edbu_bonus, 4)
    else:
        metrics["composite_score"] = round(mean_f1, 4)

    if return_predictions:
        return {"metrics": metrics, "predictions": pred_records}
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

    # Optional CATVD granularity filter (e.g. barkseq-only ablation)
    if cfg.catvd_granularity_filter in ("barkseq", "barkunit") and "catvd_granularity" in df.columns:
        def _filter_gran(sub: pd.DataFrame) -> pd.DataFrame:
            is_catvd = sub["dataset"] == "catvd"
            keep = (~is_catvd) | (sub["catvd_granularity"].astype(str) == cfg.catvd_granularity_filter)
            return sub[keep].reset_index(drop=True)

        train_df = _filter_gran(train_df)
        if not val_df.empty:
            val_df = _filter_gran(val_df)

    # Optional acoustic quality filter on TRAIN ONLY (val/test stay unfiltered for fair comparison)
    if cfg.use_clean_filter and "is_valid_stt" in train_df.columns:
        valid_mask = train_df["is_valid_stt"].astype(bool)
        if valid_mask.any():
            train_df = train_df[valid_mask].reset_index(drop=True)

    # Single-Task data filtering so baselines train on 100% relevant batches
    active_heads = list(HEAD_NUM_CLASSES.keys()) if cfg.active_heads is None else list(cfg.active_heads)
    is_single_task = (len(active_heads) < len(HEAD_NUM_CLASSES)) or (not cfg.enable_edbu_ctc)
    if is_single_task:
        def _filter_task(sub: pd.DataFrame) -> pd.DataFrame:
            if sub.empty:
                return sub
            mask = pd.Series(False, index=sub.index)
            for h in active_heads:
                if h in sub.columns:
                    mask = mask | sub[h].notna()
            if cfg.enable_edbu_ctc and "edbu_collapsed" in sub.columns:
                mask = mask | (sub["edbu_collapsed"].notna() & (sub["edbu_collapsed"].astype(str).str.strip() != ""))
            filtered = sub[mask].reset_index(drop=True)
            return filtered if not filtered.empty else sub

        train_df = _filter_task(train_df)
        val_df = _filter_task(val_df)

    if val_df.empty:
        val_df = train_df.iloc[: min(len(train_df), 32)].copy()
    elif cfg.max_val_samples is not None and len(val_df) > cfg.max_val_samples:
        # Dataset-stratified deterministic subset for fast per-epoch checkpoint selection.
        # Final evaluation always runs on 100% of val and test.
        if "dataset" in val_df.columns:
            parts: List[pd.DataFrame] = []
            rng_val = random.Random(cfg.seed)
            ds_groups = list(val_df.groupby("dataset", sort=True))
            # Always keep smaller datasets (e.g. BpAE, EmotionalCanines) intact when possible
            total_target = int(cfg.max_val_samples)
            small_quota = max(1, total_target // max(1, len(ds_groups)))
            remaining_budget = total_target
            deferred: List[pd.DataFrame] = []
            for _, gdf in ds_groups:
                if len(gdf) <= small_quota:
                    parts.append(gdf)
                    remaining_budget -= len(gdf)
                else:
                    deferred.append(gdf)
            if deferred:
                per_def = max(1, remaining_budget // len(deferred))
                for gdf in deferred:
                    take = min(len(gdf), per_def)
                    parts.append(gdf.sample(n=take, random_state=rng_val.randint(0, 10**6)))
            val_df = pd.concat(parts, ignore_index=True)
        else:
            val_df = val_df.sample(n=int(cfg.max_val_samples), random_state=cfg.seed).reset_index(drop=True)

    train_ds = CanineSTTDataset(
        train_df,
        max_duration_sec=cfg.max_duration_sec,
        is_train=True,
        seed=cfg.seed,
        mask_edbu_on_crop=cfg.mask_edbu_on_crop,
    )
    val_ds = CanineSTTDataset(
        val_df,
        max_duration_sec=cfg.max_duration_sec,
        is_train=False,
        seed=cfg.seed,
        mask_edbu_on_crop=cfg.mask_edbu_on_crop,
    )

    sampler = build_balanced_sampler(
        train_df,
        temperature=cfg.sampler_temperature,
        num_samples=cfg.max_epoch_samples,
    )
    if cfg.length_bucket and "duration_sec" in train_df.columns and len(train_df) >= cfg.batch_size:
        durations = train_df["duration_sec"].fillna(1.0).astype(float).clip(upper=cfg.max_duration_sec).tolist()
        batch_sampler = LengthBucketBatchSampler(
            durations=durations,
            batch_size=cfg.batch_size,
            base_sampler=sampler,
            seed=cfg.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_stt_batch,
        )
    else:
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
        head: compute_class_weights(
            train_df,
            head,
            labels,
            max_weight=cfg.class_weight_max,
            power=cfg.class_weight_power,
        )
        for head, labels in HEAD_LABELS.items()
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
        ctc_blank_bias_init=cfg.ctc_blank_bias_init,
        spec_augment=cfg.spec_augment,
        active_heads=cfg.active_heads,
        enable_edbu_ctc=cfg.enable_edbu_ctc,
        ctc_upsample_factor=cfg.ctc_upsample_factor,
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
        if ema is not None and "ema_state" in ckpt and ckpt["ema_state"] is not None:
            for k, v in ckpt["ema_state"].items():
                if k in ema.shadow:
                    ema.shadow[k] = v.detach().float().to(device)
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
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prev_scale:
                        scheduler.step()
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

        # Always use fast greedy CTC during per-epoch validation; beam search runs once at post-eval/debug.
        val_metrics = evaluate_stt(
            model,
            val_loader,
            device,
            amp_dtype=amp_dtype,
            decode_mode="greedy",
            beam_width=cfg.ctc_beam_width,
            blank_penalty=cfg.blank_penalty,
        )
        used_ema = False
        ema_metrics: Optional[Dict[str, float]] = None
        if ema is not None:
            backup = ema.apply_to(model)
            ema_metrics = evaluate_stt(
                model,
                val_loader,
                device,
                amp_dtype=amp_dtype,
                decode_mode="greedy",
                beam_width=cfg.ctc_beam_width,
                blank_penalty=cfg.blank_penalty,
            )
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

        uer_str = f"{chosen_metrics['edbu_uer']:.4f}" if "edbu_uer" in chosen_metrics else "n/a"
        bf_str = f" (blank={chosen_metrics['edbu_blank_frac']:.2f})" if "edbu_blank_frac" in chosen_metrics else ""
        print(
            f"[STT Ep {epoch}/{cfg.epochs}] train_loss={train_loss:.4f} | "
            f"mean_F1={chosen_metrics['mean_macro_f1']:.4f} | edbu_UER={uer_str}{bf_str} | "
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
            "ema_state": {k: v.detach().cpu() for k, v in ema.shadow.items()} if ema is not None else None,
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
        choices=[
            "auto",
            "h100",
            "a100",
            "l4",
            "t4",
            "cpu",
            "smoke",
            "h100_xl",
            "a100_xl",
            "l4_xl",
            "v3_a100_wavlm_base",
            "v3_a100_wavlm_large",
            "v3_a100_aves",
            "v3_l4_wavlm_base",
            "v3_t4_wavlm_base",
            "v3_t4_aves",
            "v3_smoke",
        ],
    )
    parser.add_argument("--backbone-type", type=str, default=None, choices=["wavlm", "hf_audio", "aves", "beats", "dummy"])
    parser.add_argument("--backbone-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epoch-samples", type=int, default=None)
    parser.add_argument("--active-heads", type=str, default=None, help="Comma-separated active heads (empty string for edbu-only).")
    parser.add_argument("--no-edbu-ctc", action="store_true")
    parser.add_argument("--catvd-granularity", type=str, default=None, choices=["all", "barkseq", "barkunit"])
    parser.add_argument("--use-clean-filter", action="store_true")
    parser.add_argument("--ctc-decode-mode", type=str, default=None, choices=["greedy", "beam"])
    parser.add_argument("--blank-penalty", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    cfg = get_stt_config(args.profile)
    if args.backbone_type is not None:
        cfg.backbone_type = args.backbone_type
    if args.backbone_name is not None:
        cfg.backbone_name = args.backbone_name
    if args.seed is not None:
        cfg.seed = args.seed
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.max_epoch_samples is not None:
        cfg.max_epoch_samples = args.max_epoch_samples
    if args.active_heads is not None:
        cfg.active_heads = [h.strip() for h in args.active_heads.split(",") if h.strip()]
    if args.no_edbu_ctc:
        cfg.enable_edbu_ctc = False
    if args.catvd_granularity is not None:
        cfg.catvd_granularity_filter = args.catvd_granularity
    if args.use_clean_filter:
        cfg.use_clean_filter = True
    if args.ctc_decode_mode is not None:
        cfg.ctc_decode_mode = args.ctc_decode_mode
    if args.blank_penalty is not None:
        cfg.blank_penalty = args.blank_penalty

    train_stt(manifest_path=args.manifest, out_dir=args.out_dir, cfg=cfg, resume=args.resume)


if __name__ == "__main__":
    main()
