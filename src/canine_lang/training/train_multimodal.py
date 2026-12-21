"""Training loop for Tri-Modal CanineMultimodalModel (Audio + RGB Video + 3D Dog Skeleton)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from canine_lang.config import MultimodalConfig, get_multimodal_config
from canine_lang.models.multimodal_model import CanineMultimodalModel
from canine_lang.training.train_stt import _get_amp_dtype, atomic_torch_save, seed_everything


class TriModalFeatureDataset(Dataset):
    """Dataset over pre-extracted InterPet4D feature windows with Modality Dropout."""

    def __init__(
        self,
        records: Sequence[Dict[str, object]],
        motion_drop_prob: float = 0.35,
        vision_drop_prob: float = 0.20,
        is_train: bool = True,
    ) -> None:
        self.records = list(records)
        self.motion_drop_prob = float(motion_drop_prob)
        self.vision_drop_prob = float(vision_drop_prob)
        self.is_train = bool(is_train)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        audio = rec["audio_feats"].float()  # type: ignore[union-attr]
        vision = rec["vision_feats"].float()  # type: ignore[union-attr]
        motion = rec["motion_feats"].float()  # type: ignore[union-attr]
        has_v = bool(rec.get("has_vision", False))
        has_m = bool(rec.get("has_motion", False))
        has_d = bool(rec.get("has_dynamics", False))

        if self.is_train:
            if has_m and random.random() < self.motion_drop_prob:
                has_m = False
            if has_v and random.random() < self.vision_drop_prob:
                has_v = False

        if not has_v:
            vision = torch.zeros_like(vision)
        if not has_m:
            motion = torch.zeros_like(motion)

        return {
            "audio_feats": audio,
            "vision_feats": vision,
            "motion_feats": motion,
            "has_vision": torch.tensor(1.0 if has_v else 0.0, dtype=torch.float32),
            "has_motion": torch.tensor(1.0 if has_m else 0.0, dtype=torch.float32),
            "has_dynamics": torch.tensor(1.0 if has_d else 0.0, dtype=torch.float32),
            "dynamics_targets": rec["dynamics_targets"].float(),  # type: ignore[union-attr]
            "behavior_targets": rec["behavior_targets"].float(),  # type: ignore[union-attr]
        }


def load_multimodal_from_checkpoint(
    ckpt_path: str | Path,
    device: str = "cpu",
) -> tuple[CanineMultimodalModel, Dict[str, object]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = CanineMultimodalModel(
        audio_dim=int(cfg.get("audio_dim", 768)),
        vision_dim=int(cfg.get("vision_dim", 512)),
        motion_dim=int(cfg.get("motion_dim", 213)),
        d_model=int(cfg.get("d_model", 256)),
        n_layers=int(cfg.get("n_layers", 2)),
        n_heads=int(cfg.get("n_heads", 8)),
        dropout=float(cfg.get("dropout", 0.15)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, cfg


@torch.no_grad()
def evaluate_multimodal(
    model: CanineMultimodalModel,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, float]:
    model.eval()
    y_true: List[np.ndarray] = []
    y_pred_full: List[np.ndarray] = []
    y_pred_phone: List[np.ndarray] = []
    av_aligns: List[float] = []
    dyn_abs_err: List[float] = []

    for batch in loader:
        a = batch["audio_feats"].to(device)
        v = batch["vision_feats"].to(device)
        m = batch["motion_feats"].to(device)
        hv = batch["has_vision"].to(device)
        hm = batch["has_motion"].to(device)
        hd = batch["has_dynamics"].to(device)
        bt = batch["behavior_targets"].numpy()
        dt = batch["dynamics_targets"].to(device)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out_full = model(a, vision_feats=v, motion_feats=m, has_vision=hv, has_motion=hm)
            # Simulate real phone-video inference: Audio + RGB Vision only (no 3D skeleton)
            out_phone = model(a, vision_feats=v, motion_feats=None, has_vision=hv, has_motion=None)

        pf = (torch.sigmoid(out_full["behavior_logits"].float()).cpu().numpy() >= 0.4).astype(int)
        pp = (torch.sigmoid(out_phone["behavior_logits"].float()).cpu().numpy() >= 0.4).astype(int)
        y_true.append(bt.astype(int))
        y_pred_full.append(pf)
        y_pred_phone.append(pp)

        hv_bool = hv.bool()
        if hv_bool.any():
            align = (out_full["z_audio"][hv_bool] * out_full["z_vision"][hv_bool]).sum(dim=-1)
            av_aligns.extend(align.float().cpu().tolist())

        hd_bool = hd.bool()
        if hd_bool.any():
            err = (out_full["dynamics_pred"][hd_bool].float() - dt[hd_bool].float()).abs().mean(dim=-1)
            dyn_abs_err.extend(err.cpu().tolist())

    yt = np.concatenate(y_true, axis=0)
    yp_f = np.concatenate(y_pred_full, axis=0)
    yp_p = np.concatenate(y_pred_phone, axis=0)

    has_lbl = yt.sum(axis=1) > 0
    f1_full = float(f1_score(yt[has_lbl], yp_f[has_lbl], average="micro", zero_division=0)) if has_lbl.any() else 0.0
    f1_phone = float(f1_score(yt[has_lbl], yp_p[has_lbl], average="micro", zero_division=0)) if has_lbl.any() else 0.0
    av_align = float(np.mean(av_aligns)) if av_aligns else 0.0
    dyn_mae = float(np.mean(dyn_abs_err)) if dyn_abs_err else 0.0
    composite = 0.5 * f1_full + 0.35 * f1_phone + 0.15 * max(0.0, av_align)

    return {
        "val_behavior_f1": round(f1_full, 4),
        "val_phone_behavior_f1": round(f1_phone, 4),
        "val_av_alignment": round(av_align, 4),
        "val_dynamics_mae": round(dyn_mae, 4),
        "composite_score": round(composite, 4),
    }


def train_multimodal(
    features_dir: str | Path,
    out_dir: str | Path,
    cfg: MultimodalConfig,
    resume: bool = False,
) -> Dict[str, object]:
    seed_everything(cfg.seed)
    fdir = Path(features_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.profile != "smoke" else "cpu")
    amp_dtype = _get_amp_dtype(cfg.precision, device)

    train_recs = torch.load(fdir / "mm_features_train.pt", weights_only=False)
    val_path = fdir / "mm_features_val.pt"
    val_recs = torch.load(val_path, weights_only=False) if val_path.exists() else train_recs[: min(len(train_recs), 16)]

    train_ds = TriModalFeatureDataset(
        train_recs,
        motion_drop_prob=cfg.motion_drop_prob,
        vision_drop_prob=cfg.vision_drop_prob,
        is_train=True,
    )
    val_ds = TriModalFeatureDataset(val_recs, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    # Auto-detect feature dimensions from pre-extracted cache so WavLM-Large (1024) + SigLIP (768) match automatically
    if train_recs:
        cfg.audio_dim = int(train_recs[0]["audio_feats"].shape[-1])  # type: ignore[union-attr]
        cfg.vision_dim = int(train_recs[0]["vision_feats"].shape[-1])  # type: ignore[union-attr]
        cfg.motion_dim = int(train_recs[0]["motion_feats"].shape[-1])  # type: ignore[union-attr]

    # Compute per-behavior pos_weight to eliminate InterPet4D sit/lie_down prior bias
    pos_weight: Optional[torch.Tensor] = None
    if train_recs:
        beh_mat = torch.stack([r["behavior_targets"].float() for r in train_recs], dim=0)  # type: ignore[union-attr]
        has_any = beh_mat.sum(dim=-1) > 0
        if has_any.any():
            bm = beh_mat[has_any]
            pos = bm.sum(dim=0)
            neg = bm.shape[0] - pos
            pw = (neg / pos.clamp_min(1.0)).clamp(min=0.5, max=float(cfg.pos_weight_cap))
            pos_weight = pw.to(device)
            print(f"[mm] Using balanced pos_weight (min={float(pw.min()):.2f}, max={float(pw.max()):.2f})")

    model = CanineMultimodalModel(
        audio_dim=cfg.audio_dim,
        vision_dim=cfg.vision_dim,
        motion_dim=cfg.motion_dim,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = max(1, len(train_loader) * cfg.epochs)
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

    if resume and latest_path.exists():
        print(f"[resume] Loading Multimodal checkpoint from {latest_path}")
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))

    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    last_metrics: Dict[str, float] = {}
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc=f"MM Epoch {epoch}/{cfg.epochs}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            a = batch["audio_feats"].to(device)
            v = batch["vision_feats"].to(device)
            m = batch["motion_feats"].to(device)
            hv = batch["has_vision"].to(device)
            hm = batch["has_motion"].to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(a, vision_feats=v, motion_feats=m, has_vision=hv, has_motion=hm)
                loss, _ = model.compute_loss(outputs, batch, pos_weight=pos_weight)

            if not loss.requires_grad or not torch.isfinite(loss):
                continue

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
            scheduler.step()

            loss_sum += float(loss.detach().item())
            n_batches += 1

        val_metrics = evaluate_multimodal(model, val_loader, device, amp_dtype=amp_dtype)
        train_loss = loss_sum / max(1, n_batches)
        record = {"epoch": epoch, "train_loss": round(train_loss, 4), **val_metrics}
        last_metrics = val_metrics

        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"[MM Ep {epoch}/{cfg.epochs}] train_loss={train_loss:.4f} | "
            f"F1_full={val_metrics['val_behavior_f1']:.4f} | F1_phone={val_metrics['val_phone_behavior_f1']:.4f} | "
            f"AV_align={val_metrics['val_av_alignment']:.3f} | score={val_metrics['composite_score']:.4f}"
        )

        atomic_torch_save(
            {
                "epoch": epoch,
                "best_score": max(best_score, val_metrics["composite_score"]),
                "config": cfg.to_dict(),
                "metrics": val_metrics,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
            },
            latest_path,
        )
        if val_metrics["composite_score"] > best_score:
            best_score = val_metrics["composite_score"]
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "best_score": best_score,
                    "config": cfg.to_dict(),
                    "metrics": val_metrics,
                    "model_state": model.state_dict(),
                },
                best_path,
            )
            print(f"  -> New best Multimodal checkpoint saved (score={best_score:.4f})")

    return {"best_score": best_score, "last_metrics": last_metrics, "best_ckpt": str(best_path)}


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Tri-Modal CanineMultimodalModel.")
    parser.add_argument("--features-dir", type=str, required=True)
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

    cfg = get_multimodal_config(args.profile)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    train_multimodal(features_dir=args.features_dir, out_dir=args.out_dir, cfg=cfg, resume=args.resume)


if __name__ == "__main__":
    main()
