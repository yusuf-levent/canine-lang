"""Tri-Modal Canine Model: Audio + RGB Video (CLIP) + 3D Dog Skeleton (SMAL).

Trained with:
  1. CLIP-style Symmetric Tri-Modal InfoNCE Contrastive Alignment
  2. Multi-Label Behavior Classification (10 InterPet4D behaviors)
  3. Self-Supervised 3D Dynamics Prediction ([root_speed, rotation_energy, vertical_delta])
  4. Modality Dropout so real phone videos (Audio + RGB only, no 3D mocap) work seamlessly!
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
from typing import Dict, List, Mapping, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from canine_lang.constants import INTERACTION_BEHAVIOR_LABELS, format_multimodal_tr

INTERPET_VISUAL_PROMPTS: Dict[str, str] = {
    "sit": "a dog sitting calmly on the floor",
    "paw_shake": "a dog lifting its paw to shake hands or high five with a person",
    "lie_down": "a dog lying down flat resting on the floor",
    "turn_spin": "a dog turning around in a circle or spinning",
    "walk_follow": "a dog walking or following beside a person",
    "stay_wait": "a dog standing still waiting attentively looking at a person",
    "petting_affection": "a person petting, stroking, or cuddling a dog",
    "call_approach": "a dog running or approaching excitedly toward a person",
    "stand_up": "a dog standing upright on all four legs",
    "jump_play": "a dog jumping, bouncing, or playing energetically with a toy or person",
}


class VisionFeatureExtractor:
    """Extract per-frame RGB embeddings via SigLIP / CLIP (or deterministic dummy extractor for tests).

    Supports zero-shot behavior grounding (`zero_shot_behavior_probs`) to eliminate studio
    prior bias on real-world user videos.
    """

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        vision_type: str = "siglip",
        vision_dim: int = 768,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.vision_type = vision_type
        self.vision_dim = int(vision_dim)
        self.device = device
        self.model = None
        self.processor = None
        self._text_embeds: Optional[torch.Tensor] = None
        self._logit_scale: float = 10.0
        self._logit_bias: float = 0.0

        if vision_type == "clip":
            from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

            self.processor = CLIPImageProcessor.from_pretrained(model_name)
            self.model = CLIPVisionModelWithProjection.from_pretrained(model_name).to(device)
            self.model.eval()
            self.vision_dim = int(self.model.config.projection_dim)
        elif vision_type == "siglip":
            from transformers import SiglipModel, SiglipProcessor

            self.processor = SiglipProcessor.from_pretrained(model_name)
            self.model = SiglipModel.from_pretrained(model_name).to(device)
            self.model.eval()
            self.vision_dim = int(self.model.config.vision_config.hidden_size)
            self._precompute_siglip_text_embeds()
        elif vision_type != "dummy":
            raise ValueError(f"Unsupported vision_type: {vision_type}")

    @staticmethod
    def _unwrap_features(out: object) -> torch.Tensor:
        if isinstance(out, torch.Tensor):
            return out
        pooler = getattr(out, "pooler_output", None)
        if pooler is not None:
            return pooler
        last_hidden = getattr(out, "last_hidden_state", None)
        if last_hidden is not None:
            return last_hidden[:, 0]
        return out[0]  # type: ignore[index]

    @torch.no_grad()
    def _precompute_siglip_text_embeds(self) -> None:
        if self.vision_type != "siglip" or self.processor is None or self.model is None:
            return
        prompts = [INTERPET_VISUAL_PROMPTS[lbl] for lbl in INTERACTION_BEHAVIOR_LABELS]
        inputs = self.processor(text=prompts, padding="max_length", return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}
        txt_feats = self._unwrap_features(self.model.get_text_features(**inputs))
        self._text_embeds = F.normalize(txt_feats.float(), dim=-1).cpu()
        self._logit_scale = float(self.model.logit_scale.exp().item())
        self._logit_bias = float(self.model.logit_bias.item())

    def zero_shot_behavior_probs(self, frame_embeds: np.ndarray) -> Optional[Dict[str, float]]:
        """Compute calibrated zero-shot behavior probabilities averaged over video frames."""
        if frame_embeds is None or len(frame_embeds) == 0:
            return None
        if self.vision_type != "siglip" or self._text_embeds is None:
            return None
        img = torch.from_numpy(np.asarray(frame_embeds, dtype=np.float32))
        img = F.normalize(img, dim=-1)
        logits = (img @ self._text_embeds.t()) * self._logit_scale + self._logit_bias
        probs = torch.sigmoid(logits).mean(dim=0).numpy()
        return {lbl: float(probs[i]) for i, lbl in enumerate(INTERACTION_BEHAVIOR_LABELS)}

    @torch.no_grad()
    def _encode_frames(self, rgb_frames: List[np.ndarray]) -> np.ndarray:
        if not rgb_frames:
            return np.zeros((0, self.vision_dim), dtype=np.float32)

        if self.vision_type == "dummy":
            out = []
            for f in rgb_frames:
                small = cv2.resize(f, (16, 16)).astype(np.float32) / 255.0
                flat = small.reshape(-1)[: self.vision_dim]
                if flat.shape[0] < self.vision_dim:
                    # Tile deterministically to fill vision_dim
                    reps = (self.vision_dim + flat.shape[0] - 1) // flat.shape[0]
                    flat = np.tile(flat, reps)[: self.vision_dim]
                norm = float(np.linalg.norm(flat)) + 1e-6
                out.append((flat / norm).astype(np.float32))
            return np.stack(out, axis=0)

        assert self.processor is not None and self.model is not None
        feats: List[np.ndarray] = []
        batch_size = 64
        use_cuda_bf16 = str(self.device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        for i in range(0, len(rgb_frames), batch_size):
            chunk = rgb_frames[i : i + batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_bf16):
                if self.vision_type == "siglip":
                    emb = self._unwrap_features(self.model.get_image_features(pixel_values=pixel_values))
                else:
                    emb = self.model(pixel_values=pixel_values).image_embeds
            emb = F.normalize(emb.float(), dim=-1)
            feats.append(emb.cpu().numpy())
        return np.concatenate(feats, axis=0)

    def _sample_frames_ffmpeg(
        self,
        video_path: str | Path,
        target_fps: float = 2.0,
        max_seconds: float = 60.0,
        size: int = 224,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Fast C/SIMD frame sampling directly at target FPS and 224x224 via ffmpeg."""
        if shutil.which("ffmpeg") is None:
            return np.zeros(0, dtype=np.float32), []
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-t",
            str(max_seconds),
            "-vf",
            f"fps={target_fps},scale={size}:{size}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
        frame_bytes = size * size * 3
        if res.returncode != 0 or len(res.stdout) < frame_bytes:
            return np.zeros(0, dtype=np.float32), []
        n_frames = len(res.stdout) // frame_bytes
        arr = np.frombuffer(res.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, size, size, 3)
        timestamps = np.arange(n_frames, dtype=np.float32) / float(max(0.25, target_fps))
        return timestamps, [arr[i] for i in range(n_frames)]

    def extract_video_features(
        self,
        video_path: str | Path,
        target_fps: float = 2.0,
        max_seconds: float = 60.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample RGB frames at `target_fps` and return `(timestamps [T_v], features [T_v, D])`."""
        ts_ff, frames_ff = self._sample_frames_ffmpeg(video_path, target_fps=target_fps, max_seconds=max_seconds, size=224)
        if frames_ff:
            feats = self._encode_frames(frames_ff)
            return ts_ff, feats.astype(np.float32)

        # Fallback: OpenCV using grab() to skip full decode on unsampled frames
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return np.zeros(0, dtype=np.float32), np.zeros((0, self.vision_dim), dtype=np.float32)

        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        step = max(1, int(round(native_fps / max(0.25, target_fps))))
        max_frames = int(round(native_fps * max_seconds))

        timestamps: List[float] = []
        frames_rgb: List[np.ndarray] = []
        idx = 0
        while idx < max_frames:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame_bgr = cap.retrieve()
                if ok and frame_bgr is not None:
                    small = cv2.resize(frame_bgr, (224, 224))
                    timestamps.append(idx / native_fps)
                    frames_rgb.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            idx += 1
        cap.release()

        if not frames_rgb:
            return np.zeros(0, dtype=np.float32), np.zeros((0, self.vision_dim), dtype=np.float32)

        feats = self._encode_frames(frames_rgb)
        return np.asarray(timestamps, dtype=np.float32), feats.astype(np.float32)


class CrossAttentionBlock(nn.Module):
    """Pre-norm multi-head cross-attention + GELU FFN."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        out, _ = self.attn(qn, kvn, kvn, key_padding_mask=kv_padding_mask, need_weights=False)
        q = q + out
        q = q + self.ffn(self.norm_ffn(q))
        return q


class ModalityEncoder(nn.Module):
    """Project modality sequence into shared `d_model` and apply lightweight TransformerEncoder."""

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        n_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.proj(x)
        pad_mask = ~mask.bool() if mask is not None else None
        return self.encoder(h, src_key_padding_mask=pad_mask)


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return x.mean(dim=1)
    m = mask.float().unsqueeze(-1)
    return (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


def _symmetric_infonce(z1: torch.Tensor, z2: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """CLIP-style symmetric InfoNCE loss between two L2-normalized embedding batches `[B, D]`."""
    bsz = z1.shape[0]
    if bsz < 2:
        return torch.zeros((), device=z1.device, dtype=torch.float32)
    scale = logit_scale.exp().clamp(max=50.0)
    logits = scale * (z1 @ z2.t())
    labels = torch.arange(bsz, device=z1.device)
    loss_12 = F.cross_entropy(logits, labels)
    loss_21 = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss_12 + loss_21)


class CanineMultimodalModel(nn.Module):
    """Tri-Modal Canine Understanding Model (Audio + RGB Vision + 3D SMAL Skeleton)."""

    def __init__(
        self,
        audio_dim: int = 768,
        vision_dim: int = 512,
        motion_dim: int = 213,
        d_model: int = 256,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.15,
        num_behaviors: int = len(INTERACTION_BEHAVIOR_LABELS),
    ) -> None:
        super().__init__()
        self.audio_dim = audio_dim
        self.vision_dim = vision_dim
        self.motion_dim = motion_dim
        self.d_model = d_model
        self.num_behaviors = num_behaviors

        enc_layers = max(1, n_layers // 2)
        self.audio_enc = ModalityEncoder(audio_dim, d_model, n_layers=enc_layers, n_heads=n_heads, dropout=dropout)
        self.vision_enc = ModalityEncoder(vision_dim, d_model, n_layers=enc_layers, n_heads=n_heads, dropout=dropout)
        self.motion_enc = ModalityEncoder(motion_dim, d_model, n_layers=enc_layers, n_heads=n_heads, dropout=dropout)

        # Learnable fallback tokens when vision or 3D mocap is unavailable (e.g., real phone videos!)
        self.missing_vision = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.missing_motion = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Bidirectional cross-attention fusion
        self.audio_to_vm = CrossAttentionBlock(d_model, n_heads, dropout=dropout)
        self.vm_to_audio = CrossAttentionBlock(d_model, n_heads, dropout=dropout)

        # Contrastive projection heads
        self.proj_audio = nn.Linear(d_model, d_model, bias=False)
        self.proj_vision = nn.Linear(d_model, d_model, bias=False)
        self.proj_motion = nn.Linear(d_model, d_model, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1.0 / 0.07))))

        # Joint fusion heads
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.behavior_head = nn.Linear(d_model, num_behaviors)
        self.dynamics_head = nn.Linear(d_model, 3)  # [root_speed, rotation_energy, vertical_delta]

    def forward(
        self,
        audio_feats: torch.Tensor,
        vision_feats: Optional[torch.Tensor] = None,
        motion_feats: Optional[torch.Tensor] = None,
        audio_mask: Optional[torch.Tensor] = None,
        vision_mask: Optional[torch.Tensor] = None,
        motion_mask: Optional[torch.Tensor] = None,
        has_vision: Optional[torch.Tensor] = None,
        has_motion: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz = audio_feats.shape[0]
        device = audio_feats.device

        a_seq = self.audio_enc(audio_feats, mask=audio_mask)
        a_pool = _masked_mean(a_seq, audio_mask)
        z_audio = F.normalize(self.proj_audio(a_pool).float(), dim=-1)

        # Vision branch (optional)
        if vision_feats is not None and vision_feats.shape[1] > 0:
            v_seq = self.vision_enc(vision_feats, mask=vision_mask)
            v_pool = _masked_mean(v_seq, vision_mask)
            if has_vision is not None:
                hv = has_vision.to(device=device, dtype=v_seq.dtype).view(bsz, 1, 1)
                v_seq = hv * v_seq + (1.0 - hv) * self.missing_vision.expand(bsz, v_seq.shape[1], -1)
        else:
            v_seq = self.missing_vision.expand(bsz, 1, -1).to(device=device, dtype=a_seq.dtype)
            v_pool = v_seq.squeeze(1)
            vision_mask = None
        z_vision = F.normalize(self.proj_vision(v_pool).float(), dim=-1)

        # 3D Motion branch (optional — dropped automatically for real phone video inference)
        if motion_feats is not None and motion_feats.shape[1] > 0:
            m_seq = self.motion_enc(motion_feats, mask=motion_mask)
            m_pool = _masked_mean(m_seq, motion_mask)
            if has_motion is not None:
                hm = has_motion.to(device=device, dtype=m_seq.dtype).view(bsz, 1, 1)
                m_seq = hm * m_seq + (1.0 - hm) * self.missing_motion.expand(bsz, m_seq.shape[1], -1)
        else:
            m_seq = self.missing_motion.expand(bsz, 1, -1).to(device=device, dtype=a_seq.dtype)
            m_pool = m_seq.squeeze(1)
            motion_mask = None
        z_motion = F.normalize(self.proj_motion(m_pool).float(), dim=-1)

        # Concatenate vision + motion tokens for cross-attention with audio
        vm_tokens = torch.cat([v_seq, m_seq], dim=1)
        a_fused = self.audio_to_vm(a_seq, vm_tokens)
        vm_fused = self.vm_to_audio(vm_tokens, a_seq, kv_padding_mask=(~audio_mask.bool() if audio_mask is not None else None))

        fused = self.fusion_mlp(torch.cat([_masked_mean(a_fused, audio_mask), vm_fused.mean(dim=1)], dim=-1))
        behavior_logits = self.behavior_head(fused)
        raw_dyn = self.dynamics_head(fused)
        # Ensure root_speed (>=0) and rotation_energy (>=0) are physically non-negative; keep vertical_delta signed
        dynamics_pred = torch.stack(
            [F.softplus(raw_dyn[:, 0]), F.softplus(raw_dyn[:, 1]), raw_dyn[:, 2]],
            dim=-1,
        )

        return {
            "fused": fused,
            "behavior_logits": behavior_logits,
            "dynamics_pred": dynamics_pred,
            "z_audio": z_audio,
            "z_vision": z_vision,
            "z_motion": z_motion,
        }

    def compute_loss(
        self,
        outputs: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
        contrastive_weight: float = 0.5,
        behavior_weight: float = 1.2,
        dynamics_weight: float = 0.5,
        pos_weight: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = outputs["behavior_logits"].device
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        metrics: Dict[str, float] = {}

        # 1. Multi-label behavior classification (pos_weight removes InterPet4D sit/lie_down prior bias)
        beh_targets = batch["behavior_targets"].to(device).float()
        has_beh = beh_targets.sum(dim=-1) > 0
        if has_beh.any():
            pw = pos_weight.to(device=device, dtype=torch.float32) if pos_weight is not None else None
            beh_loss = F.binary_cross_entropy_with_logits(
                outputs["behavior_logits"][has_beh].float(),
                beh_targets[has_beh],
                pos_weight=pw,
            )
            total_loss = total_loss + behavior_weight * beh_loss
            metrics["loss_behavior"] = float(beh_loss.detach().item())

        # 2. Self-supervised 3D dynamics regression (from audio/vision/motion -> body kinematics)
        has_dyn = batch.get("has_dynamics")
        dyn_targets = batch.get("dynamics_targets")
        if has_dyn is not None and dyn_targets is not None:
            hd = has_dyn.to(device).bool()
            if hd.any():
                dyn_loss = F.smooth_l1_loss(outputs["dynamics_pred"][hd].float(), dyn_targets.to(device).float()[hd])
                total_loss = total_loss + dynamics_weight * dyn_loss
                metrics["loss_dynamics"] = float(dyn_loss.detach().item())

        # 3. Tri-modal symmetric contrastive alignment (CLIP-style)
        has_v = batch.get("has_vision")
        has_m = batch.get("has_motion")
        c_losses: List[torch.Tensor] = []
        if has_v is not None:
            hv = has_v.to(device).bool()
            if int(hv.sum().item()) >= 2:
                av_loss = _symmetric_infonce(outputs["z_audio"][hv], outputs["z_vision"][hv], self.logit_scale)
                c_losses.append(av_loss)
                metrics["loss_clip_av"] = float(av_loss.detach().item())
        if has_m is not None:
            hm = has_m.to(device).bool()
            if int(hm.sum().item()) >= 2:
                am_loss = _symmetric_infonce(outputs["z_audio"][hm], outputs["z_motion"][hm], self.logit_scale)
                c_losses.append(am_loss)
                metrics["loss_clip_am"] = float(am_loss.detach().item())
        if has_v is not None and has_m is not None:
            hvm = has_v.to(device).bool() & has_m.to(device).bool()
            if int(hvm.sum().item()) >= 2:
                vm_loss = _symmetric_infonce(outputs["z_vision"][hvm], outputs["z_motion"][hvm], self.logit_scale)
                c_losses.append(vm_loss)
                metrics["loss_clip_vm"] = float(vm_loss.detach().item())

        if c_losses:
            c_mean = sum(c_losses) / len(c_losses)
            total_loss = total_loss + contrastive_weight * c_mean
            metrics["loss_contrastive"] = float(c_mean.detach().item())

        metrics["loss_total"] = float(total_loss.detach().item())
        return total_loss, metrics

    @torch.no_grad()
    def predict_multimodal(
        self,
        audio_feats: np.ndarray,
        vision_feats: Optional[np.ndarray] = None,
        motion_feats: Optional[np.ndarray] = None,
        stt_pred: Optional[Mapping[str, object]] = None,
        zero_shot_probs: Optional[Mapping[str, float]] = None,
        zero_shot_weight: float = 0.55,
        device: str = "cpu",
        threshold: float = 0.35,
    ) -> Dict[str, object]:
        self.eval()
        a_t = torch.from_numpy(np.asarray(audio_feats, dtype=np.float32)).unsqueeze(0).to(device)
        v_t = None
        has_v = None
        active: List[str] = ["audio"]
        if vision_feats is not None and len(vision_feats) > 0:
            v_t = torch.from_numpy(np.asarray(vision_feats, dtype=np.float32)).unsqueeze(0).to(device)
            has_v = torch.tensor([1.0], device=device)
            active.append("rgb_video")
        m_t = None
        has_m = None
        if motion_feats is not None and len(motion_feats) > 0:
            m_t = torch.from_numpy(np.asarray(motion_feats, dtype=np.float32)).unsqueeze(0).to(device)
            has_m = torch.tensor([1.0], device=device)
            active.append("3d_skeleton")

        out = self.forward(a_t, vision_feats=v_t, motion_feats=m_t, has_vision=has_v, has_motion=has_m)
        probs = torch.sigmoid(out["behavior_logits"][0].float()).cpu().numpy()
        learned_dict = {lbl: float(probs[i]) for i, lbl in enumerate(INTERACTION_BEHAVIOR_LABELS)}

        if zero_shot_probs is not None:
            w = float(np.clip(zero_shot_weight, 0.0, 1.0))
            prob_dict = {
                lbl: float(w * float(zero_shot_probs.get(lbl, learned_dict[lbl])) + (1.0 - w) * learned_dict[lbl])
                for lbl in INTERACTION_BEHAVIOR_LABELS
            }
            active.append("siglip_zero_shot")
        else:
            prob_dict = learned_dict

        ranked = sorted(prob_dict.items(), key=lambda kv: -kv[1])
        top = [{"label": k, "prob": round(v, 4)} for k, v in ranked if v >= threshold][:4]
        if not top:
            top = [{"label": ranked[0][0], "prob": round(ranked[0][1], 4)}]

        av_align = None
        if v_t is not None:
            av_align = float((out["z_audio"][0] * out["z_vision"][0]).sum().item())

        dyn = out["dynamics_pred"][0].float().cpu().numpy()
        result: Dict[str, object] = {
            "active_modalities": active,
            "behavior_probs": prob_dict,
            "learned_behavior_probs": learned_dict,
            "zero_shot_behavior_probs": dict(zero_shot_probs) if zero_shot_probs is not None else None,
            "top_behaviors": top,
            "audio_vision_alignment": round(av_align, 4) if av_align is not None else None,
            "predicted_dynamics": {
                "root_speed": round(float(dyn[0]), 4),
                "rotation_energy": round(float(dyn[1]), 4),
                "vertical_delta": round(float(dyn[2]), 4),
            },
        }
        result["summary_tr"] = format_multimodal_tr(result, stt_pred=stt_pred)
        return result
