"""Multi-task Canine STT model: WavLM-Base+ + SUPERB Layer Pooling + EDBU CTC + 6 Heads."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from canine_lang.audio_utils import resample_audio
from canine_lang.constants import (
    CTC_BLANK_ID,
    HEAD_LABELS,
    HEAD_NUM_CLASSES,
    NUM_CTC_CLASSES,
    format_translation_en,
    format_translation_tr,
)


class WeightedLayerPool(nn.Module):
    """SUPERB-style learnable softmax weighting over transformer hidden states."""

    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
        w = self.weights[: len(hidden_states)]
        norm_w = torch.softmax(w, dim=0)
        stacked = torch.stack(list(hidden_states), dim=0)  # (L, B, T, D)
        return (norm_w.view(-1, 1, 1, 1) * stacked).sum(dim=0)


class AttentiveStatisticsPooling(nn.Module):
    """Attentive weighted mean + std pooling over sequence frames."""

    def __init__(self, dim: int, bottleneck: int = 128) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, bottleneck),
            nn.Tanh(),
            nn.Linear(bottleneck, 1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        scores = self.attn(x).squeeze(-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        mean = (weights * x).sum(dim=1)
        var = (weights * (x - mean.unsqueeze(1)) ** 2).sum(dim=1)
        std = torch.sqrt(var.clamp_min(1e-6))
        return torch.cat([mean, std], dim=-1)


@dataclass
class _DummyOutput:
    last_hidden_state: torch.Tensor
    hidden_states: Tuple[torch.Tensor, ...]


class DummyAudioBackbone(nn.Module):
    """Lightweight stride-320 conv backbone mimicking WavLM 50 Hz hidden states for CPU tests."""

    def __init__(self, hidden_size: int = 768, num_hidden_layers: int = 12) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=10, stride=5, padding=3),
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 256, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
            nn.Conv1d(256, hidden_size, kernel_size=8, stride=4, padding=2),
            nn.GELU(),
        )
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
    ) -> _DummyOutput:
        x = self.conv(input_values.unsqueeze(1)).transpose(1, 2)  # (B, T, H)
        x = self.proj(x)
        hidden_states = tuple(x + 0.01 * i * torch.tanh(x) for i in range(self.num_hidden_layers + 1))
        return _DummyOutput(last_hidden_state=hidden_states[-1], hidden_states=hidden_states)

    def compute_feature_lengths(self, waveform_lengths: torch.Tensor) -> torch.Tensor:
        lengths = waveform_lengths.clone()
        for k, s, p in ((10, 5, 3), (8, 4, 2), (8, 4, 2), (8, 4, 2)):
            lengths = torch.div(lengths + 2 * p - k, s, rounding_mode="floor") + 1
        return lengths.clamp_min(1)


class CanineSTTModel(nn.Module):
    """Unified Multi-Task Canine Speech-to-Intent/Phoneme Model."""

    def __init__(
        self,
        backbone_name: str = "microsoft/wavlm-base-plus",
        backbone_type: str = "wavlm",
        hidden_size: int = 768,
        neck_dim: int = 512,
        neck_layers: int = 2,
        neck_heads: int = 8,
        dropout: float = 0.2,
        unfreeze_top_k_layers: int = 4,
        gradient_checkpointing: bool = False,
        label_smoothing: float = 0.0,
        blank_penalty: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone_type = backbone_type
        self.hidden_size = hidden_size
        self.neck_dim = neck_dim
        self.label_smoothing = float(label_smoothing)
        self.blank_penalty = float(blank_penalty)

        if backbone_type == "dummy":
            self.backbone = DummyAudioBackbone(hidden_size=hidden_size, num_hidden_layers=12)
            num_states = 13
        elif backbone_type == "wavlm":
            from transformers import WavLMModel

            self.backbone = WavLMModel.from_pretrained(backbone_name)
            # Prevent WavLM layerdrop from dropping hidden states during training
            self.backbone.config.layerdrop = 0.0
            if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.hidden_size = int(self.backbone.config.hidden_size)
            num_states = int(self.backbone.config.num_hidden_layers) + 1
            self._configure_backbone_freezing(unfreeze_top_k_layers)
        else:
            raise ValueError(f"Unsupported backbone_type: {backbone_type}")

        self.layer_pool = WeightedLayerPool(num_layers=num_states)
        self.neck_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_size),
            nn.Linear(self.hidden_size, neck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=neck_dim,
            nhead=neck_heads,
            dim_feedforward=neck_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.neck = nn.TransformerEncoder(
            encoder_layer,
            num_layers=neck_layers,
            enable_nested_tensor=False,
        )
        self.edbu_head = nn.Linear(neck_dim, NUM_CTC_CLASSES)

        self.asp = AttentiveStatisticsPooling(dim=neck_dim)
        self.utt_proj = nn.Sequential(
            nn.Linear(neck_dim * 2, neck_dim),
            nn.LayerNorm(neck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleDict(
            {head: nn.Linear(neck_dim, n_cls) for head, n_cls in HEAD_NUM_CLASSES.items()}
        )
        self.ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_ID, zero_infinity=True, reduction="mean")

    def _configure_backbone_freezing(self, unfreeze_top_k: int) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        if unfreeze_top_k > 0 and hasattr(self.backbone, "encoder"):
            layers = self.backbone.encoder.layers
            for layer in layers[-unfreeze_top_k:]:
                for param in layer.parameters():
                    param.requires_grad = True
            if hasattr(self.backbone.encoder, "layer_norm"):
                for param in self.backbone.encoder.layer_norm.parameters():
                    param.requires_grad = True

    def compute_frame_lengths(self, waveform_lengths: torch.Tensor, max_frames: int) -> torch.Tensor:
        if self.backbone_type == "dummy":
            lens = self.backbone.compute_feature_lengths(waveform_lengths)
        elif hasattr(self.backbone, "_get_feat_extract_output_lengths"):
            lens = self.backbone._get_feat_extract_output_lengths(waveform_lengths)
        else:
            lens = torch.div(waveform_lengths, 320, rounding_mode="floor")
        return lens.long().clamp(min=1, max=max_frames)

    def forward(
        self,
        waveforms: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        waveform_lengths: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bb_out = self.backbone(
            input_values=waveforms,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        pooled_states = self.layer_pool(bb_out.hidden_states)  # (B, T, H)
        bsz, t_frames, _ = pooled_states.shape

        if waveform_lengths is None:
            if attention_mask is not None:
                waveform_lengths = attention_mask.sum(dim=-1)
            else:
                waveform_lengths = torch.full(
                    (bsz,), waveforms.shape[1], dtype=torch.long, device=waveforms.device
                )
        frame_lengths = self.compute_frame_lengths(waveform_lengths, max_frames=t_frames)
        frame_mask = torch.arange(t_frames, device=waveforms.device).unsqueeze(0) < frame_lengths.unsqueeze(1)

        x = self.neck_proj(pooled_states)
        x = self.neck(x, src_key_padding_mask=~frame_mask)
        edbu_logits = self.edbu_head(x)  # (B, T, 16)

        utt = self.asp(x, mask=frame_mask)
        utt = self.utt_proj(utt)

        out: Dict[str, torch.Tensor] = {
            "edbu_logits": edbu_logits,
            "frame_lengths": frame_lengths,
            "embedding": utt,
        }
        for head_name, head_layer in self.heads.items():
            out[head_name] = head_layer(utt)
        return out

    def extract_embedding(
        self,
        waveforms: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        waveform_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.forward(waveforms, attention_mask=attention_mask, waveform_lengths=waveform_lengths)
        return out["embedding"]

    def compute_loss(
        self,
        outputs: Mapping[str, torch.Tensor],
        batch: Mapping[str, object],
        head_weights: Optional[Mapping[str, float]] = None,
        class_weights: Optional[Mapping[str, Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = outputs["edbu_logits"].device
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        metrics: Dict[str, float] = {}

        weights = head_weights or {
            "edbu_ctc": 1.0,
            "activity": 1.2,
            "environment": 0.7,
            "arousal": 1.1,
            "valence": 1.1,
            "breed": 0.6,
            "age_group": 0.6,
        }

        # 1. Classification heads (masked CE ignoring -100)
        for head_name in HEAD_NUM_CLASSES:
            logits = outputs[head_name]
            targets = batch[head_name]
            assert isinstance(targets, torch.Tensor)
            targets = targets.to(device)
            valid = targets != -100
            if valid.any():
                cw = None
                if class_weights and class_weights.get(head_name) is not None:
                    cw = class_weights[head_name].to(device)  # type: ignore[union-attr]
                loss = F.cross_entropy(
                    logits[valid].float(),
                    targets[valid],
                    weight=cw,
                    label_smoothing=self.label_smoothing,
                )
                w = float(weights.get(head_name, 1.0))
                total_loss = total_loss + w * loss
                metrics[f"loss_{head_name}"] = float(loss.detach().item())

        # 2. EDBU CTC loss (strictly mask samples with 0 < target_len <= input_len)
        edbu_lengths = batch.get("edbu_lengths")
        edbu_lists = batch.get("edbu_lists")
        if isinstance(edbu_lengths, torch.Tensor) and edbu_lists is not None:
            input_lengths = outputs["frame_lengths"]
            valid_indices: List[int] = []
            packed_targets: List[int] = []
            valid_target_lens: List[int] = []
            for i, tlen in enumerate(edbu_lengths.tolist()):
                ilen = int(input_lengths[i].item())
                if 0 < tlen <= ilen:
                    valid_indices.append(i)
                    packed_targets.extend(edbu_lists[i])  # type: ignore[index]
                    valid_target_lens.append(tlen)
            if valid_indices:
                idx_t = torch.tensor(valid_indices, dtype=torch.long, device=device)
                log_probs = F.log_softmax(outputs["edbu_logits"][idx_t].float(), dim=-1).transpose(0, 1)
                tgt_t = torch.tensor(packed_targets, dtype=torch.long, device=device)
                in_len_t = input_lengths[idx_t].cpu()
                tgt_len_t = torch.tensor(valid_target_lens, dtype=torch.long)
                ctc_loss = self.ctc_loss_fn(log_probs, tgt_t, in_len_t, tgt_len_t)
                if torch.isfinite(ctc_loss):
                    w = float(weights.get("edbu_ctc", 1.0))
                    total_loss = total_loss + w * ctc_loss
                    metrics["loss_edbu_ctc"] = float(ctc_loss.detach().item())

        metrics["loss_total"] = float(total_loss.detach().item())
        return total_loss, metrics

    @torch.no_grad()
    def predict_waveform(
        self,
        waveform: np.ndarray,
        sr: int = 16000,
        device: str = "cpu",
        blank_penalty: Optional[float] = None,
    ) -> Dict[str, object]:
        self.eval()
        wav = resample_audio(np.asarray(waveform, dtype=np.float32), sr, 16000)
        # Light active-audio trimming on longer real-world clips to reduce silence blank collapse
        if wav.shape[0] > 16000:
            win = 800  # 50 ms
            n_wins = wav.shape[0] // win
            if n_wins >= 4:
                rms = np.sqrt(np.mean(wav[: n_wins * win].reshape(n_wins, win) ** 2, axis=1) + 1e-12)
                peak_rms = float(np.max(rms))
                active = np.where(rms > 0.10 * peak_rms)[0]
                if active.size > 0:
                    s = max(0, int(active[0]) * win - 1600)
                    e = min(wav.shape[0], int(active[-1] + 1) * win + 1600)
                    if e - s >= 3200:
                        wav = wav[s:e]
        if wav.shape[0] < 640:
            wav = np.pad(wav, (0, 640 - wav.shape[0]))
        wav_t = torch.from_numpy(wav).unsqueeze(0).to(device)
        mask_t = torch.ones_like(wav_t, dtype=torch.long)
        len_t = torch.tensor([wav.shape[0]], dtype=torch.long, device=device)

        outputs = self.forward(wav_t, attention_mask=mask_t, waveform_lengths=len_t)
        bp = self.blank_penalty if blank_penalty is None else float(blank_penalty)
        edbu_tokens = decode_ctc_greedy(outputs["edbu_logits"], outputs["frame_lengths"], blank_penalty=bp)[0]

        result: Dict[str, object] = {"edbu_tokens": edbu_tokens}
        for head_name, labels in HEAD_LABELS.items():
            probs = torch.softmax(outputs[head_name][0].float(), dim=-1).cpu().numpy()
            top_idx = int(np.argmax(probs))
            result[head_name] = {
                "label": labels[top_idx],
                "confidence": float(probs[top_idx]),
                "probs": {lbl: float(probs[i]) for i, lbl in enumerate(labels)},
            }
        result["summary_tr"] = format_translation_tr(result)
        result["summary_en"] = format_translation_en(result)
        return result


def decode_ctc_greedy(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    blank_penalty: float = 0.0,
) -> List[List[int]]:
    """Collapse consecutive duplicates and strip CTC blank tokens.

    When `blank_penalty > 0`, subtracts penalty from the blank logit prior to argmax
    to prevent blank collapse on noisy real-world recordings.
    """
    adj = logits
    if blank_penalty > 0.0:
        adj = logits.clone()
        adj[..., CTC_BLANK_ID] = adj[..., CTC_BLANK_ID] - float(blank_penalty)
    preds = torch.argmax(adj, dim=-1).cpu().tolist()
    lens = lengths.cpu().tolist()
    decoded: List[List[int]] = []
    for seq, n in zip(preds, lens):
        out: List[int] = []
        prev: Optional[int] = None
        for tok in seq[: int(n)]:
            if tok != CTC_BLANK_ID and tok != prev:
                out.append(int(tok))
            prev = tok
        decoded.append(out)
    return decoded


def _levenshtein(a: Sequence[int], b: Sequence[int]) -> int:
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_uer(preds: Sequence[Sequence[int]], refs: Sequence[Sequence[int]]) -> float:
    """Compute corpus-level Unit Error Rate (edit distance / total ref length)."""
    total_edits = 0
    total_ref = 0
    for p, r in zip(preds, refs):
        if len(r) == 0:
            continue
        total_edits += _levenshtein(p, r)
        total_ref += len(r)
    if total_ref == 0:
        return 0.0
    return float(total_edits) / float(total_ref)
