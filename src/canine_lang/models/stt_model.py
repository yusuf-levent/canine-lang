"""Multi-task Canine STT model: WavLM-Base+ + SUPERB Layer Pooling + EDBU CTC + 6 Heads."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.request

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


_AVES_DEFAULT_CONFIG_URL = (
    "https://storage.googleapis.com/esp-public-files/ported_aves/"
    "aves-base-bio.torchaudio.model_config.json"
)
_AVES_DEFAULT_WEIGHTS_URL = (
    "https://storage.googleapis.com/esp-public-files/ported_aves/"
    "aves-base-bio.torchaudio.pt"
)


class AVESBackboneWrapper(nn.Module):
    """Wrapper for Earth Species Project AVES (torchaudio HuBERT format, no fairseq needed)."""

    def __init__(
        self,
        model_spec: str = "aves-base-bio",
        cache_dir: Optional[str] = None,
        unfreeze_top_k: int = 4,
    ) -> None:
        super().__init__()
        try:
            import torchaudio  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "AVES backbone requires `torchaudio`. Install it on Colab/GPU env before using backbone_type='aves'."
            ) from exc

        spec_path = Path(model_spec)
        if spec_path.exists() and spec_path.is_file():
            weights_path = spec_path
            cfg_candidate = spec_path.with_suffix(".model_config.json")
            if not cfg_candidate.exists():
                cfg_candidate = spec_path.parent / "aves-base-bio.torchaudio.model_config.json"
            if not cfg_candidate.exists():
                raise FileNotFoundError(f"AVES config JSON not found alongside {weights_path}")
            config_path = cfg_candidate
        else:
            root = Path(cache_dir or (Path.home() / ".cache" / "canine_lang" / "aves"))
            root.mkdir(parents=True, exist_ok=True)
            config_path = root / f"{model_spec}.torchaudio.model_config.json"
            weights_path = root / f"{model_spec}.torchaudio.pt"
            cfg_url = (
                _AVES_DEFAULT_CONFIG_URL
                if model_spec == "aves-base-bio"
                else f"https://storage.googleapis.com/esp-public-files/ported_aves/{model_spec}.torchaudio.model_config.json"
            )
            wt_url = (
                _AVES_DEFAULT_WEIGHTS_URL
                if model_spec == "aves-base-bio"
                else f"https://storage.googleapis.com/esp-public-files/ported_aves/{model_spec}.torchaudio.pt"
            )
            if not config_path.exists():
                urllib.request.urlretrieve(cfg_url, str(config_path))
            if not weights_path.exists():
                urllib.request.urlretrieve(wt_url, str(weights_path))

        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.model = torchaudio.models.wav2vec2_model(**cfg, aux_num_out=None)
        state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        self.model.load_state_dict(state, strict=False)
        self.hidden_size = int(cfg.get("encoder_embed_dim", 768))
        self.num_hidden_layers = int(cfg.get("encoder_num_layers", 12))
        self._configure_freezing(unfreeze_top_k)

    def _configure_freezing(self, unfreeze_top_k: int) -> None:
        for param in self.model.parameters():
            param.requires_grad = False
        if unfreeze_top_k > 0 and hasattr(self.model, "encoder") and hasattr(self.model.encoder, "transformer"):
            layers = self.model.encoder.transformer.layers
            for layer in layers[-unfreeze_top_k:]:
                for param in layer.parameters():
                    param.requires_grad = True
            if hasattr(self.model.encoder.transformer, "layer_norm"):
                for param in self.model.encoder.transformer.layer_norm.parameters():
                    param.requires_grad = True

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
    ) -> _DummyOutput:
        lengths = (
            attention_mask.sum(dim=-1).long()
            if attention_mask is not None
            else torch.full((input_values.shape[0],), input_values.shape[1], dtype=torch.long, device=input_values.device)
        )
        feats, _ = self.model.extract_features(input_values, lengths=lengths, num_layers=None)
        hidden_states = tuple(feats)
        return _DummyOutput(last_hidden_state=hidden_states[-1], hidden_states=hidden_states)

    def compute_feature_lengths(self, waveform_lengths: torch.Tensor) -> torch.Tensor:
        # HuBERT/AVES CNN extractor uses total stride 320 with RF 400
        lens = torch.div((waveform_lengths - 400).clamp_min(0), 320, rounding_mode="floor") + 1
        return lens.clamp_min(1)


class BEATsBackboneWrapper(nn.Module):
    """Wrapper for BEATs checkpoint or HuggingFace Audio Spectrogram Transformer fallback."""

    def __init__(
        self,
        model_name: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        unfreeze_top_k: int = 4,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.is_ast = False
        from transformers import AutoFeatureExtractor, AutoModel

        # Default to HuggingFace AST (AudioSet-pretrained spectrogram transformer) when no local BEATs .pt is passed.
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.is_ast = True
        self.hidden_size = int(getattr(self.model.config, "hidden_size", 768))
        self.num_hidden_layers = int(getattr(self.model.config, "num_hidden_layers", 12))
        self._configure_freezing(unfreeze_top_k)

    def _configure_freezing(self, unfreeze_top_k: int) -> None:
        for param in self.model.parameters():
            param.requires_grad = False
        if unfreeze_top_k > 0 and hasattr(self.model, "encoder") and hasattr(self.model.encoder, "layer"):
            for layer in self.model.encoder.layer[-unfreeze_top_k:]:
                for param in layer.parameters():
                    param.requires_grad = True
            if hasattr(self.model, "layernorm"):
                for param in self.model.layernorm.parameters():
                    param.requires_grad = True

    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
    ) -> _DummyOutput:
        wavs_np = [w.detach().cpu().numpy().astype(np.float32) for w in input_values]
        feats = self.extractor(wavs_np, sampling_rate=16000, return_tensors="pt")
        inp = feats["input_values"].to(input_values.device)
        out = self.model(input_values=inp, output_hidden_states=True)
        h_states = tuple(out.hidden_states) if out.hidden_states is not None else (out.last_hidden_state,)
        return _DummyOutput(last_hidden_state=h_states[-1], hidden_states=h_states)

    def compute_feature_lengths(self, waveform_lengths: torch.Tensor, max_frames: int) -> torch.Tensor:
        # AST outputs fixed patch grid across padded 10.24s window; return full frame count clamped safely.
        return torch.full_like(waveform_lengths, max_frames).clamp_min(1)


class FeatureSpecAugment(nn.Module):
    """Lightweight feature-level SpecAugment (time + channel masking) applied during training."""

    def __init__(
        self,
        time_mask_prob: float = 0.5,
        max_time_mask_ratio: float = 0.15,
        freq_mask_prob: float = 0.5,
        max_freq_mask_ratio: float = 0.15,
    ) -> None:
        super().__init__()
        self.time_mask_prob = float(time_mask_prob)
        self.max_time_mask_ratio = float(max_time_mask_ratio)
        self.freq_mask_prob = float(freq_mask_prob)
        self.max_freq_mask_ratio = float(max_freq_mask_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        if not self.training:
            return x
        bsz, t_frames, dim = x.shape
        out = x.clone()
        max_t = max(1, int(t_frames * self.max_time_mask_ratio))
        max_f = max(1, int(dim * self.max_freq_mask_ratio))
        for b in range(bsz):
            if t_frames >= 4 and torch.rand((), device=x.device).item() < self.time_mask_prob:
                width = int(torch.randint(1, max_t + 1, (1,), device=x.device).item())
                start = int(torch.randint(0, max(1, t_frames - width + 1), (1,), device=x.device).item())
                out[b, start : start + width, :] = 0.0
            if dim >= 8 and torch.rand((), device=x.device).item() < self.freq_mask_prob:
                width = int(torch.randint(1, max_f + 1, (1,), device=x.device).item())
                start = int(torch.randint(0, max(1, dim - width + 1), (1,), device=x.device).item())
                out[b, :, start : start + width] = 0.0
        return out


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
        ctc_blank_bias_init: float = 0.0,
        spec_augment: bool = False,
        time_mask_prob: float = 0.5,
        max_time_mask_ratio: float = 0.15,
        freq_mask_prob: float = 0.5,
        max_freq_mask_ratio: float = 0.15,
        active_heads: Optional[Sequence[str]] = None,
        enable_edbu_ctc: bool = True,
        ctc_upsample_factor: int = 1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone_type = backbone_type
        self.hidden_size = hidden_size
        self.neck_dim = neck_dim
        self.label_smoothing = float(label_smoothing)
        self.blank_penalty = float(blank_penalty)
        self.ctc_blank_bias_init = float(ctc_blank_bias_init)
        self.enable_edbu_ctc = bool(enable_edbu_ctc)
        self.ctc_upsample_factor = max(1, int(ctc_upsample_factor))
        if active_heads is None:
            self.active_heads: List[str] = list(HEAD_NUM_CLASSES.keys())
        else:
            invalid = [h for h in active_heads if h not in HEAD_NUM_CLASSES]
            if invalid:
                raise ValueError(f"Unknown active_heads: {invalid}")
            self.active_heads = list(active_heads)

        if backbone_type == "dummy":
            self.backbone = DummyAudioBackbone(hidden_size=hidden_size, num_hidden_layers=12)
            num_states = 13
        elif backbone_type == "wavlm":
            from transformers import WavLMModel

            self.backbone = WavLMModel.from_pretrained(backbone_name)
            # Prevent WavLM layerdrop from dropping hidden states during training
            self.backbone.config.layerdrop = 0.0
            # Disable WavLM's internal SpecAugment so short length-bucketed batches (T <= 10 frames)
            # cannot trigger ValueError(mask_length >= sequence_length); we use FeatureSpecAugment instead.
            self.backbone.config.apply_spec_augment = False
            if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.hidden_size = int(self.backbone.config.hidden_size)
            num_states = int(self.backbone.config.num_hidden_layers) + 1
            self._configure_backbone_freezing(unfreeze_top_k_layers)
        elif backbone_type == "hf_audio":
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(backbone_name)
            if hasattr(self.backbone.config, "layerdrop"):
                self.backbone.config.layerdrop = 0.0
            if hasattr(self.backbone.config, "apply_spec_augment"):
                self.backbone.config.apply_spec_augment = False
            if gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.hidden_size = int(getattr(self.backbone.config, "hidden_size", hidden_size))
            num_states = int(getattr(self.backbone.config, "num_hidden_layers", 12)) + 1
            self._configure_backbone_freezing(unfreeze_top_k_layers)
        elif backbone_type == "aves":
            self.backbone = AVESBackboneWrapper(
                model_spec=backbone_name,
                unfreeze_top_k=unfreeze_top_k_layers,
            )
            self.hidden_size = self.backbone.hidden_size
            num_states = self.backbone.num_hidden_layers + 1
        elif backbone_type == "beats":
            self.backbone = BEATsBackboneWrapper(
                model_name=backbone_name,
                unfreeze_top_k=unfreeze_top_k_layers,
            )
            self.hidden_size = self.backbone.hidden_size
            num_states = self.backbone.num_hidden_layers + 1
        else:
            raise ValueError(f"Unsupported backbone_type: {backbone_type}")

        self.layer_pool = WeightedLayerPool(num_layers=num_states)
        self.spec_augment = (
            FeatureSpecAugment(
                time_mask_prob=time_mask_prob,
                max_time_mask_ratio=max_time_mask_ratio,
                freq_mask_prob=freq_mask_prob,
                max_freq_mask_ratio=max_freq_mask_ratio,
            )
            if spec_augment
            else None
        )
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
        if self.ctc_upsample_factor > 1:
            self.edbu_upsample: Optional[nn.Module] = nn.Sequential(
                nn.ConvTranspose1d(
                    neck_dim,
                    neck_dim,
                    kernel_size=self.ctc_upsample_factor * 2,
                    stride=self.ctc_upsample_factor,
                    padding=self.ctc_upsample_factor // 2,
                ),
                nn.GELU(),
                nn.Conv1d(neck_dim, neck_dim, kernel_size=3, padding=1),
                nn.GELU(),
            )
        else:
            self.edbu_upsample = None
        self.edbu_head = nn.Linear(neck_dim, NUM_CTC_CLASSES)
        if self.ctc_blank_bias_init != 0.0:
            with torch.no_grad():
                self.edbu_head.bias[CTC_BLANK_ID].fill_(self.ctc_blank_bias_init)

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
            enc = self.backbone.encoder
            layers = getattr(enc, "layers", None) or getattr(enc, "layer", None)
            if layers is not None:
                for layer in layers[-unfreeze_top_k:]:
                    for param in layer.parameters():
                        param.requires_grad = True
            if hasattr(enc, "layer_norm"):
                for param in enc.layer_norm.parameters():
                    param.requires_grad = True
            elif hasattr(self.backbone, "layernorm"):
                for param in self.backbone.layernorm.parameters():
                    param.requires_grad = True

    def compute_frame_lengths(self, waveform_lengths: torch.Tensor, max_frames: int) -> torch.Tensor:
        if self.backbone_type in ("dummy", "aves"):
            lens = self.backbone.compute_feature_lengths(waveform_lengths)
        elif self.backbone_type == "beats":
            lens = self.backbone.compute_feature_lengths(waveform_lengths, max_frames=max_frames)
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

        if self.spec_augment is not None and self.training:
            pooled_states = self.spec_augment(pooled_states)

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
        if self.edbu_upsample is not None:
            x_ctc = self.edbu_upsample(x.transpose(1, 2)).transpose(1, 2)
            edbu_frame_lengths = (frame_lengths * self.ctc_upsample_factor).clamp(min=1, max=x_ctc.shape[1])
            edbu_logits = self.edbu_head(x_ctc)
        else:
            edbu_frame_lengths = frame_lengths
            edbu_logits = self.edbu_head(x)  # (B, T, 16)

        utt = self.asp(x, mask=frame_mask)
        utt = self.utt_proj(utt)

        out: Dict[str, torch.Tensor] = {
            "edbu_logits": edbu_logits,
            "frame_lengths": edbu_frame_lengths,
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

        # 1. Classification heads (only active_heads; masked CE ignoring -100)
        for head_name in self.active_heads:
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

        # 2. EDBU CTC loss (strictly mask samples with 0 < min_req_frames <= input_len)
        edbu_lengths = batch.get("edbu_lengths")
        edbu_lists = batch.get("edbu_lists")
        if self.enable_edbu_ctc and isinstance(edbu_lengths, torch.Tensor) and edbu_lists is not None:
            input_lengths = outputs["frame_lengths"]
            valid_indices: List[int] = []
            packed_targets: List[int] = []
            valid_target_lens: List[int] = []
            for i, tlen in enumerate(edbu_lengths.tolist()):
                ilen = int(input_lengths[i].item())
                seq = edbu_lists[i]  # type: ignore[index]
                if tlen > 0:
                    repeats = sum(1 for a, b in zip(seq, seq[1:]) if a == b)
                    min_req_frames = tlen + repeats
                    if min_req_frames <= ilen:
                        valid_indices.append(i)
                        packed_targets.extend(seq)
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


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def fit_edbu_bigram_prior(
    sequences: Sequence[Sequence[int]],
    vocab_size: int = 15,
    alpha: float = 0.5,
) -> np.ndarray:
    """Fit a Laplace-smoothed bigram log-probability matrix of shape (vocab_size + 1, vocab_size).

    Row `vocab_size` represents the BOS (beginning-of-sequence) distribution.
    """
    counts = np.full((vocab_size + 1, vocab_size), float(alpha), dtype=np.float64)
    bos = vocab_size
    for seq in sequences:
        prev = bos
        for tok in seq:
            idx = int(tok)
            if 0 <= idx < vocab_size:
                counts[prev, idx] += 1.0
                prev = idx
    probs = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1e-12)
    return np.log(np.maximum(probs, 1e-12)).astype(np.float32)


def decode_ctc_beam(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    beam_width: int = 10,
    blank_penalty: float = 0.0,
    bigram_log_probs: Optional[np.ndarray] = None,
    lm_weight: float = 0.0,
) -> List[List[int]]:
    """Pure log-space CTC prefix beam search with optional blank penalty & bigram prior."""
    adj = logits.detach().float()
    if blank_penalty > 0.0:
        adj = adj.clone()
        adj[..., CTC_BLANK_ID] = adj[..., CTC_BLANK_ID] - float(blank_penalty)
    log_probs_batch = F.log_softmax(adj, dim=-1).cpu().numpy()
    lens = lengths.cpu().tolist()
    vocab_size = int(log_probs_batch.shape[-1])
    bos_row = bigram_log_probs.shape[0] - 1 if bigram_log_probs is not None else -1
    use_lm = bigram_log_probs is not None and lm_weight > 0.0

    results: List[List[int]] = []
    k_beam = max(1, int(beam_width))
    for lp_seq, n_frames in zip(log_probs_batch, lens):
        n = min(int(n_frames), lp_seq.shape[0])
        beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}
        for t in range(n):
            frame_lp = lp_seq[t]
            # Restrict token expansion to top-k non-blank tokens for speed
            nb_scores = frame_lp[:CTC_BLANK_ID]
            top_c = min(k_beam, nb_scores.shape[0])
            top_tokens = np.argpartition(nb_scores, -top_c)[-top_c:]
            p_blank_t = float(frame_lp[CTC_BLANK_ID])

            next_beams: Dict[Tuple[int, ...], Tuple[float, float]] = {}

            def _update(pref: Tuple[int, ...], add_b: float, add_nb: float) -> None:
                cur_b, cur_nb = next_beams.get(pref, (-math.inf, -math.inf))
                next_beams[pref] = (_log_add(cur_b, add_b), _log_add(cur_nb, add_nb))

            for pref, (pb, pnb) in beams.items():
                p_tot = _log_add(pb, pnb)
                # Stay on same prefix with blank
                _update(pref, p_tot + p_blank_t, -math.inf)

                last_tok = pref[-1] if pref else None
                for c in top_tokens:
                    c_int = int(c)
                    p_c = float(frame_lp[c_int])
                    if c_int == last_tok:
                        # Repeat token merges into same prefix if previous was non-blank
                        _update(pref, -math.inf, pnb + p_c)
                        # Or extends prefix if separated by blank
                        lm_bonus = 0.0
                        if use_lm and bigram_log_probs is not None and c_int < bigram_log_probs.shape[1]:
                            prev_idx = last_tok if (last_tok is not None and last_tok < bos_row) else bos_row
                            lm_bonus = float(lm_weight) * float(bigram_log_probs[prev_idx, c_int])
                        _update(pref + (c_int,), -math.inf, pb + p_c + lm_bonus)
                    else:
                        lm_bonus = 0.0
                        if use_lm and bigram_log_probs is not None and c_int < bigram_log_probs.shape[1]:
                            prev_idx = last_tok if (last_tok is not None and last_tok < bos_row) else bos_row
                            lm_bonus = float(lm_weight) * float(bigram_log_probs[prev_idx, c_int])
                        _update(pref + (c_int,), -math.inf, p_tot + p_c + lm_bonus)

            # Prune beams
            if len(next_beams) > k_beam:
                scored = sorted(
                    next_beams.items(),
                    key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                    reverse=True,
                )[:k_beam]
                beams = dict(scored)
            else:
                beams = next_beams

        best_pref = max(beams.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]))[0]
        results.append(list(best_pref))
    return results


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
