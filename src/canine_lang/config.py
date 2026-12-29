"""Configuration dataclasses and GPU-aware presets for Google Colab Pro."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional


@dataclass
class DataConfig:
    data_dir: str = "/content/data"
    sample_rate_stt: int = 16000
    sample_rate_tts: int = 24000
    max_duration_sec: float = 6.0
    min_duration_sec: float = 0.25
    seed: int = 42
    val_ratio: float = 0.10
    test_ratio: float = 0.10


@dataclass
class STTConfig:
    profile: str = "auto"
    backbone_name: str = "microsoft/wavlm-base-plus"
    backbone_type: str = "wavlm"  # "wavlm" | "dummy"
    hidden_size: int = 768
    neck_dim: int = 512
    neck_layers: int = 2
    neck_heads: int = 8
    dropout: float = 0.2
    unfreeze_top_k_layers: int = 4
    gradient_checkpointing: bool = False
    label_smoothing: float = 0.0
    ema_decay: float = 0.0
    blank_penalty: float = 0.0
    ctc_blank_bias_init: float = 0.0
    ctc_upsample_factor: int = 1
    spec_augment: bool = False
    ctc_decode_mode: str = "greedy"  # "greedy" | "beam"
    ctc_beam_width: int = 10
    active_heads: Optional[list[str]] = None
    enable_edbu_ctc: bool = True
    catvd_granularity_filter: str = "all"  # "all" | "barkseq" | "barkunit"
    use_clean_filter: bool = False
    mask_edbu_on_crop: bool = True
    batch_size: int = 16
    grad_accum: int = 2
    epochs: int = 15
    backbone_lr: float = 3e-5
    head_lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    precision: str = "bf16"  # "bf16" | "fp16" | "fp32"
    num_workers: int = 2
    max_duration_sec: float = 6.0
    sampler_temperature: float = 0.5
    max_epoch_samples: Optional[int] = None
    max_val_samples: Optional[int] = None
    length_bucket: bool = True
    class_weight_power: float = 0.5
    class_weight_max: float = 5.0
    seed: int = 42
    head_loss_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "edbu_ctc": 1.0,
            "activity": 1.2,
            "environment": 0.7,
            "arousal": 1.1,
            "valence": 1.1,
            "breed": 0.6,
            "age_group": 0.6,
        }
    )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class TTSConfig:
    profile: str = "auto"
    encodec_model_name: str = "facebook/encodec_24khz"
    bandwidth: float = 3.0
    num_codebooks: int = 4
    codebook_size: int = 1024
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_mult: float = 2.667
    dropout: float = 0.1
    max_seq_len: int = 384
    max_audio_frames: int = 300  # 4.0s at 75 Hz
    batch_size: int = 32
    grad_accum: int = 1
    epochs: int = 25
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_ratio: float = 0.08
    max_grad_norm: float = 1.0
    precision: str = "bf16"
    num_workers: int = 2
    cond_drop_prob: float = 0.15
    full_uncond_prob: float = 0.10
    min_new_tokens: int = 55
    repetition_penalty: float = 1.05
    balance_conditions: bool = False
    sample_every_epochs: int = 5
    seed: int = 42
    codebook_weights: tuple[float, ...] = (1.5, 1.0, 0.8, 0.6)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class DiscoveryConfig:
    backbone_name: str = "microsoft/wavlm-base-plus"
    backbone_type: str = "wavlm"
    max_samples: int = 8000
    n_clusters: int = 64
    batch_size: int = 16
    max_duration_sec: float = 4.0
    seed: int = 42


@dataclass
class MultimodalConfig:
    profile: str = "auto"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    vision_type: str = "clip"  # "clip" | "dummy"
    audio_dim: int = 768
    vision_dim: int = 512
    motion_dim: int = 213
    d_model: int = 256
    n_layers: int = 2
    n_heads: int = 8
    dropout: float = 0.15
    window_sec: float = 4.0
    hop_sec: float = 2.0
    video_fps: float = 2.0
    motion_fps: float = 10.0
    motion_drop_prob: float = 0.35
    vision_drop_prob: float = 0.20
    pos_weight_cap: float = 5.0
    zero_shot_fusion_weight: float = 0.55
    batch_size: int = 32
    epochs: int = 25
    lr: float = 3e-4
    weight_decay: float = 0.02
    warmup_ratio: float = 0.10
    max_grad_norm: float = 1.0
    precision: str = "bf16"
    num_workers: int = 2
    seed: int = 42

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def get_multimodal_config(profile: str = "auto") -> MultimodalConfig:
    """Return MultimodalConfig tuned for the detected or requested GPU profile."""
    p = resolve_profile(profile)
    if p == "h100_xl":
        return MultimodalConfig(
            profile="h100_xl",
            clip_model_name="google/siglip-base-patch16-224",
            vision_type="siglip",
            audio_dim=1024,
            vision_dim=768,
            d_model=512,
            n_layers=4,
            n_heads=8,
            batch_size=64,
            epochs=35,
            lr=2.5e-4,
            precision="bf16",
            num_workers=2,
            pos_weight_cap=5.0,
            zero_shot_fusion_weight=0.55,
        )
    if p == "a100_xl":
        return MultimodalConfig(
            profile="a100_xl",
            clip_model_name="google/siglip-base-patch16-224",
            vision_type="siglip",
            audio_dim=1024,
            vision_dim=768,
            d_model=512,
            n_layers=4,
            n_heads=8,
            batch_size=64,
            epochs=35,
            lr=2.5e-4,
            precision="bf16",
            num_workers=2,
            pos_weight_cap=5.0,
            zero_shot_fusion_weight=0.55,
        )
    if p == "l4_xl":
        return MultimodalConfig(
            profile="l4_xl",
            clip_model_name="google/siglip-base-patch16-224",
            vision_type="siglip",
            audio_dim=1024,
            vision_dim=768,
            d_model=512,
            n_layers=4,
            n_heads=8,
            batch_size=32,
            epochs=35,
            lr=2.5e-4,
            precision="bf16",
            num_workers=2,
            pos_weight_cap=5.0,
            zero_shot_fusion_weight=0.55,
        )
    if p in ("h100", "a100"):
        return MultimodalConfig(profile="a100", batch_size=64, epochs=30, precision="bf16", num_workers=2)
    if p == "l4":
        return MultimodalConfig(profile="l4", batch_size=32, epochs=25, precision="bf16", num_workers=2)
    if p == "t4":
        return MultimodalConfig(profile="t4", batch_size=16, epochs=25, precision="fp16", num_workers=2)
    if p == "smoke":
        return MultimodalConfig(
            profile="smoke",
            vision_type="dummy",
            d_model=64,
            n_layers=1,
            n_heads=4,
            batch_size=4,
            epochs=2,
            precision="fp32",
            num_workers=0,
        )
    return MultimodalConfig(profile="cpu", d_model=128, n_layers=2, n_heads=4, batch_size=8, epochs=5, precision="fp32", num_workers=0)


def detect_gpu_profile() -> str:
    """Detect optimal compute profile based on available CUDA VRAM."""
    try:
        import torch

        if not torch.cuda.is_available():
            return "cpu"
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        if vram_gb >= 70.0:
            return "h100"
        if vram_gb >= 35.0:
            return "a100"
        if vram_gb >= 20.0:
            return "l4"
        return "t4"
    except Exception:
        return "cpu"


def resolve_profile(profile: str) -> str:
    p = profile.lower().strip()
    if p == "auto":
        return detect_gpu_profile()
    return p


def get_stt_config(profile: str = "auto") -> STTConfig:
    """Return STTConfig tuned for the detected or requested GPU profile."""
    p = resolve_profile(profile)
    if p == "h100_xl":
        return STTConfig(
            profile="h100_xl",
            backbone_name="microsoft/wavlm-large",
            hidden_size=1024,
            neck_dim=768,
            neck_layers=3,
            neck_heads=8,
            unfreeze_top_k_layers=8,
            gradient_checkpointing=True,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=1.0,
            sampler_temperature=0.35,
            batch_size=32,
            grad_accum=1,
            epochs=12,
            backbone_lr=2e-5,
            head_lr=2.5e-4,
            precision="bf16",
            num_workers=4,
            head_loss_weights={
                "edbu_ctc": 2.0,
                "activity": 1.3,
                "environment": 0.7,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "a100_xl":
        return STTConfig(
            profile="a100_xl",
            backbone_name="microsoft/wavlm-large",
            hidden_size=1024,
            neck_dim=768,
            neck_layers=3,
            neck_heads=8,
            unfreeze_top_k_layers=8,
            gradient_checkpointing=True,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=1.0,
            sampler_temperature=0.35,
            batch_size=16,
            grad_accum=2,
            epochs=12,
            backbone_lr=2e-5,
            head_lr=2.5e-4,
            precision="bf16",
            num_workers=4,
            head_loss_weights={
                "edbu_ctc": 2.0,
                "activity": 1.3,
                "environment": 0.7,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "l4_xl":
        return STTConfig(
            profile="l4_xl",
            backbone_name="microsoft/wavlm-large",
            hidden_size=1024,
            neck_dim=768,
            neck_layers=3,
            neck_heads=8,
            unfreeze_top_k_layers=6,
            gradient_checkpointing=True,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=1.0,
            sampler_temperature=0.35,
            batch_size=8,
            grad_accum=4,
            epochs=10,
            backbone_lr=2e-5,
            head_lr=2.5e-4,
            precision="bf16",
            num_workers=2,
            head_loss_weights={
                "edbu_ctc": 2.0,
                "activity": 1.3,
                "environment": 0.7,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p in ("h100", "a100"):
        return STTConfig(
            profile="a100",
            batch_size=32,
            grad_accum=1,
            epochs=15,
            unfreeze_top_k_layers=4,
            precision="bf16",
            num_workers=4,
        )
    if p == "l4":
        return STTConfig(
            profile="l4",
            batch_size=16,
            grad_accum=2,
            epochs=15,
            unfreeze_top_k_layers=4,
            precision="bf16",
            num_workers=2,
        )
    if p == "t4":
        return STTConfig(
            profile="t4",
            batch_size=8,
            grad_accum=4,
            epochs=12,
            unfreeze_top_k_layers=2,
            label_smoothing=0.05,
            blank_penalty=1.0,
            sampler_temperature=0.35,
            precision="fp16",
            num_workers=2,
            head_loss_weights={
                "edbu_ctc": 2.0,
                "activity": 1.3,
                "environment": 0.7,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "v3_a100_wavlm_base":
        return STTConfig(
            profile="v3_a100_wavlm_base",
            backbone_name="microsoft/wavlm-base-plus",
            backbone_type="wavlm",
            hidden_size=768,
            neck_dim=512,
            neck_layers=2,
            neck_heads=8,
            unfreeze_top_k_layers=4,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=0.8,
            ctc_blank_bias_init=-1.5,
            ctc_upsample_factor=2,
            spec_augment=True,
            ctc_decode_mode="beam",
            ctc_beam_width=10,
            use_clean_filter=True,
            mask_edbu_on_crop=True,
            sampler_temperature=0.35,
            batch_size=32,
            grad_accum=1,
            epochs=12,
            max_val_samples=3000,
            backbone_lr=3e-5,
            head_lr=3e-4,
            precision="bf16",
            num_workers=4,
            head_loss_weights={
                "edbu_ctc": 2.0,
                "activity": 1.3,
                "environment": 0.7,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "v3_a100_wavlm_large":
        return STTConfig(
            profile="v3_a100_wavlm_large",
            backbone_name="microsoft/wavlm-large",
            backbone_type="wavlm",
            hidden_size=1024,
            neck_dim=768,
            neck_layers=3,
            neck_heads=8,
            unfreeze_top_k_layers=8,
            gradient_checkpointing=True,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=0.8,
            ctc_blank_bias_init=-1.5,
            ctc_upsample_factor=2,
            spec_augment=True,
            ctc_decode_mode="beam",
            ctc_beam_width=10,
            use_clean_filter=True,
            mask_edbu_on_crop=True,
            sampler_temperature=0.35,
            batch_size=16,
            grad_accum=2,
            epochs=12,
            max_val_samples=3000,
            backbone_lr=2e-5,
            head_lr=2.5e-4,
            precision="bf16",
            num_workers=4,
            head_loss_weights={
                "edbu_ctc": 2.0,
                "activity": 1.3,
                "environment": 0.7,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "v3_a100_aves":
        return STTConfig(
            profile="v3_a100_aves",
            backbone_name="aves-base-bio",
            backbone_type="aves",
            hidden_size=768,
            neck_dim=512,
            neck_layers=2,
            neck_heads=8,
            unfreeze_top_k_layers=4,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=0.8,
            ctc_blank_bias_init=-1.5,
            ctc_upsample_factor=2,
            spec_augment=True,
            ctc_decode_mode="beam",
            ctc_beam_width=10,
            use_clean_filter=True,
            mask_edbu_on_crop=True,
            sampler_temperature=0.35,
            batch_size=32,
            grad_accum=1,
            epochs=12,
            max_val_samples=3000,
            backbone_lr=3e-5,
            head_lr=3e-4,
            precision="bf16",
            num_workers=4,
            head_loss_weights={
                "edbu_ctc": 2.0,
                "activity": 1.3,
                "environment": 0.7,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "v3_l4_wavlm_base":
        return STTConfig(
            profile="v3_l4_wavlm_base",
            backbone_name="microsoft/wavlm-base-plus",
            backbone_type="wavlm",
            hidden_size=768,
            neck_dim=512,
            neck_layers=2,
            neck_heads=8,
            unfreeze_top_k_layers=4,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=0.8,
            ctc_blank_bias_init=-1.5,
            ctc_upsample_factor=2,
            spec_augment=True,
            ctc_decode_mode="beam",
            ctc_beam_width=10,
            use_clean_filter=True,
            mask_edbu_on_crop=True,
            sampler_temperature=0.35,
            batch_size=16,
            grad_accum=2,
            epochs=12,
            max_val_samples=3000,
            backbone_lr=3e-5,
            head_lr=3e-4,
            precision="bf16",
            num_workers=2,
            head_loss_weights={
                "edbu_ctc": 2.0,
                "activity": 1.3,
                "environment": 0.7,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "v3_t4_wavlm_base":
        return STTConfig(
            profile="v3_t4_wavlm_base",
            backbone_name="microsoft/wavlm-base-plus",
            backbone_type="wavlm",
            hidden_size=768,
            neck_dim=512,
            neck_layers=2,
            neck_heads=8,
            unfreeze_top_k_layers=4,
            gradient_checkpointing=True,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=0.8,
            ctc_blank_bias_init=-2.0,
            ctc_upsample_factor=2,
            spec_augment=True,
            ctc_decode_mode="beam",
            ctc_beam_width=10,
            use_clean_filter=True,
            mask_edbu_on_crop=True,
            sampler_temperature=0.35,
            length_bucket=True,
            class_weight_power=0.75,
            class_weight_max=8.0,
            batch_size=16,
            grad_accum=2,
            epochs=8,
            max_val_samples=3000,
            backbone_lr=4e-5,
            head_lr=5e-4,
            precision="fp16",
            num_workers=2,
            head_loss_weights={
                "edbu_ctc": 3.0,
                "activity": 1.3,
                "environment": 1.1,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "v3_t4_aves":
        return STTConfig(
            profile="v3_t4_aves",
            backbone_name="aves-base-bio",
            backbone_type="aves",
            hidden_size=768,
            neck_dim=512,
            neck_layers=2,
            neck_heads=8,
            unfreeze_top_k_layers=4,
            gradient_checkpointing=False,
            label_smoothing=0.05,
            ema_decay=0.999,
            blank_penalty=0.8,
            ctc_blank_bias_init=-2.0,
            ctc_upsample_factor=2,
            spec_augment=True,
            ctc_decode_mode="beam",
            ctc_beam_width=10,
            use_clean_filter=True,
            mask_edbu_on_crop=True,
            sampler_temperature=0.35,
            length_bucket=True,
            class_weight_power=0.75,
            class_weight_max=8.0,
            batch_size=16,
            grad_accum=2,
            epochs=8,
            max_val_samples=3000,
            backbone_lr=4e-5,
            head_lr=5e-4,
            precision="fp16",
            num_workers=2,
            head_loss_weights={
                "edbu_ctc": 3.0,
                "activity": 1.3,
                "environment": 1.1,
                "arousal": 1.2,
                "valence": 1.2,
                "breed": 0.6,
                "age_group": 0.6,
            },
        )
    if p == "v3_smoke":
        return STTConfig(
            profile="v3_smoke",
            backbone_type="dummy",
            neck_dim=128,
            neck_layers=1,
            neck_heads=4,
            label_smoothing=0.05,
            ema_decay=0.95,
            blank_penalty=0.8,
            ctc_blank_bias_init=-1.5,
            spec_augment=True,
            ctc_decode_mode="beam",
            ctc_beam_width=5,
            use_clean_filter=True,
            mask_edbu_on_crop=True,
            batch_size=4,
            grad_accum=1,
            epochs=2,
            unfreeze_top_k_layers=1,
            precision="fp32",
            num_workers=0,
            max_duration_sec=2.0,
        )
    if p == "smoke":
        return STTConfig(
            profile="smoke",
            backbone_type="dummy",
            neck_dim=128,
            neck_layers=1,
            neck_heads=4,
            batch_size=4,
            grad_accum=1,
            epochs=2,
            unfreeze_top_k_layers=1,
            precision="fp32",
            num_workers=0,
            max_duration_sec=2.0,
        )
    return STTConfig(
        profile="cpu",
        batch_size=4,
        grad_accum=1,
        epochs=3,
        unfreeze_top_k_layers=2,
        precision="fp32",
        num_workers=0,
    )


def get_tts_config(profile: str = "auto") -> TTSConfig:
    """Return TTSConfig tuned for the detected or requested GPU profile."""
    p = resolve_profile(profile)
    if p == "h100_xl":
        return TTSConfig(
            profile="h100_xl",
            d_model=768,
            n_layers=16,
            n_heads=12,
            batch_size=64,
            grad_accum=1,
            epochs=30,
            lr=2.5e-4,
            precision="bf16",
            num_workers=4,
            min_new_tokens=55,
            repetition_penalty=1.05,
            balance_conditions=True,
        )
    if p == "a100_xl":
        return TTSConfig(
            profile="a100_xl",
            d_model=768,
            n_layers=16,
            n_heads=12,
            batch_size=32,
            grad_accum=2,
            epochs=30,
            lr=2.5e-4,
            precision="bf16",
            num_workers=4,
            min_new_tokens=55,
            repetition_penalty=1.05,
            balance_conditions=True,
        )
    if p == "l4_xl":
        return TTSConfig(
            profile="l4_xl",
            d_model=640,
            n_layers=12,
            n_heads=10,
            batch_size=24,
            grad_accum=2,
            epochs=25,
            lr=2.5e-4,
            precision="bf16",
            num_workers=2,
            min_new_tokens=55,
            repetition_penalty=1.05,
            balance_conditions=True,
        )
    if p in ("h100", "a100"):
        return TTSConfig(
            profile="a100",
            d_model=512,
            n_layers=8,
            n_heads=8,
            batch_size=64,
            grad_accum=1,
            epochs=25,
            precision="bf16",
            num_workers=4,
        )
    if p == "l4":
        return TTSConfig(
            profile="l4",
            d_model=512,
            n_layers=8,
            n_heads=8,
            batch_size=32,
            grad_accum=2,
            epochs=25,
            precision="bf16",
            num_workers=2,
        )
    if p == "t4":
        return TTSConfig(
            profile="t4",
            d_model=384,
            n_layers=6,
            n_heads=6,
            batch_size=32,
            grad_accum=1,
            epochs=20,
            precision="fp16",
            num_workers=2,
            balance_conditions=True,
            min_new_tokens=55,
            repetition_penalty=1.05,
        )
    if p == "smoke":
        return TTSConfig(
            profile="smoke",
            d_model=64,
            n_layers=2,
            n_heads=4,
            max_seq_len=128,
            max_audio_frames=40,
            batch_size=4,
            grad_accum=1,
            epochs=2,
            precision="fp32",
            num_workers=0,
            sample_every_epochs=100,
        )
    return TTSConfig(
        profile="cpu",
        d_model=256,
        n_layers=4,
        n_heads=4,
        batch_size=8,
        grad_accum=1,
        epochs=5,
        precision="fp32",
        num_workers=0,
    )
