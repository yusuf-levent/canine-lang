"""Evaluate Canine STT on held-out splits and run TTS -> STT round-trip consistency tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader

from canine_lang.audio_utils import save_audio
from canine_lang.data.dataset import CanineSTTDataset, collate_stt_batch
from canine_lang.models.stt_model import CanineSTTModel
from canine_lang.models.tts_model import CanineCodec, CanineCodecLM, ConditionVocab
from canine_lang.training.train_stt import evaluate_stt

DEFAULT_ROUNDTRIP_PROMPTS: List[Dict[str, str]] = [
    {"name": "husky_play", "breed": "husky", "age_group": "adult", "activity": "playing with human", "arousal": "high", "valence": "positive"},
    {"name": "gsd_alert", "breed": "german_shepherd", "age_group": "adult", "activity": "alerting to sounds", "arousal": "high", "valence": "negative"},
    {"name": "chihuahua_attention", "breed": "chihuahua", "age_group": "adult", "activity": "seeking attention", "arousal": "medium", "valence": "neutral"},
    {"name": "shiba_food", "breed": "shiba_inu", "age_group": "adult", "activity": "begging for food", "arousal": "medium", "valence": "positive"},
    {"name": "pitbull_rest", "breed": "pitbull", "age_group": "senior", "activity": "rest", "arousal": "low", "valence": "neutral"},
    {"name": "lab_toy", "breed": "labrador", "age_group": "juvenile", "activity": "playing with toy", "arousal": "high", "valence": "positive"},
]


def load_stt_from_checkpoint(ckpt_path: str | Path, device: str = "cpu") -> CanineSTTModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = CanineSTTModel(
        backbone_name=cfg.get("backbone_name", "microsoft/wavlm-base-plus"),
        backbone_type=cfg.get("backbone_type", "wavlm"),
        hidden_size=int(cfg.get("hidden_size", 768)),
        neck_dim=int(cfg.get("neck_dim", 512)),
        neck_layers=int(cfg.get("neck_layers", 2)),
        neck_heads=int(cfg.get("neck_heads", 8)),
        dropout=float(cfg.get("dropout", 0.2)),
        unfreeze_top_k_layers=0,
        label_smoothing=float(cfg.get("label_smoothing", 0.0)),
        blank_penalty=float(cfg.get("blank_penalty", 0.0)),
        ctc_blank_bias_init=float(cfg.get("ctc_blank_bias_init", 0.0)),
        spec_augment=False,
        active_heads=cfg.get("active_heads"),
        enable_edbu_ctc=bool(cfg.get("enable_edbu_ctc", True)),
        ctc_upsample_factor=int(cfg.get("ctc_upsample_factor", 1)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


def load_tts_from_checkpoint(ckpt_path: str | Path, device: str = "cpu") -> tuple[CanineCodecLM, ConditionVocab, Dict[str, object]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    vocab = ConditionVocab()
    model = CanineCodecLM(
        cond_vocab_size=vocab.size,
        num_codebooks=int(cfg.get("num_codebooks", 4)),
        d_model=int(cfg.get("d_model", 512)),
        n_layers=int(cfg.get("n_layers", 8)),
        n_heads=int(cfg.get("n_heads", 8)),
        ffn_mult=float(cfg.get("ffn_mult", 2.667)),
        dropout=float(cfg.get("dropout", 0.1)),
        max_seq_len=int(cfg.get("max_seq_len", 384)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, vocab, cfg


def run_roundtrip_eval(
    stt_model: CanineSTTModel,
    tts_model: CanineCodecLM,
    vocab: ConditionVocab,
    codec: CanineCodec,
    out_dir: Path,
    prompts: Optional[List[Dict[str, str]]] = None,
    cfg_scale: float = 2.0,
    max_new_tokens: int = 180,
    min_new_tokens: int = 55,
    repetition_penalty: float = 1.05,
    device: str = "cpu",
) -> Dict[str, object]:
    """Generate synthetic dog vocalizations from target prompts and verify via STT."""
    gallery_dir = out_dir / "roundtrip_wavs"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    prompt_list = prompts or DEFAULT_ROUNDTRIP_PROMPTS

    results: List[Dict[str, object]] = []
    match_counts = {"breed": 0, "activity": 0, "arousal": 0, "valence": 0}

    uncond_ids = torch.tensor(vocab.unconditional_ids(), dtype=torch.long, device=device)
    for p in prompt_list:
        cond_ids = torch.tensor(vocab.encode_condition(p), dtype=torch.long, device=device)
        codes = tts_model.generate(
            cond_ids=cond_ids,
            uncond_ids=uncond_ids,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            cfg_scale=cfg_scale,
            repetition_penalty=repetition_penalty,
        )
        wav = codec.decode_codes(codes)
        wav_path = gallery_dir / f"{p['name']}.wav"
        save_audio(wav_path, wav, sr=codec.sample_rate)

        pred = stt_model.predict_waveform(wav, sr=codec.sample_rate, device=device)
        hits = {}
        for field in ("breed", "activity", "arousal", "valence"):
            target = p.get(field)
            pred_label = pred[field]["label"]  # type: ignore[index]
            ok = target == pred_label
            hits[field] = ok
            if ok:
                match_counts[field] += 1

        results.append(
            {
                "name": p["name"],
                "wav_path": str(wav_path),
                "target": p,
                "predicted": {k: pred[k]["label"] for k in ("breed", "age_group", "activity", "arousal", "valence")},  # type: ignore[index]
                "confidence": {k: round(float(pred[k]["confidence"]), 3) for k in ("breed", "activity", "arousal", "valence")},  # type: ignore[index]
                "matches": hits,
            }
        )

    n = max(1, len(prompt_list))
    report = {
        "n_prompts": len(prompt_list),
        "match_rate": {k: round(v / n, 4) for k, v in match_counts.items()},
        "samples": results,
    }
    (out_dir / "roundtrip_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate Canine STT and optional TTS->STT round-trip.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--stt-ckpt", type=str, required=True)
    parser.add_argument("--tts-ckpt", type=str, default=None)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cfg-scale", type=float, default=2.0)
    args = parser.parse_args(argv)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    stt_model = load_stt_from_checkpoint(args.stt_ckpt, device=device)
    df = pd.read_csv(args.manifest, low_memory=False)

    eval_report: Dict[str, object] = {}
    for split in ("val", "test"):
        split_df = df[df["split"] == split].reset_index(drop=True)
        if split_df.empty:
            continue
        ds = CanineSTTDataset(split_df, is_train=False)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_stt_batch)
        metrics = evaluate_stt(stt_model, loader, torch.device(device))
        eval_report[split] = metrics
        print(f"[eval {split}] {metrics}")

    (out / "stt_eval_report.json").write_text(json.dumps(eval_report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.tts_ckpt:
        tts_model, vocab, tts_cfg = load_tts_from_checkpoint(args.tts_ckpt, device=device)
        codec = CanineCodec(
            model_name=str(tts_cfg.get("encodec_model_name", "facebook/encodec_24khz")),
            bandwidth=float(tts_cfg.get("bandwidth", 3.0)),
            device=device,
        )
        rt = run_roundtrip_eval(
            stt_model=stt_model,
            tts_model=tts_model,
            vocab=vocab,
            codec=codec,
            out_dir=out,
            cfg_scale=args.cfg_scale,
            min_new_tokens=int(tts_cfg.get("min_new_tokens", 55)),
            repetition_penalty=float(tts_cfg.get("repetition_penalty", 1.05)),
            device=device,
        )
        print(f"[roundtrip match_rate] {rt['match_rate']}")


if __name__ == "__main__":
    main()
