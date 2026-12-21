"""Interactive Gradio 3-tab Web UI for CanineLang: STT, TTS, and SSL Discovery Explorer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from canine_lang.constants import (
    ACTIVITY_LABELS,
    AGE_GROUP_LABELS,
    AROUSAL_LABELS,
    BREED_LABELS,
    VALENCE_LABELS,
)
from canine_lang.evaluation.evaluate import load_stt_from_checkpoint, load_tts_from_checkpoint
from canine_lang.models.multimodal_model import VisionFeatureExtractor
from canine_lang.models.tts_model import CanineCodec
from canine_lang.multimodal import analyze_video
from canine_lang.training.train_multimodal import load_multimodal_from_checkpoint


def build_app(
    stt_ckpt: str,
    tts_ckpt: Optional[str] = None,
    mm_ckpt: Optional[str] = None,
    discovery_dir: Optional[str] = None,
    device: Optional[str] = None,
):
    import gradio as gr

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    stt_model = load_stt_from_checkpoint(stt_ckpt, device=dev)
    if stt_model.blank_penalty == 0.0:
        stt_model.blank_penalty = 1.0

    mm_model = None
    vision_ext = None
    if mm_ckpt and Path(mm_ckpt).exists():
        mm_model, mm_cfg = load_multimodal_from_checkpoint(mm_ckpt, device=dev)
        vision_ext = VisionFeatureExtractor(
            model_name=str(mm_cfg.get("clip_model_name", "google/siglip-base-patch16-224")),
            vision_type=str(mm_cfg.get("vision_type", "siglip")),
            device=dev,
        )
    else:
        # Even without InterPet4D mocap checkpoint, enable calibrated SigLIP zero-shot video grounding!
        try:
            vision_ext = VisionFeatureExtractor(
                model_name="google/siglip-base-patch16-224",
                vision_type="siglip",
                device=dev,
            )
        except Exception as exc:
            print(f"[warn] SigLIP zero-shot vision loader skipped: {exc}")

    tts_bundle = None
    if tts_ckpt and Path(tts_ckpt).exists():
        tts_model, vocab, tts_cfg = load_tts_from_checkpoint(tts_ckpt, device=dev)
        codec = CanineCodec(
            model_name=str(tts_cfg.get("encodec_model_name", "facebook/encodec_24khz")),
            bandwidth=float(tts_cfg.get("bandwidth", 3.0)),
            device=dev,
        )
        tts_bundle = (tts_model, vocab, codec, tts_cfg)

    def _predict_audio(audio_input):
        if audio_input is None:
            return "Lütfen bir ses dosyası yükleyin veya mikrofonla kaydedin.", {}
        sr, data = audio_input
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        if np.max(np.abs(arr)) > 1.5:
            arr = arr / 32768.0
        pred = stt_model.predict_waveform(arr, sr=int(sr), device=dev)
        return pred["summary_tr"], pred["activity"]["probs"]

    def _predict_video(video_path):
        if not video_path:
            return "Lütfen bir video dosyası yükleyin.", "", {}
        res = analyze_video(
            video_path,
            stt_model=stt_model,
            mm_model=mm_model,
            vision_extractor=vision_ext,
            device=dev,
        )
        beh_probs = {}
        if res.get("multimodal_prediction"):
            beh_probs = res["multimodal_prediction"]["behavior_probs"]
        return res["summary_tr"], json.dumps(res["segments"], indent=2, ensure_ascii=False), beh_probs

    def _synthesize(breed, age_group, activity, arousal, valence, edbu_text, cfg_scale, temperature, max_sec):
        if tts_bundle is None:
            return None, "TTS checkpoint yüklenmedi."
        tts_model, vocab, codec, tts_cfg = tts_bundle
        meta = {
            "breed": breed,
            "age_group": age_group,
            "activity": activity,
            "arousal": arousal,
            "valence": valence,
            "edbu_collapsed": edbu_text,
        }
        c_ids = torch.tensor(vocab.encode_condition(meta), dtype=torch.long, device=dev)
        u_ids = torch.tensor(vocab.unconditional_ids(), dtype=torch.long, device=dev)
        max_tokens = int(round(float(max_sec) * 75.0))
        codes = tts_model.generate(
            cond_ids=c_ids,
            uncond_ids=u_ids,
            max_new_tokens=max_tokens,
            min_new_tokens=int(tts_cfg.get("min_new_tokens", 55)),
            temperature=float(temperature),
            cfg_scale=float(cfg_scale),
            repetition_penalty=float(tts_cfg.get("repetition_penalty", 1.05)),
        )
        wav = codec.decode_codes(codes)
        check = stt_model.predict_waveform(wav, sr=codec.sample_rate, device=dev)
        verify_text = f"**Round-Trip STT Doğrulaması:**\n\n{check['summary_tr']}"
        return (codec.sample_rate, wav), verify_text

    disc_metrics_text = "Discovery klasörü belirtilmedi."
    pca_img = None
    zipf_img = None
    if discovery_dir and Path(discovery_dir).exists():
        ddir = Path(discovery_dir)
        mpath = ddir / "discovery_metrics.json"
        if mpath.exists():
            disc_metrics_text = mpath.read_text(encoding="utf-8")
        if (ddir / "cluster_map_pca.png").exists():
            pca_img = str(ddir / "cluster_map_pca.png")
        if (ddir / "zipf_and_transitions.png").exists():
            zipf_img = str(ddir / "zipf_and_transitions.png")

    with gr.Blocks(title="CanineLang — Köpek Dili STT & TTS") as demo:
        gr.Markdown(
            "# 🐕 CanineLang — Çok Görevli Köpek Sesi Anlama (STT), Üretme (TTS) & SSL Keşfi\n"
            "v2 (WavLM + EDBU CTC + 6 Başlık | SigLIP Video Grounding | Dengelenmiş EnCodec 24 kHz TTS)"
        )

        with gr.Tab("1. Köpek STT (Ses & Video Çevirmeni)"):
            with gr.Row():
                audio_in = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Köpek Sesi")
                with gr.Column():
                    stt_text = gr.Markdown(label="Türkçe Çeviri / Yorum")
                    stt_probs = gr.Label(label="Aktivite / Niyet Olasılıkları", num_top_classes=5)
            audio_btn = gr.Button("Sesi Analiz Et", variant="primary")
            audio_btn.click(_predict_audio, inputs=[audio_in], outputs=[stt_text, stt_probs])

            gr.Markdown("### 🎥 Çok Modlu Video Analizi (Ses + SigLIP Zero-Shot Görüntü & Hareket Analizi)")
            video_in = gr.Video(label="Köpek Videosu")
            video_btn = gr.Button("Videoyu Analiz Et", variant="primary")
            with gr.Row():
                vid_summary = gr.Markdown()
                vid_beh_probs = gr.Label(label="Öğrenilmiş Davranış Olasılıkları (Audio+RGB)", num_top_classes=5)
            vid_json = gr.Code(label="Zaman Damgalı Segmentler", language="json")
            video_btn.click(_predict_video, inputs=[video_in], outputs=[vid_summary, vid_json, vid_beh_probs])

        with gr.Tab("2. Köpek TTS (Sentetik Ses Üretici + Doğrulama)"):
            with gr.Row():
                breed_dd = gr.Dropdown(BREED_LABELS, value="husky", label="Irk")
                age_dd = gr.Dropdown(AGE_GROUP_LABELS, value="adult", label="Yaş Grubu")
                act_dd = gr.Dropdown(ACTIVITY_LABELS, value="playing with human", label="Aktivite / Niyet")
            with gr.Row():
                aro_dd = gr.Dropdown(AROUSAL_LABELS, value="high", label="Enerji (Arousal)")
                val_dd = gr.Dropdown(VALENCE_LABELS, value="positive", label="Duygu (Valence)")
                edbu_tb = gr.Textbox(value="", placeholder="Opsiyonel EDBU, ör: 0 1 3 1", label="EDBU İpucu")
            with gr.Row():
                cfg_sl = gr.Slider(1.0, 5.0, value=2.0, step=0.1, label="CFG Scale")
                temp_sl = gr.Slider(0.2, 1.5, value=0.9, step=0.05, label="Temperature")
                dur_sl = gr.Slider(0.5, 3.5, value=2.0, step=0.25, label="Maks. Süre (sn)")
            gen_btn = gr.Button("Köpek Sesi Üret", variant="primary")
            gen_audio = gr.Audio(label="Üretilen Ses (24 kHz)")
            gen_verify = gr.Markdown()
            gen_btn.click(
                _synthesize,
                inputs=[breed_dd, age_dd, act_dd, aro_dd, val_dd, edbu_tb, cfg_sl, temp_sl, dur_sl],
                outputs=[gen_audio, gen_verify],
            )

        with gr.Tab("3. SSL Keşif Gezgini"):
            gr.Markdown("Öz-gözetimli WavLM vektör uzayı kümeleri, Zipf dağılımı ve bigram geçişleri.")
            with gr.Row():
                gr.Image(value=pca_img, label="PCA Küme Haritası")
                gr.Image(value=zipf_img, label="Zipf Yasası & Bigram Matrisi")
            gr.Code(value=disc_metrics_text, language="json", label="Discovery Metrikleri")

    return demo


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Launch CanineLang Gradio web app.")
    parser.add_argument("--stt-ckpt", type=str, required=True)
    parser.add_argument("--tts-ckpt", type=str, default=None)
    parser.add_argument("--mm-ckpt", type=str, default=None)
    parser.add_argument("--discovery-dir", type=str, default=None)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    demo = build_app(
        stt_ckpt=args.stt_ckpt,
        tts_ckpt=args.tts_ckpt,
        mm_ckpt=args.mm_ckpt,
        discovery_dir=args.discovery_dir,
    )
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
