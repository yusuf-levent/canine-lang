# CanineLang 🐕🎙️

**Çok Görevli Köpek Sesi Anlama (STT), Üç Modlu Görüntü + 3D İskelet + Ses Eğitimi (Tri-Modal InterPet4D), Koşullu Nöral Codec Üretimi (TTS) ve Öz-Gözetimli Ses Keşfi (SSL Discovery)**

[![Open Full Pipeline in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusuf-levent/canine-lang/blob/main/notebooks/01_full_pipeline_colab.ipynb)
[![Open Inference Demo in Colab](https://img.shields.io/badge/Colab-Inference%20Demo-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/yusuf-levent/canine-lang/blob/main/notebooks/02_inference_demo_colab.ipynb)

CanineLang is an end-to-end bioacoustics research and engineering pipeline designed specifically for **Google Colab Pro (A100 / L4 / T4)** with Drive-safe atomic checkpointing and auto-resume. It unifies three public Hugging Face canine datasets into a single speaker-disjoint multi-task training suite — solving key gaps left by single-task prior work.

---

## Neden Köpekler ve Hangi Eksikleri Çözdük? (Prior-Work Gap Analysis)

| Önceki Çalışmalardaki Eksik | CanineLang Çözümü |
| --- | --- |
| Tek görevli sınıflandırıcılar (sadece ırk **veya** sadece duygu) | Tek paylaşımlı **WavLM-Base+** omurgası üzerinde **7 ortak başlık**: `EDBU CTC`, `activity`, `environment`, `arousal`, `valence`, `breed`, `age_group` |
| Veri sızıntısı (aynı köpek hem train hem testte) | CATVD için katı **`dog_id` bazlı stratified speaker-disjoint split** (%80/%10/%10, 0 çakışma assertion'ı) |
| Gürültülü VLM etiketleri & CSV yazım hataları | BpAE `environement` / `environment` savunmacı okuma, büyük/küçük harf normalizasyonu ve VLM halüsinasyonlarını (`Mid-Union Sled Ha`, `garage`) `-100` maskeleme |
| Sadece "anlama", "geri konuşma" (TTS) yok | **EnCodec 24 kHz (4 codebook, 3.0 kbps)** üzerinde **RoPE + RMSNorm + SwiGLU Delay-Pattern Decoder Transformer (CFG)** |
| Sentetik sesin kalitesini objektif ölçme eksikliği | **TTS → STT Round-Trip Cycle Consistency** değerlendirmesi (üretilen sesi kendi STT modelimize geri dinletip doğrulama) |
| Sadece ses — hareket/bağlam bağlantısı kopuk | **Gerçek Tri-Modal Eğitim (`InterPet4D`)**: **Ses (WavLM) + RGB Görüntü (CLIP ViT-B/32) + 3D Köpek İskeleti (SMAL)** üzerinde çift yönlü Cross-Attention + CLIP-stili simetrik InfoNCE + Modality Dropout (telefon videosunda 3D mocap olmadan da çalışır!) |
| Colab oturum kopmaları | Atomik `latest.pt` / `best.pt` yazma + tek komutla `--resume` |

---

## Kullanılan Veri Setleri (Hugging Face — Tamamı Açık & Erişim Kapısız)

1. **`ArlingtonCL2/Canine-Age-Transition-Vocalization-Dataset` (CATVD, ~3.8 GB)**: 79,142 Bark Unit / 55,370 Bark Sequence, 125 `dog_id`, 6 ırk, 5 yaş grubu, 15 EDBU fonetik birimi (`0..14`).
2. **`ArlingtonCL2/Barkopedia_Dog_Act_Env` (BpAE, ~609 MB)**: 12,480 train + 500 val ses kaydı, 8 aktivite/niyet ve 7 normalize ortam etiketi.
3. **`ArlingtonCL2/BarkopediaDogEmotionClassification_Data` (EmotionalCanines, 1,200 klip)**: Husky ve Shiba için konuşmacı-ayrık Arousal (`low`/`medium`/`high`) ve Valence (`negative`/`neutral`/`positive`).
4. **`ohicarip/interpet4d` (InterPet4D, ~6.4 GB)**: 228 senkronize klip (13 köpek): `interpet_audio/*.mp3` + tek açı **`sync_ego_cam.mp4` RGB video** (10 gereksiz stüdyo kamerası atlanır!) + **`cleanup_smal` 3D köpek iskeleti** (213D) + `pet_npy` 20-eklem 3D poz + insan onaylı 228 İngilizce davranış açıklaması.

> **Not:** `DogSpeak_Dataset` ile `CATVD` arasında bireysel köpek çakışması riski olduğundan, eğitimde çakışmasız **CATVD** tek ana fonetik kaynak olarak kullanılmıştır.

---

## Mimari Özeti

```text
                ┌───────────────────────────────────────────────────────┐
  16kHz Audio ─►│ WavLM-Base+ (Top-K Unfrozen) + SUPERB Layer Pooling   │
                └──────────────────────────┬────────────────────────────┘
                                           │
                   ┌───────────────────────┴───────────────────────┐
                   ▼                                               ▼
       2-Layer Transformer Neck                       Attentive Stats Pooling
                   │                                               │
            EDBU CTC Head (16)              ┌──────────────────────┼──────────────────────┐
          (0..14 fonetik birim)          Activity (8)        Environment (7)        Arousal (3)
                                         Valence (3)           Breed (6)           Age Group (5)

  [breed, age, activity, arousal, valence, EDBU]
                   │
                   ▼
     CanineCodecLM (~28M params: RoPE, RMSNorm, SwiGLU, Delay Pattern, CFG)
                   │
                   ▼
     EnCodec 24 kHz Decoder (4 codebooks, 3.0 kbps) ─► Sentetik Köpek Sesi (WAV)
```

---

## Google Colab Pro Tahmini Eğitim Süreleri

| GPU Profili | VRAM | STT (15 ep) | Tri-Modal (InterPet4D) | Token + TTS (25 ep) | Toplam |
| --- | --- | --- | --- | --- | --- |
| **A100** | 40 GB | ~20–30 dk | **~10–15 dk** | ~25–35 dk | **~55–80 dk** |
| **L4** | 24 GB | ~40–55 dk | **~15–22 dk** | ~45–60 dk | **~100–135 dk** |
| **T4** | 16 GB | ~90–120 dk | **~25–35 dk** | ~85–115 dk | **~3.5–4.5 saat** |

---

## Hızlı Başlangıç (Google Colab Pro — 3 Adım)

1. Yukarıdaki **Open in Colab** butonuna tıklayın (`notebooks/01_full_pipeline_colab.ipynb`).
2. Menüden **Runtime → Change runtime type → A100 GPU** (veya L4/T4) seçin.
3. **Runtime → Run all** deyin. İlk hücre Google Drive'ı bağlar; oturum kapanırsa tekrar çalıştırdığınızda kaldığı epoch'tan otomatik devam eder.

---

## Lokal CLI Kullanımı

```bash
pip install -e ".[audio,app,dev]"

# 1. Veri indirme & birleştirme
canine-prepare --data-dir ./data

# 2. SSL gizli bağlantı keşfi (K-Means, Zipf, bigram geçişleri)
canine-discover --manifest ./data/manifest.csv --out-dir ./runs/discovery

# 3. Çok görevli STT eğitimi
canine-train-stt --manifest ./data/manifest.csv --out-dir ./runs/stt --profile auto --resume

# 4. Çok Modlu (Ses + RGB Video CLIP + 3D Köpek İskeleti) InterPet4D eğitimi
canine-prepare-interpet --data-dir ./data
canine-extract-mm --manifest ./data/interpet_manifest.csv --out-dir ./data/mm_features --stt-ckpt ./runs/stt/best.pt
canine-train-mm --features-dir ./data/mm_features --out-dir ./runs/mm --profile auto --resume

# 5. EnCodec token çıkarma & koşullu TTS eğitimi
canine-extract-tokens --manifest ./data/manifest.csv --out-dir ./data/tts_tokens
canine-train-tts --tokens-dir ./data/tts_tokens --out-dir ./runs/tts --profile auto --resume

# 6. Değerlendirme (STT + Round-Trip TTS→STT)
canine-eval --manifest ./data/manifest.csv --stt-ckpt ./runs/stt/best.pt --tts-ckpt ./runs/tts/best.pt --out-dir ./runs/eval

# 7. Gradio Web Arayüzü
canine-app --stt-ckpt ./runs/stt/best.pt --mm-ckpt ./runs/mm/best.pt --tts-ckpt ./runs/tts/best.pt --discovery-dir ./runs/discovery --share
```

## Testler

```bash
pytest -v
```
