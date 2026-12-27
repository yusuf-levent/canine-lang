# CanineLang v3 — Çift Hatlı Yol Haritası (Akademik & Ürün)

Bu klasör, mevcut `canine-lang` (`v2`, commit `a38ef87`) projesini **iki bağımsız ama aynı çekirdek kodu paylaşan v3 hattına** ayırır. Her dosya tek başına başka bir AI coding agent'a verilebilecek şekilde kendi kendine yeterli (self-contained) olarak hazırlanmıştır.

---

## İki Hattın Yan Yana Özeti

| Özellik | Hat 1 — Akademik (`v3-research`) | Hat 2 — Ürün (`v3-product`) |
|---|---|---|
| **Dosya** | [01_academic_v3_research_roadmap.md](./01_academic_v3_research_roadmap.md) | [02_product_v3_app_roadmap.md](./02_product_v3_app_roadmap.md) |
| **Amaç** | Hakemli makale (arXiv / Workshop / Interspeech / ICASSP / ACM MM) | Gerçek hayatta telefondan kullanılan, keyifli, hızlı hayvan çevirmeni |
| **Önerilen Git Dalı** | `v3-research` | `v3-product` |
| **Ana Odak** | Birleşik Multi-Task STT + EDBU çözümü + `WavLM` vs `AVES`/`BEATs` yarışı + 3-seed istatistik + şartlı TTS Go/No-Go kapısı | Gerçekçi TTS + %100 kalibreli zaman çizelgeli video + doğal Türkçe yorum + canlı mikrofon/kamera + kişiselleştirme + kedi/kuş |
| **Video Modu** | Makalede opsiyonel / ikincil (kilitli `InterPet4D` yüzünden çekirdek iddia %100 ses-tabanlı ve tekrarlanabilir) | Ana ürün özelliği (kalibre SigLIP + YOLO/poz hareket + zaman damgalı altyazı) |
| **TTS Stratejisi** | Ön-eğitimli ses üretici fine-tune + FAD + 15–20 kişilik kör dinleme testi (yalnızca geçerse ana makaleye girer) | Ön-eğitimli ses üretici fine-tune + otomatik kalite kapısı (gürültülü/sessiz çıktı kullanıcıya gösterilmez) |
| **Veri & Barındırma Kaynakları** | Hugging Face, Zenodo, Figshare/Dryad/OSF, Kaggle + Google Drive / GitHub Releases | Hugging Face, Kaggle, Zenodo, Freesound + Hugging Face Spaces (ZeroGPU/CPU) / PWA |
| **GPU Stratejisi** | A100 / L4 (3-seed deney kuyruğu, tek komutluk otonom script) | A100 / L4 (tek güçlü en iyi model eğitimi) + sürekli açık düşük maliyetli demo sunucusu |
| **Başarı Kriteri** | EDBU `UER` ciddi düşüşü, `Single-Task` vs `Multi-Task` pozitif delta, 0 konuşmacı sızıntısı, otomatik LaTeX tabloları | Kulakta gerçekçi köpek sesi, `<2 sn` ses / `<8 sn` video yanıtı, 7/24 açık URL, 5 örnekle kişiselleştirme |

---

## İki Hat İçin Ortak Mühendislik ve Token-Tasarrufu Kuralları

Bu klasördeki herhangi bir yol haritasını devralan AI ajanı şu kurallara **kesinlikle** uymalıdır:

1. **Token Yakmayan Tek Komutluk Otonom Eğitim:**
   - Eğitim sırasında her 5 dakikada bir uyanıp `tqdm` logu kontrol etme.
   - Veri indirme → temizleme → eğitim → değerlendirme → yedekleme adımlarını **tek bir kesintiye dayanıklı Python scriptine** (`scripts/run_v3_research.py` veya `scripts/run_v3_product.py`) bağla.
   - Her epoch sonunda atomik checkpoint (`latest.pt`, `best.pt`) ve makine okunur durum dosyası (`experiment_state.json`) yaz; oturum koparsa sıfırdan değil kaldığı epoch/deneyden devam etsin.
   - AI ajanı eğitimi tek seferde başlatır; yalnızca işlem tamamlandığında veya hata kodu döndüğünde sonucu kontrol eder.
2. **WSL `google-colab-cli` Kuralları:**
   - WSL ikilisi: `wsl bash -lc "colab ..."`
   - `colab drivemount`, `colab repl`, `colab auth` veya çıplak `colab ssh` **asla çalıştırma** (etkileşimli TTY bekleyip kilitlenir).
   - PowerShell'den `wsl colab exec` içine stdin pipe etme; her zaman `-f /mnt/c/.../script.py --env KEY=VAL` ve uzun işlerde `--timeout 0` kullan.
   - Windows PowerShell 5.1 kullanıldığı için `&&` / `||` yerine `;` ve `$LASTEXITCODE` kontrolü yap.
   - Büyük `.pt` dosyalarını proxy üzerinden `colab upload` ile yüklemek yerine VM'de üret/indir veya Google Drive / HF / GitHub Releases kullan.
   - İş/test bittiğinde **mutlaka** `colab stop -s <oturum>` ile GPU'yu kapat (kredi yakmasın).
3. **Veri & Platform Çeşitliliği (Sadece Hugging Face'e Bağlı Kalma):**
   - **Veri:** Hugging Face'e ek olarak **Kaggle**, **Zenodo**, **Figshare / Dryad / OSF** (akademik biyoakustik), **Freesound**.
   - **Model & Yedek Barındırma:** **Google Drive**, **Kaggle Models/Datasets**, **GitHub Releases**.
4. **Dürüstlük ve Doğrulama:**
   - Hiçbir metriği uydurma; her sayıyı doğrudan diskteki `*.json` / `*.jsonl` çıktısından oku.
   - `runs_v2/` içindeki mevcut yedeklerin (`runs_v2/stt/best.pt` — `WavLM-Large`, `runs_v2/stt/best_v2_t4.pt` — T4 `WavLM-Base+`, `runs_v2/tts/best.pt`) üzerine yazma; yeni koşuları `runs_v3_research/` ve `runs_v3_product/` altında tut.

---

## Mevcut Kod Tabanı Haritası (`canine-lang`, `v2`)

- `src/canine_lang/constants.py` — EDBU/aktivite/duygu/ırk/yaş etiket şemaları
- `src/canine_lang/config.py` — GPU profil presetleri (`t4`, `l4`, `a100`, `h100`, `*_xl`)
- `src/canine_lang/audio_utils.py` — Ses okuma/yazma/yeniden örnekleme yardımcıları
- `src/canine_lang/data/prepare.py` — CATVD + BpAE + EmotionalCanines manifest hazırlama (konuşmacı-ayrık split)
- `src/canine_lang/data/dataset.py` — `CanineSTTDataset`, dengeli sampler
- `src/canine_lang/models/stt_model.py` — `CanineSTTModel` (`WavLM` + `WeightedLayerPool` + multi-task + EDBU CTC)
- `src/canine_lang/models/tts_model.py` — v2 `CanineCodecLM` (değiştirilecek sıfırdan 15M EnCodec LM)
- `src/canine_lang/models/multimodal_model.py` — `VisionFeatureExtractor` (SigLIP / CLIP; `BaseModelOutputWithPooling` düzeltmesi mevcut)
- `src/canine_lang/multimodal.py` — Video analiz ve füzyon mantığı
- `src/canine_lang/discovery.py` — SSL kümeleme, Zipf yasası, bigram geçişleri
- `src/canine_lang/training/` — `train_stt.py`, `extract_tts_tokens.py`, `train_tts.py`, `extract_mm_features.py`, `train_multimodal.py`
- `src/canine_lang/evaluation/evaluate.py` — Held-out STT ve TTS→STT round-trip değerlendirmesi
- `src/canine_lang/app.py` — 3 sekmeli Gradio web arayüzü
- `scripts/colab_v2_stage.py` — Satır tamponsuz (`PYTHONUNBUFFERED=1`) Colab çalıştırıcı örneği

---

## Başka Bir AI Ajanına Yapıştırabileceğin Hazır Başlatma Mesajları

### Hat 1 (Akademik / Makale) için:
> `c:\Users\Yusuf\Desktop\animal_translator\roadmaps\README.md` ve `c:\Users\Yusuf\Desktop\animal_translator\roadmaps\01_academic_v3_research_roadmap.md` dosyalarını oku. `v3-research` dalını aç ve Faz 0'dan başlayarak sırasıyla uygula. Eğitimleri sık sık yoklayıp token yakmak yerine tek komutluk, her epoch'u kaydeden ve kaldığı yerden devam eden `scripts/run_v3_research.py` altyapısını kur. Tüm deney sonuçlarını gerçek disk çıktılarından raporla ve `runs_v2/` yedeklerine dokunma.

### Hat 2 (Ürün / Uygulama) için:
> `c:\Users\Yusuf\Desktop\animal_translator\roadmaps\README.md` ve `c:\Users\Yusuf\Desktop\animal_translator\roadmaps\02_product_v3_app_roadmap.md` dosyalarını oku. `v3-product` dalını aç ve Faz 1'den başlayarak sırasıyla uygula. Akademik 3-seed tekrarlarıyla vakit harcama; gerçekçi TTS, %100 kalibreli zaman çizelgeli video çevirmeni, doğal Türkçe yorum, 7/24 çalışan web/mobil arayüz ve 5 örnekle kişiselleştirme özelliklerine odaklan. Eğitim gerektirirse tek komutluk kesintiye dayanıklı script kullan ve `runs_v2/` yedeklerine dokunma.
