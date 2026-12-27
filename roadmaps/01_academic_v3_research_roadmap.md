# CanineLang v3-Research — Akademik / Yayına Hazır Makale Yol Haritası

> **Bağlam:** Önce [README.md](./README.md) dosyasındaki ortak kuralları ve kod tabanı haritasını oku.
> **Git Dalı:** `v3-research` (mevcut `main` / `a38ef87` üzerinden dallandır)
> **Çıktı Klasörü:** `runs_v3_research/` (`runs_v2/` yedeklerine **dokunma**)

---

## 1. Niyet, Bilimsel Tez ve Hedef Yayınlar

### Temel Amaç
*"Köpek havlamasını sınıflandırdım"* gibi basit bir görev yerine, literatürdeki gerçek bir boşluğu kapatan, hakem karşısında savunulabilir ve **%100 tekrarlanabilir (reproducible)** bir bilimsel katkı üretmek.

### Ana Araştırma Hipotezi (Bilimsel İddia)
> **Birleşik Köpek Biyoakustiği (Unified Canine Bioacoustics):** Köpek seslerindeki **fonetik birim dizisi (EDBU)** ile **semantik bağlamı (aktivite, ortam, uyarılma/arousal, duygu/valence, ırk, yaş)** tek bir çok görevli modelde ortak eğitmek; görevleri tek tek eğitmeye göre konuşmacı-ayrık (hiç görülmemiş köpek) test setinde genelleme performansını anlamlı biçimde artırır. İkinci olarak, **insan konuşma ön-eğitimli modeller (`WavLM`)** ile **doğa/hayvan sesi ön-eğitimli modeller (`AVES` / `BEATs`)** aynı katı protokolde kıyaslanarak türler-arası transfer avantajı ölçülür. Üçüncü olarak (Go/No-Go şartlı), temizlenmiş köpek sesleri üzerinde fine-tune edilen **koşullu ses sentezleyicisi** Round-Trip tutarlılığı, FAD ve kör dinleme testiyle değerlendirilir.

### Hedef Yayın Merdiveni
1. **Tier 1 (Hızlı & Gerçekçi İlk Hedef):**
   - **arXiv Preprint** + açık kaynak kod/deney tabloları/demo sayfası
   - **Barkopedia Challenge & Workshop** (IJCAI / ACM MM) veya **AI for Bioacoustics / Animal Communication Workshop** (NeurIPS / ICML / ACL)
2. **Tier 2 (Tam Deney Seti ve Güçlü Sonuçlarla Ana Konferans):**
   - **Interspeech** veya **ICASSP** (4–5 sayfa ses/biyoakustik konferansı)
   - **ACM Multimedia (ACM MM)**

---

## 2. Mevcut v2 Başlangıç Noktası ve Kapatılacak 4 Hakem Açığı

Gerçek `v2` ölçümleri ([stt_eval_report.json](../runs_v2/eval/stt_eval_report.json) ve [roundtrip_report.json](../runs_v2/eval/roundtrip_report.json)):

- **v2 STT Val (8 epoch, T4 `WavLM-Base+`):**
  - `mean_macro_f1 = 0.2609` | `composite_score = 0.1998`
  - `activity_macro_f1 = 0.1962` (`acc = 0.2300`) | `environment_macro_f1 = 0.2452` (`acc = 0.7980`)
  - `arousal_macro_f1 = 0.4544` (`acc = 0.4550`) | `valence_macro_f1 = 0.3340` (`acc = 0.3350`)
  - `breed_macro_f1 = 0.1752` (`acc = 0.2700`) | `age_group_macro_f1 = 0.1602` (`acc = 0.2112`)
  - **`edbu_uer = 0.9833` (kritik açık)**
- **v2 STT Test (yalnızca konuşmacı-ayrık CATVD):**
  - `breed_macro_f1 = 0.2258` (`acc = 0.3151`) | `age_group_macro_f1 = 0.1340` (`acc = 0.2299`) | **`edbu_uer = 0.9887`**
- **v2 TTS (sıfırdan 15M EnCodec LM, 8 epoch):**
  - `val_loss = 4.2436`, `cb0_acc = 0.1891`
  - Round-trip: `breed = 0.50`, `activity = 0.3333`, `arousal = 0.3333`, `valence = 0.6667`
  - **Kritik açık:** Kulakla dinlendiğinde bazı çıktılar gürültü/hışırtı (gerçek köpek sesi yok).

### Hakemlerin Doğrudan Reddedeceği 4 Açık
1. **EDBU CTC çökmesi (`UER = 0.983–0.989`):** Fonetik başlık anlamlı çıktı üretmiyor.
2. **Eksik kör `test` bölmeleri:** `BpAE` ve `EmotionalCanines` için ayrı `test` seti yoktu (sadece `val` ölçüldü).
3. **Kulak testini geçemeyen v2 TTS:** Konferans hakemleri demo seslerini dinler; gürültülü TTS makaleyi yakar.
4. **Kilitli `ohicarip/interpet4d` (`401`):** Başka araştırmacılar indiremeyeceği için ana makale iddiası bu veri setine dayandırılamaz (video modülü ürün hattına veya ek/opsiyonel bölüme ayrılır).

---

## 3. Faz Faz Yol Haritası

### Faz 0 — Veri Hijyeni ve Hakem Standardı Bölme
- **Hedef:** Tüm veri setlerinde sıfır sızıntılı `train/val/test` + otomatik akustik kalite filtresi.
- **Görevler:**
  1. **Veri Kaynaklarını Genişlet (HF dışı dahil):**
     - Mevcut: `CATVD` (134.5k), `BpAE` (12.9k), `EmotionalCanines` (1.2k).
     - Ek (açık lisanslı, tekrarlanabilir): **Kaggle** köpek havlama/duygu setleri, **Zenodo** akademik biyoakustik kayıtları, **ESC-50** / **AudioSet** temiz köpek alt kümesi (doğrulama/gürültü-dışı referans veya ön-eğitim için).
  2. **Otomatik Temizleme Modülü (`src/canine_lang/data/clean.py`):**
     - RMS/SNR eşiği ile aşırı sessiz veya kırpılmış (clipping) klipleri ele.
     - Hafif VAD / insan konuşma oranı filtresiyle ağır arka plan konuşması/müzik baskın klipleri işaretle (`quality_score`, `is_clean_tts`).
     - İki ayrı görünüm üret: **tam gerçekçi set** (STT sağlamlığı için) ve **yüksek SNR temiz set** (TTS ve ablation için).
  3. **Katı Bölme (Splitting):**
     - `CATVD`: `dog_id` bazlı `train/val/test` (0 çakışma).
     - `BpAE`: kaynak video / kayıt grubu bazlı `train/val/test` (`70/15/15`, katmanlı/stratified).
     - `EmotionalCanines`: konuşmacı/oturum bazlı `train/val/test` (`70/15/15`, katmanlı).
  4. **Denetim Dosyası (`data_audit.json`):** Her veri seti ve split için klip sayısı, süre dağılımı, sınıf sayıları, temizlikten elenen oran ve `overlap == 0` doğrulaması.
- **Çıktı & Doğrulama:** `data_audit.json`, `pytest` split-sızıntı testi (`0 overlap`).

### Faz 1 — EDBU Fonetik CTC Problemini Çözme
- **Hedef:** `edbu_uer` skorunu `0.983` seviyesinden anlamlı bir düşüşe çekmek (ilk hedef `< 0.70`, güçlü hedef `< 0.50`).
- **Olası Kök Nedenler ve Sistematik Denemeler:**
  1. `BarkUnit` vs `BarkSeq` zaman ölçeği ve transkript hizalama hatası denetimi (boş/geçersiz token, yanlış uzunluk oranı `T_frames >= L_target` kontrolü).
  2. `edbu_ctc` başlığında **blank token logit bias başlatma** (sıfır değil hafif negatif/dengeli), `CTCLoss(zero_infinity=True)`.
  3. Daha yüksek çözünürlüklü projeksiyon / `SpecAugment` + `Conv1d` alt-örnekleme ayarları.
  4. **Greedy vs Beam Search CTC decoding** (ve dil modeli olmayan vs bigram priors destekli çözümleme).
  5. **Önemli Kontrol:** Eğer `gmm_transcript_collapsed` etiketleri çok gürültülüyse, bunu dürüstçe raporla ve ayrı bir `BarkUnit` sınıflandırma/sequence-token tahmini + **SSL K-Means fonetik kod** kıyaslaması ekle.
- **Çıktı & Doğrulama:** `edbu_debug_report.json` — örnek tahmin/gerçek diziler, token dağılımı ve `UER` eğrisi.

### Faz 2 — Ana Deney Matrisi (Omurga + Multi-Task + Ablation + 3 Seed)
- **Hedef:** Hakemin soracağı her karşılaştırmayı **aynı kör `test` setinde**, tek komutluk sabit protokolle üretmek.
- **Deney Tabloları:**
  1. **Tablo 1 — Omurga (Backbone) Yarışı:**
     - `WavLM-Base+` (insan konuşma, 95M)
     - `WavLM-Large` (insan konuşma, 316M)
     - **Biyo-akustik / genel ses omurgası:** `AVES` (Earth Species Project) ve/veya `BEATs` (Microsoft Audio)
  2. **Tablo 2 — Multi-Task vs Single-Task Transfer:**
     - Her görev tek başına (`activity-only`, `emotion-only`, `breed-only`, `age-only`, `edbu-only`)
     - Aynı omurgayla **Bizim Birleşik Çok Görevli Model**
     - Her görevde `Δ macro-F1` ve `Δ UER` kazancı raporlanır.
  3. **Tablo 3 — Ablation Study (Parça Çıkarma Testi):**
     - `CATVD` yalnızca BarkSeq vs BarkUnit + BarkSeq
     - Akustik temizleyici (`clean.py`) kapalı vs açık
     - `label_smoothing` + `EMA` kapalı vs açık
     - `blank_penalty` + beam decode etkisi
  4. **İstatistiksel Güvenilirlik:**
     - Ana karşılaştırma ve en iyi model için **3 farklı seed** (`42, 1337, 2025`), `ortalama ± standart sapma` ve eşleştirilmiş anlamlılık testi (bootstrap CI / paired t-test).
- **GPU Bütçesi:** Colab **A100** (veya L4). `T4` ile 3-seed `WavLM-Large` koşma; zaman/maliyet verimsizdir.

### Faz 3 — Şartlı TTS + FAD + Kör Dinleme Testi (**Go/No-Go Kapısı**)
- **Hedef:** Sıfırdan 15M EnCodec LM'i **tamamen kaldırıp**, yüksek SNR temiz köpek verisiyle ön-eğitimli bir ses üreticiyi fine-tune etmek.
- **Model Adayları (A100/L4):**
  - `AudioLDM2` (LoRA fine-tune) veya `Stable Audio Open Small` (LoRA fine-tune) veya `AudioGen`
  - Koşullama prompt'u: `"clean studio recording of an {age_group} {breed} dog barking, {activity}, {arousal} arousal, {valence} valence"`
- **Değerlendirme (Zorunlu 3 Ölçüt):**
  1. **FAD (Fréchet Audio Distance)** — gerçek temiz köpek test setine uzaklık (daha düşük = daha gerçekçi).
  2. **Round-Trip STT Tutarlılığı** — üretilen sesin Faz 2'deki en iyi STT tarafından doğru sınıf olarak okunma oranı (`CFG = 1.0 / 2.0 / 3.0` ablation).
  3. **Kör Dinleme Testi (15–20 kişi):** Gerçek köpek vs AI çıktısı — doğallık (MOS 1–5) ve ayırt etme oranı.
- **Go / No-Go Kararı (Kritik):**
  - **GO:** Kulak testi **doğallık ≥ 3.2/5** ve belirgin gürültü yok + FAD kabul edilebilir → Makaleye **2. ana bölüm** olarak ekle (*"Conditional Canine Vocalization Synthesis & Cycle Verification"*).
  - **NO-GO:** Sesler hâlâ yapay/gürültülüyse → Makalenin ana iddiasından **çıkar**, sadece dürüst sınırlama (Limitation) / ek bölüm olarak bırak. Ana makale STT bulgularıyla %100 sağlam kalsın.

### Faz 4 — Token Yakmayan Tek Komutluk Otonom Eğitim Altyapısı
- **Dosya:** `scripts/run_v3_research.py`
- **Tasarım:**
  - `experiments/v3_matrix.yaml` veya Python listesi üzerinden tüm deneyleri sırayla çalıştırır.
  - Her deney/epoch sonunda **atomik kayıt** (`latest.pt`, `best.pt`, `metrics.json`) ve merkezi **`experiment_state.json`** (`pending | running | done | failed`).
  - Oturum koparsa veya yeniden başlarsa `--resume` ile `done` olan deneyleri atlayıp kaldığı epoch'tan devam eder.
  - Her deney bittiğinde sonuçları otomatik yedekler (Google Drive / HF / GitHub Releases / yerel indirme listesi).
  - AI ajanı tek komutla başlatır; **sık sık polling yapıp token yakmaz**, sadece bitişte veya hatada özet kontrolü yapar.

### Faz 5 — Otomatik Makale Çıktıları ve Teslim Paketi
- **Dosya:** `src/canine_lang/evaluation/paper_tables.py`
- **Otomatik Üretilecekler:**
  - `paper/tables/table1_backbones.tex`
  - `paper/tables/table2_multitask_vs_singletask.tex`
  - `paper/tables/table3_ablations.tex`
  - `paper/tables/table4_tts_eval.tex` (GO ise)
  - `paper/figures/` — confusion matrix, EDBU UER eğrisi, ablation bar grafiği, SSL PCA/Zipf şekilleri (SVG/PDF yüksek DPI)
  - `docs/demo/index.html` — statik ses karşılaştırma demo sayfası (GitHub Pages'e yüklenebilir)
  - `paper/main.tex` — Interspeech / ICASSP 4–5 sayfa şablonunda taslak makale + tekrarlanabilirlik (`README`) bölümü.

---

## 4. Beklenen Somut Sonuçlar (KPI Hedef Tablosu)

| Metrik | v2 Mevcut | v3-Research Hedefi |
|---|---|---|
| Veri sızıntısı (`train/val/test` overlap) | CATVD=0, BpAE/EC `test` yok | **Tüm veri setlerinde `0`** |
| EDBU fonetik `UER` (düşük = iyi) | `0.9833` | **`< 0.70` (güçlü: `< 0.50`)** |
| Val/Test `mean_macro_f1` (yüksek = iyi) | `0.2609` (val) | **`≥ 0.38–0.45+`** |
| `Multi-Task − Single-Task` farkı | Ölçülmedi | **Çoğu görevde pozitif `Δ macro-F1`** |
| İstatistiksel tekrar | 1 seed | **3 seed (`mean ± std`)** |
| TTS Kalitesi (GO şartı) | Gürültülü (`val_loss=4.24`) | **MOS ≥ 3.2/5, düşük FAD, 0 sessiz/statik klip** |
| Yayınlanabilir çıktı | Yok | **arXiv preprint + otomatik `.tex` + demo sayfası** |

---

## 5. Başka AI Ajanı İçin Uygulama Sözleşmesi

1. **`v3-research` dalını aç**; `runs_v2/` ve `main` dalındaki çalışan v2 kodunu bozma.
2. **Mevcut `src/canine_lang/` modüllerini yeniden kullan**, gereksiz yere sıfırdan kopyalama.
3. **Her yeni modül için kısa `pytest` testi yaz** (özellikle `clean.py`, 0-overlap split, EDBU CTC loss/decode, `paper_tables.py`).
4. **Sıra disiplini:** Faz 0 → Faz 1 doğrulanmadan 3-seed büyük GPU kuyruğunu başlatma (boşa A100 yakma).
5. **Bilimsel dürüstlük:** Eğer bir hipotez tutmazsa (ör. `AVES` `WavLM`'i geçemezse veya TTS NO-GO çıkarsa) veriyi gizleme veya süsleme; negatif/karışık sonucu net raporla.
6. **Colab işi biter bitmez GPU'yu kapat:** `wsl bash -lc "colab stop -s <oturum>"`.
