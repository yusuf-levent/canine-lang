# CanineLang v3-Product — Gerçek Hayatta Çalışan Hayvan Çevirmeni Yol Haritası

> **Bağlam:** Önce [README.md](./README.md) dosyasındaki ortak kuralları ve kod tabanı haritasını oku.
> **Git Dalı:** `v3-product` (mevcut `main` / `a38ef87` üzerinden dallandır)
> **Çıktı Klasörü:** `runs_v3_product/` (`runs_v2/` yedeklerine **dokunma**)

---

## 1. Ürün Niyeti ve Hedef Deneyim

### Temel Amaç
Akademik makale bürokrasisi (3-seed tekrarları, 20 tablo, LaTeX) ile vakit kaybetmeden; **telefon veya bilgisayardan 7/24 açılıp gerçekten kullanılan, kulağa gerçekçi köpek sesi üreten, videoda saniye saniye anlaşılır Türkçe yorum veren ve kullanıcının kendi evcil hayvanını tanıyabilen** keyifli ve pratik bir uygulama çıkarmak.

### Kullanıcı Deneyimi Hedefi
1. **Ses Çevirmeni:** Mikrofondan canlı konuş/kaydet veya ses yükle → `< 2 sn` içinde sade Türkçe açıklama (*"Bu köpek büyük ihtimalle oyun istiyor, enerjisi yüksek ve keyifli"*).
2. **Video Çevirmeni:** Video yükle veya canlı kamera tut → **saniye saniye altyazı gibi zaman çizelgesi** + **%100 toplamlı anlaşılır davranış grafiği** + hareket/ses tutarlılık yorumu.
3. **Gerçekçi Ses Üretici (TTS):** Irk + duygu + aktivite seç → **gerçek köpek gibi duyulan** temiz ses (hışırtı/gürültü/boş ses yok).
4. **Kendi Köpeğine Öğret:** Evdeki köpeğin 5–10 kısa sesini yükleyip kendi etiketini ver (*"mama"*, *"kapı"*, *"yürüyüş"*) → saniyeler içinde kişisel tanıma aktif olsun.
5. **Çoklu Hayvan (Genişleme):** Köpeğin yanına **kedi** ve **kuş** eklenerek tek uygulamada çoklu tür desteği.

---

## 2. v2 Üründeki Somut Sorunlar (Çözülecekler)

1. **TTS kalitesi kötü ve gürültülü:** Sıfırdan eğitilen 15M EnCodec LM (`val_loss = 4.24`) bazı prompt'larda köpek sesi yerine hışırtı/gürültü üretti.
2. **SigLIP yüzdeleri kafa karıştırıyor:** Çoklu etiket ham sigmoid çıktıları `%9, %4, %3` gibi çıktığı için kullanıcı *"neden %100 olmuyor, emin mi değil?"* diye tereddüt ediyor.
3. **Soğuk yüzdeler ve robotik özet:** Sadece ham etiket listesi yerine gerçek hayatta anlamlı, çelişkiyi yakalayan akıcı Türkçe yorum gerekiyor.
4. **Geçici Colab Gradio linki:** Colab kapanınca arayüz ölüyor; 7/24 çalışan kalıcı bir web/mobil (PWA) barındırma şart.
5. **Video segmentleri boş/seyrek gelebiliyor:** Daha net kayan pencere (2 sn) ve görsel takip gerekiyor.
6. **Tek kullanıcıya/hayvana göre özelleştirme yok:** Her köpek farklı ses çıkarıyor; genel model tek başına yetersiz kalabiliyor.

---

## 3. Faz Faz Ürün Yol Haritası

### Faz 1 — Kulağa Gerçek Gelen TTS Motoru (En Büyük Kalite Sıçraması)
- **Hedef:** Gürültülü sıfırdan 15M EnCodec LM'i **tamamen emekliye ayırıp** gerçekten köpek gibi duyulan sentetik ses üretmek.
- **Adımlar:**
  1. **Temiz Ses Seçimi:** `CATVD`, `BpAE`, `EmotionalCanines` ve gerekirse **Kaggle / Freesound / Zenodo** temiz köpek kayıtlarını SNR + sessizlik + insan sesi filtresinden geçirip sadece **en temiz yüksek SNR** havlamaları ayır.
  2. **Ön-Eğitimli Ses Üretici Fine-Tune (Colab A100/L4):**
     - `Stable Audio Open Small` veya `AudioLDM2` (LoRA fine-tune) veya `AudioGen`.
     - Doğal koşul prompt'ları: ırk, yaş, aktivite, uyarılma, duygu.
     - Zorla `min_new_tokens=55` ile sessizliği gürültüyle doldurma yaklaşımını **kaldır**.
  3. **Otomatik Kalite Kapısı (Audio Quality Guard):**
     - Kullanıcıya döndürmeden önce her üretilen ses için: süre kontrolü, sessizlik/RMS kontrolü, yüksek frekans beyaz gürültü oranı kontrolü ve isteğe bağlı hızlı köpek-sesi doğrulayıcı (düşükse yeniden örnekle).
- **Çıktı & Doğrulama:** 10 farklı senaryoda (oyun, uyarı, yemek, dinlenme vb.) **sıfır gürültülü/boş ses**, kulak testinde net gerçekçi köpek sesi.

### Faz 2 — Akıllı Video Çevirmeni ve Doğal Türkçe Yorum Katmanı
- **Hedef:** Kafa karıştıran `%9, %4, %3` görünümünü bitirip, videoyu **canlı altyazı gibi** anlatan akıllı bir deneyim sunmak.
- **Adımlar:**
  1. **Kalibreli %100 Normalleştirilmiş Davranış Grafiği:**
     - SigLIP ham sigmoid skorları arka planda saklanır; kullanıcıya **sıcaklık ölçekli göreli olasılık (toplamı %100)** + net bir **güven rozeti** (*Yüksek / Orta / Düşük Güven*) gösterilir.
  2. **Zaman Çizelgeli (Timeline) Video Analizi:**
     - Videoyu **2 saniyelik kayan pencerelerle** analiz edip zaman damgalı altyazı üret:
       - `00:00 – 00:02` → *Dönme / yüksek hareket (olumlu, oyun havlaması)*
       - `00:02 – 00:04` → *Zıplama / oyun (enerji yüksek)*
  3. **Hafif Nesne/Hareket Takibi (Opsiyonel):**
     - `YOLOv8n` / hafif poz takipçisi ile köpeği kadrajdan kırpıp (arka plandaki insan/mobilya gürültüsünü azaltarak) SigLIP'e sadece köpeğin olduğu bölgeyi vermek; dikey sıçrama ve hız metriklerini iyileştirmek.
  4. **Doğal Türkçe Yorum Katmanı:**
     - Ses STT + SigLIP görsel + hareket seviyesi + çelişki kontrolünü (ör. *"sesi gergin ama kuyruk/hareket oyun gösteriyor"*) birleştirip akıcı, günlük dille yazılmış Türkçe özet üretmek (kural tabanlı akıllı şablon veya hafif yerel/API LLM opsiyonu).
  5. **İyileştirilmiş Tek Güçlü STT Modeli:**
     - A100/L4'te tek bir güçlü **`WavLM-Large`** (veya `AVES`) modelini temizlenmiş veriyle eğitip `runs_v3_product/stt/best.pt` olarak yayınla (3-seed tekrarı gerekmez).
- **Çıktı & Doğrulama:** Kullanıcının daha önce test ettiği videoda net `dönme + zıplama` zaman çizelgesi, %100 toplamlı anlaşılır grafik ve sıfır boş segment.

### Faz 3 — Kalıcı 7/24 Web / Mobil Uygulama (Canlı Mikrofon & Kamera)
- **Hedef:** Colab açık olmasa bile telefondan her an girilebilen kalıcı uygulama.
- **Mimari Seçenekleri (En Pratikten Büyüğe):**
  1. **Hugging Face Spaces (Gradio / ZeroGPU veya CPU):** En hızlı 7/24 canlı URL; STT + kalibre SigLIP + zaman çizelgesi CPU/ZeroGPU üzerinde rahat çalışır.
  2. **FastAPI Backend + Modern PWA Frontend:** Telefonda *"Ana Ekrana Ekle"* ile uygulama gibi açılır; canlı mikrofon (kayan 2 sn tampon) ve kamera akışını destekler.
- **UX Detayları:** Mobil uyumlu sade arayüz, koyu/açık tema, ses/video örnekleri (*"Tek tıkla dene"* butonları), geçmiş analiz listesi (yerel `localStorage`).
- **Çıktı & Doğrulama:** Colab kapalıyken bile telefondan çalışan kalıcı HTTPS URL, `< 2 sn` ses analizi, `< 8 sn` kısa video analizi.

### Faz 4 — "Kendi Köpeğine Öğret" (Few-Shot Kişiselleştirme)
- **Hedef:** GPU yeniden eğitimi gerektirmeden kullanıcının kendi köpeğini saniyeler içinde tanıtabilmesi.
- **Nasıl Çalışır?**
  1. Kullanıcı kendi köpeğinin **5–10 kısa sesini** yükler ve etiketler (ör. `"kapı aç"`, `"mama"`, `"oyuncak"`, `"korktu"`).
  2. Sistem her klibi mevcut STT omurgasından geçirip **ses embedding vektörü** çıkarır.
  3. **Sınıf prototipi (cosine similarity / k-NN)** veya çok hafif lojistik katman oluşturur (`< 10 sn`, CPU'da bile anında çalışır).
  4. Kullanıcı bir profil dosyası olarak (`my_dog_profile.json` / `.npz`) kaydedip tekrar yükleyebilir.
  5. Canlı tahminde hem **Genel Köpek Modeli** hem **"Senin Köpeğin" özel tahmini** yan yana gösterilir.
- **Çıktı & Doğrulama:** 3 özel etiketli test köpeğinde sıfır yeniden eğitimle `< 10 sn` kayıt ve yüksek kişisel doğruluk.

### Faz 5 — Çoklu Hayvan Genişlemesi (Köpek + Kedi + Kuş)
- **Hedef:** Tek uygulamada birden fazla evcil/vahşi hayvanı desteklemek.
- **Adımlar:**
  1. **Otomatik Tür Yönlendirici (Species Router):** Ses/görüntüden otomatik olarak `köpek / kedi / kuş` algılayıp ilgili modeli çağırır (manuel seçim de açık).
  2. **Kuş Modülü (En Bol Temiz Veri):** `BirdSet` / Xeno-canto (32 kHz, yüz binlerce kayıt — Hugging Face + Zenodo) ile tür, çağrı/şarkı tipi ve ortam tanıma.
  3. **Kedi Modülü:** `CatMeows` (Zenodo, 440 miyavlama) + **Kaggle** kedi sesi setleri üzerinde ince ayar (az veri olduğu için büyük omurga + few-shot yaklaşımı en iyi sonucu verir).
- **Çıktı & Doğrulama:** Tek arayüzde köpek, kedi ve kuş için çalışan demo örnekleri.

---

## 4. Beklenen Somut Sonuçlar (Ürün KPI'ları)

| Ürün KPI | v2 Durumu | v3-Product Hedefi |
|---|---|---|
| TTS ses kalitesi | Gürültülü/hışırtılı klipler var | **Temiz, gerçekçi köpek havlaması; 0 boş/statik çıktı** |
| Video davranış grafiği | `%9, %4, %3` (kafa karıştırıcı) | **%100 toplamlı kalibre dağılım + güven rozeti** |
| Video zaman çizelgesi | Boş/eksik segmentler | **2 sn kayan pencereli net altyazı zaman çizelgesi** |
| Erişilebilirlik (Uptime) | Geçici Colab linki | **7/24 açık kalıcı HTTPS URL (mobil uyumlu)** |
| Yanıt süresi | Colab'e bağlı | **Ses `< 2 sn`, kısa video `< 8 sn`** |
| Kişiselleştirme | Yok | **5–10 kliple `< 10 sn`de kendi köpeğini öğrenme** |
| Tür desteği | Sadece köpek | **Köpek + Kuş + Kedi (otomatik yönlendirici)** |

---

## 5. Başka AI Ajanı İçin Uygulama Sözleşmesi

1. **`v3-product` dalını aç**; `runs_v2/` ve `main` dalındaki çalışan v2 kodunu bozma.
2. **Önce kullanıcı deneyimini etkileyen en büyük 2 şeyi bitir:** Faz 1 (gerçekçi TTS) ve Faz 2 (kalibre %100 zaman çizelgeli video + Türkçe yorum).
3. **Eğitim gerektirirse tek komutluk, kesintiye dayanıklı script yaz** (`scripts/run_v3_product.py`); sık sık polling yaparak token yakma.
4. **Veri ve barındırma için sadece Hugging Face'e bağlı kalma:** Kaggle, Zenodo, Freesound, Google Drive ve GitHub Releases kaynaklarını kullan.
5. **Üçüncü parti model kullanımında dürüst ol:** Arayüzde hangi bileşenin bizim eğittiğimiz model (STT, kişisel adaptör, TTS fine-tune), hangisinin hazır temel model (SigLIP, YOLO vb.) olduğunu küçük bir "Model Bilgisi" kutusunda şeffafça göster.
6. **Her değişiklikten sonra `pytest` testlerini çalıştır** ve Colab işi bitince GPU'yu mutlaka kapat (`wsl bash -lc "colab stop -s <oturum>"`).
