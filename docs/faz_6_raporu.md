# ChessVision AI 0.6.0 · Faz 6 mühendislik raporu

25 Aralık 2026 · Windows 11 · Python 3.12.10 · PyTorch 2.16.0+cu132 · RTX 4050 Laptop

**Sonuç.** ChessVisionNetV1 yazıldı, CPU ve GPU'da doğrulandı ve gradyanla öğrenebildiği gösterildi. **Model eğitilmedi.** Bu rapordaki hiçbir sayı satranç taşı tanıma başarısı değildir. Doğrulama ve test bölümleri model denetimlerinde kullanılmadı.

## 1. Proje devir teslim değerlendirmesi

Depo sağlamdı. Değişiklikten önce 223 test geçti, 1 test (fiziksel ekran) atlandı, kapsam %98'di, Ruff ve pip kontrolleri temizdi. Pilot kümenin dış denetim kaydı `verified=true` ve imzası günceldi. Açık duran bir Augmentation Inspector penceresi vardı, dokunulmadı.

## 2. Mevcut mimarinin incelenmesi

Faz 5'in `Dataset` sınıfı PyTorch'tan bağımsız, epoch'a göre belirlenebilir ve her okumada SHA-256 denetleyen bir yapıdaydı. Bu yüzden veri hattı yeniden yazılmadı, üzerine ince bir bağdaştırıcı kondu. Ayrıntılar [ARCHITECTURE.md](ARCHITECTURE.md) içindedir.

Eski kodda dört küçük değişiklik yapıldı: `model` komut yönlendirmesi, sürüm uyumluluk listesi, `Dataset.signature` ve `Dataset.mask`.

## 3. Önceki raporlarla bulunan tutarsızlıklar

| Bulgu | Etkisi |
|---|---|
| Git deposunda hiç commit yok, dal `master` ve tüm dosyalar izlenmiyor | Geri dönüş noktası yok |
| `plan_at` pilotu yalnızca uygulama 0.5.0 iken kabul ediyordu | 0.6.0'a geçince pilot reddedilirdi. Düzeltildi |
| Pilotun kaynak raporu hâlâ `training_ready=false` diyor | Faz 5'in dış denetimi geçerli, kaynak değiştirilmedi |
| Faz 5 CPU hattı ~60–75 görüntü/sn ölçülmüştü, bugün 155–203 | Aynı kod, farklı makine koşulu. Eski sayılarla hızlanma hesabı yapılmamalı |

Bağımlılık sürümleri, donanım, veri sayıları ve test sayısı devir notuyla uyuştu.

## 4. CLAUDE.md ve proje hafızası

`CLAUDE.md`, `PROJECT_STATUS.md`, `ROADMAP.md`, `EXPERIMENTS.md` ve `ARCHITECTURE.md` oluşturuldu.

## 5. Kurulan bağımlılıklar

`torch 2.16.0+cu132` resmî PyTorch indeksinden mevcut `.venv` içine kuruldu. Beraberinde NVIDIA CUDA 13.2 kitaplıkları ile sympy, networkx, jinja2, fsspec, filelock, typing-extensions, setuptools ve bunların bağımlılıkları geldi. torchvision, torchaudio, matplotlib ve ayrı CUDA Toolkit kurulmadı. NumPy ve OpenCV sürümleri değişmedi. `.venv` 234 MB'tan 3,6 GB'a çıktı.

## 6. PyTorch ve CUDA doğrulaması

| Alan | Değer |
|---|---|
| Sürücü / desteklediği CUDA | 610.78 / 13.3 |
| PyTorch CUDA / cuDNN | 13.2 / 92801 |
| GPU, VRAM | RTX 4050 Laptop, 6.140,5 MiB |
| 512 × 512 matris çarpımı, CPU'ya göre bağıl hata | 5,5·10⁻⁷ |

## 7. ChessVisionNet V1 mimarisi

Dört blok, her birinde iki `Conv 3×3 → BatchNorm → ReLU`. İlk üçünde max pooling. Ardından global ortalama, Dropout(0,25) ve Linear(256, 13). Çıktı ham logittir. Evrişimler Kaiming normal (`fan_out`), son katman Normal(0, 0,01) ile başlatılır. [Mimari dersi](54_chessvisionnet_mimarisi.md)

![Mimari](images/cnn_architecture.png)

## 8. Katman bazında tensör boyutları

| Aşama | Çıktı | Parametre | MAC |
|---|---|---:|---:|
| Girdi | B × 3 × 64 × 64 | 0 | 0 |
| Blok 1 | B × 32 × 32 × 32 | 10.208 | 41.287.680 |
| Blok 2 | B × 64 × 16 × 16 | 55.552 | 56.623.104 |
| Blok 3 | B × 128 × 8 × 8 | 221.696 | 56.623.104 |
| Blok 4 | B × 256 × 8 × 8 | 885.760 | 56.623.104 |
| Global ortalama | B × 256 | 0 | 0 |
| Linear | B × 13 | 3.341 | 3.328 |

## 9. Toplam parametre sayısı

**1.176.557**, tamamı eğitilebilir. PyTorch sayımı, kapalı formül ve testteki elle yazılmış toplam aynı sonucu verdi. Görüntü başına 211,16 milyon MAC, 422,32 milyon FLOP (FLOP = 2 × MAC, yalnızca evrişim ve doğrusal katman).

## 10. Modelin bellek tüketimi

| Bileşen | Boyut |
|---|---:|
| Parametreler | 4,488 MiB |
| BatchNorm istatistikleri dahil kayıt | 4,496 MiB |
| Checkpoint dosyası (optimize edici olmadan) | 4,52 MiB |
| Ara çıktılar, görüntü başına kuramsal | 5,847 MiB |
| AdamW durumu, hesaplanan | 8,98 MiB |

## 11. Dataset ve DataLoader entegrasyonu

Bağdaştırıcının çıktısı Faz 5 grubuyla bit düzeyinde aynıdır. 0 ve 2 worker'ın epoch 0, 1 ve 5'te özdeş tensör ürettiği testle doğrulandı. Epoch, indeksle birlikte worker'a gider.

STANDARD artırma, 768 görüntü, worker'lar açıkken tam bir epoch (görüntü/sn):

| Worker | Batch 16 | 32 | 64 | 128 | Açılış (sn) | Worker RSS / özel bellek (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 166 | 203 | 190 | 155 | 0,2–0,8 | 0 |
| 2 | 317 | 551 | 620 | 482 | 7–24 | 1.053 / 2.544 |
| 4 | 365 | 587 | 541 | 322 | 24–34 | 2.105 / 5.087 |
| 6 | 201 | 641 | 674 | 481 | 27–44 | 3.150 / 7.621 |

Önbelleksiz ölçümde 2 worker'dan sonrası az kazandırdı. Batch 128'de 768 görüntü yalnızca 6 gruptur, o sütun daha gürültülüdür.

128 MiB önbellekle, 4.550 görüntü, batch 64:

| Worker | Isınmış epoch, görüntü/sn | Grup başına ms | P95 bekleme ms | CPU |
|---:|---:|---:|---:|---:|
| 0 | 388 | 163 | 350 | %72 |
| 2 | 607 | 104 | 301 | %50 |
| 4 | 1.394 | 45 | 148 | %60 |
| 6 | 1.864 | 34 | 158 | %63 |

Profil çıkarma darboğazın bir bölümünü açıkladı: taş maskesi her örnekte yüksek çözünürlükten yeniden çiziliyordu. Önbellek doğrulanmış pikselleri ve maskeyi tutar, artırılmış görünümü tutmaz.

Diğer karşılaştırmalar (4 worker, batch 64, önbelleksiz):

| Ayar | Görüntü/sn |
|---|---:|
| Kalıcı worker, prefetch 2 | 541 |
| Prefetch 4 | 608 |
| Pinned bellek kapalı | 568 |
| Kalıcı olmayan worker | **38** |

Kalıcı olmayan worker'lar her epoch'ta yeniden başlar. Prefetch ve pinned farkları tek koşunun oynaklığı içinde kalabilir, kazanç diye yorumlanmamalıdır.

## 12. CPU performans sonuçları

8 iş parçacığı, float32, medyan:

| Batch | Çıkarım ms | Görüntü/sn | İleri + geri ms | Eğitim adımı ms | Eğitim görüntü/sn |
|---:|---:|---:|---:|---:|---:|
| 1 | 7,4 | 135 | 38,8 | 40,6 | 25 |
| 8 | 69,2 | 116 | 209 | 241 | 33 |
| 16 | 154,9 | 103 | 351 | 445 | 36 |
| 32 | 272,3 | 118 | 638 | 612 | 52 |
| 64 | 565,4 | 113 | 1.429 | 1.558 | 41 |
| 128 | 1.016,5 | 126 | 2.678 | 3.000 | 43 |

Batch 8 ve üzerinde yalnızca 5 tekrar vardır. Süreç belleği 685–1.040 MiB oldu.

## 13. GPU performans sonuçları

float32 (evrişimlerde TF32 açık), iki koşu, medyan:

| Batch | Çıkarım ms | İleri + geri ms | AdamW ms | Eğitim adımı ms | Eğitim görüntü/sn |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,1 / 3,6 | 11,7 / 14,0 | 1,4 / 1,6 | 14,5 / 14,2 | 69 / 71 |
| 8 | 4,5 / 3,5 | 13,5 / 14,6 | 1,3 / 1,5 | 16,3 / 18,1 | 492 / 442 |
| 16 | 2,6 / 3,9 | 9,3 / 13,4 | 1,0 / 1,4 | 10,7 / 15,7 | 1.499 / 1.022 |
| 32 | 3,2 / 3,7 | 13,7 / 16,3 | 0,9 / 1,6 | 15,0 / 17,2 | 2.140 / 1.859 |
| 64 | 7,2 / 7,3 | 30,9 / 29,1 | 0,8 / 1,4 | 28,5 / 28,0 | **2.247 / 2.283** |
| 128 | 15,9 / 16,2 | 56,7 / 57,2 | 0,9 / 1,2 | 56,7 / 57,9 | 2.256 / 2.210 |

Küçük gruplarda Python ve sürücü yükü baskındır, sonuçlar koşudan koşuya oynar. Batch 64'ten sonra hız artmıyor. Batch 64 çıkarımı saniyede yaklaşık 8.800 görüntüdür.

Karma hassasiyet (float16 autocast) batch 64'te 18,0 ms ve 3.548 görüntü/sn, 128'de 33,4 ms ve 3.830 görüntü/sn verdi. Kayıplar sonluydu. Uzun eğitimde kararlılık sınanmadı.

Batch 64'ü GPU'ya taşımak pinned bellekle ilk ölçümde 0,34 ms sürdü (normal bellekle 0,96 ms). Eğitim adımının yanında küçüktür.

**Uçtan uca** (disk → artırma → GPU → AdamW, batch 64, 1.024 görüntü, geçici ağırlıklar):

| Worker | Önbellek yok | 128 MiB önbellek | Önbellekle veri bekleme payı |
|---:|---:|---:|---:|
| 0 | 196 | 341 | %73 |
| 2 | 490 | 866 | %40 |
| 4 | 486 | **1.106** | %12 |

İlk GPU kıyaslaması tutarsız çıktı: optimize edici süresi negatifti ve batch 1, batch 16'dan yavaştı. GPU düşük saat hızında ölçülüyordu. Isıtma aşaması eklendi, optimize edici doğrudan ölçüldü ve deney iki kez yinelendi. Eski kayıtlar `*_discarded_cold_clock` adıyla duruyor.

## 14. VRAM kullanımı

| Batch | Çıkarım tepe | float32 eğitim tepe | AMP eğitim tepe |
|---:|---:|---:|---:|
| 1 | 8 | 26 | 26 |
| 8 | 35 | 72 | 53 |
| 16 | 49 | 104 | 74 |
| 32 | 75 | 181 | 116 |
| 64 | 127 | 329 | 197 |
| 128 | 225 | 624 | 363 |

Değerler MiB, PyTorch'un ayırdığı tensör belleğidir. Batch 64 eğitiminde sürücüden ayrılan (`reserved`) bellek ilk koşuda 468 MiB'dı. 6 GB sınırına yaklaşılmadı.

## 15. Gradient doğrulaması

26 eğitim karesiyle 26 parametre tensörünün hepsinde gradyan vardı, sonluydu ve sıfırdan farklıydı. İlk kayıp 2,556 idi, eşit olasılıklı tahminin kaybı ln 13 = 2,565'tir. Bir AdamW adımı kaybı 2,392'ye indirdi. Bütün parametreler değişti, başlangıç kopyası değişmedi.

![Gradyan normları](images/cnn_gradient_norms.png)

### İleri geçiş ve TF32

Batch 1–128'in hepsi, sentetik ve eğitim görüntülerinde boyut, tür, cihaz, sonluluk, tekrarlanabilirlik ve softmax toplamı denetimlerini geçti.

| CPU'ya göre en büyük göreli fark | Değer | Sınır |
|---|---:|---:|
| Tam float32 | 1,4·10⁻⁶ | 10⁻⁴ |
| Varsayılan ayar, TF32 açık | 2,7·10⁻⁴ | 5·10⁻³ |

İlk sürüm mutlak hataya bakıyordu ve bu farkı göstermiyordu. Checkpoint denetiminde fark edilip düzeltildi.

## 16. Küçük veri kümesi öğrenme deneyi

Sınıf başına 3, toplam 39 eğitim karesi, artırma yok, AdamW (η = 10⁻³, ağırlık azaltma 10⁻⁴), tohum 42.

| Adım | Train modu kaybı | Train modu doğruluğu | Gradyan normu | Eval modu doğruluğu |
|---:|---:|---:|---:|---:|
| 1 | 2,569 | %7,7 | 1,01 | %5,1 |
| 10 | 1,392 | %92,3 | 1,78 | %25,6 |
| 20 | 0,557 | %100 | 1,30 | %71,8 |
| 30 | 0,198 | %100 | 0,83 | **%100** |
| 120 | 0,010 | %100 | 0,08 | %100 |

Süre 3,9 sn, tepe VRAM 205 MiB. Eval eğrisinin geriden gelmesi BatchNorm hareketli ortalamasının yavaş dolmasıyla uyumludur. Bu sonuç **ezberlemedir**, genelleme ölçüsü değildir.

![Eğriler](images/cnn_sanity_curves.png)

## 17. Checkpoint doğrulaması

Geçici ezber modeli `diagnostic` türünde kaydedildi. Aynı GPU'da yüklenen kopyanın olasılıkları bit düzeyinde aynıydı. CPU'da yüklenen kopyada en büyük olasılık farkı 4,7·10⁻⁴ (TF32 etkisi). Dosyanın `trained` diye yüklenmesi reddedildi. Yarım yazma, farklı sınıf sırası, farklı mimari ve rastgele Python nesnesi testlerle reddedildi.

## 18. Oluşturulan görseller

16 görsel `model_runs\images` klasöründedir: mimari, evrişim, ReLU, max pooling, gradyan normları, öğrenme eğrileri, iki ağırlık kaynağı için kernel'ler ve dört bloğun haritaları. Yedisi derslerde kullanılır. Her aktivasyon görselinde ağırlığın rastgele mi geçici ezber mi olduğu yazar.

## 19. Otomatik test sonuçları

**255 geçti, 1 atlandı** (223 eski, 32 yeni). Atlanan test fiziksel ekran yakalama için açık izin ister. Paket dört paralel parçada çalıştırıldı, en uzunu 79 sn sürdü. Ruff, biçim ve `pip check` temiz.

## 20. Kod kapsamı

**%98,10** (5.381 satır, 102 eksik). Kapsam dışlaması eklenmedi.

## 21. Bilinen sorunlar

1. Commit olmadığı için geri dönüş noktası yok.
2. `.venv` (3,6 GB) OneDrive klasöründe. OneDrive ölçüm sırasında çalışmıyordu, çalışırsa eşitlemeye kalkabilir.
3. Worker açılışı 7–44 sn sürüyor, çünkü Windows her süreçte PyTorch'u baştan yüklüyor.
4. Loader ve uçtan uca ölçümler tek koşudur, dizüstü güç ve ısı koşullarından etkilenir.
5. STANDARD artırmadaki kırpılma retleri sürüyor, ayar değiştirilmedi.
6. Faz 1'in fiziksel ekran testi ve gerçek görüntülerde tespit doğruluğu hâlâ açık.

## 22. Windows PowerShell çalıştırma komutları

```powershell
$py = '.\.venv\Scripts\python.exe'
$ver = 'chessvision_v1_20261225_142200_pilot_8d25734c'
& $py -m chessvision model check-device
& $py -m chessvision model summary
& $py -m chessvision model forward-test --dataset $ver
& $py -m chessvision model gradient-check --dataset $ver
& $py -m chessvision model sanity-check --dataset $ver
& $py -m chessvision model benchmark --device cuda
& $py -m chessvision model benchmark --end-to-end --dataset $ver --workers 4 --cache-mib 128
& $py -m chessvision model visualize --dataset $ver
& $py -m chessvision model inspect --dataset $ver
& $py -m pytest -q
```

## 23. Önerilen batch size

**64.** Hız bu noktada doyuyor, 128 hız kazandırmadan epoch başına güncelleme sayısını 72'den 36'ya indiriyor. Tepe VRAM 329 MiB.

## 24. Önerilen worker sayısı

**4 kalıcı worker ve 128 MiB önbellek.** Uçtan uca en yüksek hız ve %12 veri bekleme. Bellek darsa 2 worker yaklaşık yarı bellekle 866 görüntü/sn verir. Kısa denetimlerde açılış süresi yüzünden 0 worker daha pratiktir. `ml.yaml` bilerek değiştirilmedi.

## 25. Faz 7 eğitim yapılandırması önerileri

Aşağıdakiler ölçülmemiş başlangıç önerileridir:

- AdamW, η = 10⁻³, ağırlık azaltma 10⁻⁴, kosinüs takvimi, 30 epoch
- float32 ile başlayın. GPU zaten veri hattından hızlı, AMP'nin kazancı bugün sınırlı kalır.
- A, B ve C aynı tohum, sıra ve ağırlıkla çalışmalı. Mümkünse üç tohumla yinelenmeli.
- En iyi model doğrulama kaybı veya makro F1 ile seçilmeli, ölçüt önceden yazılmalı.

1.106 görüntü/sn ile 4.550 örneklik epoch yaklaşık 4 sn eder. 30 epoch'un eğitim bölümü 2–3 dakika olabilir. Bu hesap doğrulama ve worker açılışını içermez.

## 26. Faz 7'ye hazırlık değerlendirmesi

Model, veri hattı, checkpoint ve denetim araçları **hazır**. Faz 7'de yazılacaklar: eğitim döngüsü, doğrulama metrikleri, erken durdurma ve deney kaydı. Başlamadan önce ilk commit'in atılması ve [bekleyen üç kararın](PROJECT_STATUS.md) verilmesi önerilir.
