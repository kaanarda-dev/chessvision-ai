# Faz 9 · Gerçek zamanlı tahta tanıma

26 Aralık 2026 · Sürüm 0.9.0

**Sonuç.** Özel model canlı pencereye bağlandı. Çizilmiş görüntülerde ve kare dizilerinde yanlış onay görülmedi, GPU ile hız hedefleri karşılandı.

**Ölçülmeyen.** Fiziksel ekran yakalama ile hiçbir ölçüm yapılmadı. Aşağıdaki hızlar bellekten beslenen gerçek pencereye, doğruluklar eğitim tahtalarından çizilmiş görüntülere aittir. Canlı başarı, proje sahibinin elle denemesiyle doğrulanmalıdır.

## Ne eklendi?

`python -m chessvision live` veya `start_live.cmd`. Pencere yakalama kapalı açılır, yakalama yalnızca `SPACE` ile başlar.

```text
yakalama iş parçacığı ► LatestFrame (1 kare) ► tanıma iş parçacığı ► BoardState ► pencere
                                                Recognizer.process:
                                                değişim ► kutu ► 64 kare ► motor ► şüphe ► süzgeç
```

| Dosya (`src/chessvision/live/`) | Görev |
|---|---|
| `inference_engine.py` | Dondurulmuş seçimi doğrulayıp yükler, CNN ve şablon arayüzü |
| `recognizer.py` | Bir kare girer, bir `BoardState` çıkar. Penceresiz ve belirlenimci |
| `temporal_filter.py`, `stability.py`, `board_state.py` | Kararlılık, değişen kareler, onaylı ve eski konumlar |
| `confidence.py`, `placement.py` | Şüphe denetimleri ve düzeltme yapmayan notlar |
| `controller.py`, `frame_manager.py`, `performance.py` | İş parçacıkları, tek gözlü kutu, sayaçlar |
| `view.py`, `app.py`, `cli.py` | Çizim, tuşlar, komut satırı |
| `scenes.py`, `transitions.py`, `replay.py`, `robustness.py`, `evaluation.py` | Çevrimdışı ölçümler |

Mevcut `ScreenCapture`, `BoardDetector`, `BoardTracker`, `GridExtractor`, `square_processor` ve şablon eşleştirici olduğu gibi kullanıldı.

## Kullanılan model

`fine_tune_seed123`, epoch 34, ChessVisionNetV1, deney `phase842_20261226_184525_8ef216`. Seçim dosyasından okundu. Dosya özeti, ağırlık parmak izi (`977fc403…`), veri imzası ve normalizasyon tuttu. Girdi [64, 3, 64, 64], çıktı [64, 13]. Ağırlıklar değişmedi, eğitim yapılmadı.

## Dayanıklılık (Faz 8.5)

580 görüntü, onaylı eğitim tahtalarından kesilen taşlarla çizildi. **Tanılamadır, bağımsız doğrulama değildir.** Ayrılmış on tahta kullanılmadı.

| Değişiklik | Görüntü | Bulunan tahta | CNN hatası | Şablon hatası | CNN kararsız | Şablon kararsız |
|---|---:|---:|---:|---:|---:|---:|
| Boyut, 400–900 piksel | 45 | 45 | 0 | 0 | 0 | 0 |
| Büyütme yöntemi | 135 | 135 | 0 | 0 | 0 | 0 |
| Pencere boyutu | 20 | 20 | 0 | 0 | 0 | 0 |
| Yön | 10 | 10 | 0 | 0 | 0 | 0 |
| Seçili kare | 33 | 33 | 0 | 0 | 0 | 13 |
| Kırmızı şah karesi | 33 | 33 | 0 | 0 | 0 | 28 |
| Eksik taş | 33 | 33 | 0 | 0 | 0 | 0 |
| İmleç | 33 | 33 | 0 | 0 | 15 | 15 |
| Son hamle | 20 | 20 | 0 | 0 | 0 | 0 |
| Hamle noktaları | 20 | 20 | 0 | 0 | 0 | 0 |

"Kararsız", okuma doğruyken uyarı verilen görüntü sayısıdır. Kutu hatası her görüntüde 0 pikseldi, algılayıcıda düzeltme gerektiren bir kusur bulunmadı.

**Hareket eden taş (198 görüntü).** Taşın değmediği karelerde hata yoktur. CNN havadaki taşı 143 kez altındaki karede duruyor sandı, 3 kez başka sınıf okudu. Görüntülerin hepsinde en az bir uyarı oluştu. Şablonda 4 görüntü uyarısız kaldı.

**Kutu kayması.** 640 piksellik tahtada CNN 10 piksele kadar 960 karede 0 hata yaptı. Şablon 3 pikselde 20, 10 pikselde 226 hata yaptı. 400 pikselde CNN 8 pikselde 2 hata yaptı.

**Gerçek görüntüler.** Ayrılmamış 6 gerçek ekran görüntüsünde kutu etiketle aynıydı ve iki yöntem de 64 / 64 okudu. Beşi eğitim, biri doğrulama tahtasıdır, yeni kanıt sayılmaz. Şablon doğrulama tahtasında e1 yüzünden kararsız kaldı.

## Zamansal kararlılık

Onay için aynı okuma en az 3 kare ve 150 ms sürmeli, görüntü durmalı, hiçbir karede şüphe olmamalıdır. On dizi, 30 kare/s, CNN:

| Dizi | Duran bölüm | Kaçan | Yanlış onay (kare) | Onay, ortanca / en çok (ms) | CNN çalışması / kare |
|---|---:|---:|---:|---:|---:|
| Durağan | 1 | 0 | 0 | 167 / 167 | 1 / 90 |
| Olağan hamleler | 5 | 0 | 0 | 167 / 167 | 25 / 140 |
| Alışlar | 6 | 0 | 0 | 167 / 167 | 6 / 144 |
| Duraklayarak sürükleme | 6 | 0 | 0 | 167 / 167 | 151 / 373 |
| Tahtanın üstünde pencere | 2 | 0 | 0 | 167 / 167 | 3 / 78 |
| Boyut değişimi | 3 | 0 | 0 | 0 / 167 | 9 / 86 |
| Pencere taşıma | 5 | 0 | 0 | 0 / 167 | 18 / 134 |
| Kaybolma | 1 | 0 | 0 | 167 / 167 | 1 / 84 |
| Yeniden görünme | 2 | 0 | 0 | 200 / 233 | 2 / 68 |
| Yön değişimi | 2 | 0 | 0 | 167 / 167 | 2 / 48 |

Sıfır gecikme, konum değişmeden tahta taşındığında onayın sürmesidir. Zamanlar kare zamanıdır, işlem süresi eklenmelidir.

Şablon eşleştirme de yanlış onay vermedi, ama sarı vurgulu karelerde kararsız kaldığı için duran 33 bölümün 7'sini onaylamadı.

**Denetimin geçmişi.** Yalnızca skor ve kenar denetimiyle sürükleme dizisinde 8 karelik yanlış onay oluştu. Yer denetimi eklenince 0'a indi. Eşikler bu görüntülere bakılarak seçildi, bu yüzden sıfır değeri iyimserdir.

## Hız

RTX 4050 dizüstü, 1920×1080 çizilmiş görüntü, 744 piksellik tahta. Ortanca / p95:

| | CNN, GPU | CNN, CPU | Şablon, CPU |
|---|---:|---:|---:|
| Model (ms) | 9,2 / 9,7 | 134,4 / 140,5 | 35,1 / 36,3 |
| Bütün işlem, yeni konum (ms) | 25,4 / 42,7 | 153,7 / 179,3 | 47,2 / 64,1 |
| Bütün işlem, değişmeyen kare (ms) | 3,0 / 3,3 | 3,5 / 3,8 | 2,9 / 3,2 |

Gerçek pencere açıkken, bellekten 60 kare/s ve her karede başka konumla beş saniye:

| | CNN, GPU | CNN, CPU | Şablon, CPU | Hedef |
|---|---:|---:|---:|---:|
| Tanıma (1/s) | 23,2 | 6,7 | 18,4 | ≥ 10 |
| Pencere (kare/s) | 21,4 | 21,4 | 21,4 | ≥ 15 |
| Kareden sonuca, ortanca (ms) | 50,0 | 181,7 | 70,9 | < 150 |
| Kareden sonuca, p95 (ms) | 74,7 | 211,4 | 93,2 | |

CPU'daki CNN hedefleri karşılamadı. GPU'suz kullanımda şablon daha hızlıdır.

## Gizlilik

- Pencere açılırken ekran okunmaz, `R` da kullanıcı isteğiyle tek görüntü alır.
- Görüntü kaydı yalnızca `S` ile, `%LOCALAPPDATA%\ChessVision\live_snapshots` klasörüne yapılır.
- Ağ bağlantısı, başka programa tıklama, tarayıcı içeriğine erişim ve hamle önerisi yoktur.
- Pencere, yakalama açıkken ekran görüntülerinin dışında tutulur. Böylece kendi çizdiği tahtayı okumaz.

## Testler

531 test geçti, 1 test atlandı (fiziksel ekran testi, bilerek kapalı). Kapsam %98. `ruff check`, `ruff format --check` ve `pip check` temiz. 38 yeni test yalnızca proje çizimlerini ve eğitilmemiş küçük ağları kullanır. Mevcut testler silinmedi veya gevşetilmedi.

## Bilinen sınırlar

- Fiziksel ekranla doğruluk, hız ve pencereyi dışlama ölçülmedi.
- Tek yeşil-krem tema ve tek taş çizimi. Başka temada model de yer denetimi de geçerli değildir.
- Bir karenin tam ortasında 150 ms'den uzun tutulan taş, bırakılmış taştan ayırt edilemez.
- Taş görüntü dışındayken konum taş eksik okunur. "Only one square changed" notu bunu duyurur, engellemez.
- Tahtaya çizilen ok ve kareden taşan işaretler kararsız durum yaratabilir.
- Yönü kullanıcı seçer. Kısmen görünen tahta desteklenmez.
- Skor eşikleri kalibre edilmiş olasılık değildir.

## Elle deneme

1. `start_live.cmd` dosyasını açın. "READY, CAPTURE OFF" yazısını görün.
2. Bir analiz tahtası veya bitmiş oyun açın (yeşil-krem tema). Canlı maçta kullanmayın.
3. `SPACE` tuşuna basın. Tahta birincil ekranda değilse `N` ile değiştirin.
4. Yeşil çerçeveyi ve `STABLE` yazısını bekleyin. Siyah alttaysa `O` tuşuna basın.
5. 20 hamle yapın. Her hamleden sonra sağdaki tahtayı karşılaştırın, yanlış onayları ve onaylanmayan konumları sayın.
6. Bir taşı sürükleyip bekletin: durum `UNSTABLE` olmalı.
7. Tarayıcıyı küçültün: `LOST`, sonra `SEARCHING` görünmeli. Geri açınca yeniden onaylanmalı.
8. `Capture` ve `Capture to result` değerlerini not edin. Yanlış okumada `S` ile kaydedin.

## Faz 10 için hazır olan

`BoardState.confirmed`, yön ve `stable_updates` sayacı FEN'in taş yerleşimi bölümü için yeterlidir. Sıra, rok hakkı, geçerken alma ve sayaçlar görüntüden okunamaz, hamle geçmişinden çözülmelidir. Önce fiziksel deneme önerilir. Faz 10 başlamadı.

## Yeniden üretme

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m chessvision live --evaluate robustness
& $py -m chessvision live --evaluate transitions
& $py -m chessvision live --evaluate benchmark   # kısa süre pencere açar, ekranı okumaz
```

Raporlar `%LOCALAPPDATA%\ChessVision\specialist\live_reports` klasörüne yazılır.

Dersler: [90](90_real_time_inference.md) · [91](91_temporal_smoothing.md) · [92](92_frame_processing.md) · [93](93_gpu_inference.md) · [94](94_latency_ve_fps.md) · [95](95_board_state_management.md) · [96](96_real_time_error_analysis.md)
