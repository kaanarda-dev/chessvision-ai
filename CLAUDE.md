# ChessVision AI

Dijital satranç tahtasını ekran görüntüsünden anlayan masaüstü uygulaması. Hedef: tahtayı bul, 64 kareyi çıkar, kendi CNN'imizle taşları tanı, FEN üret, eğitsel analiz sun. İnsanlar arası maçlarda gizli yardım hedef dışıdır.

- **Sürüm:** 0.11.1 · **Faz:** 11 (Stockfish analizi) ve 11.1 (rozetler, oyun sonu) yazılımı tamamlandı, 11.1 düzeltmesi gerçek ekranda doğrulanmadı, gerçek motorla sınandı, fiziksel ekranla birlikte denenmedi. Faz 10 gerçek ekranda bir kez elle gösterildi (20 yarım hamle, tek gözlem). Faz 12 başlamadı. 8.4.2: ayrılmış 10 gerçek tahtada altı özel ağ ve şablon eşleştirme 640 / 640 kare, 10 / 10 tahta, Model C 0 / 10 tahta. Tek tema ve boyut, 84 farklı kare, genelleme garantisi değil. Genel Model C, epoch 28, 8.3'te: sentetik bilinen stillerde hatasız, 15 gerçek tahtada taşların %77'si, uçtan uca %60'ı, **0 tam tahta**. Hepsi başlangıç konumu.
- **Güncel durum:** @docs/PROJECT_STATUS.md
- Yol haritası: `docs/ROADMAP.md` · Deneyler: `docs/EXPERIMENTS.md` · Mimari: `docs/ARCHITECTURE.md`

## İletişim

- Kullanıcıya yazılan her açıklama, rapor ve ders **Türkçe** ve doğru yazımlı olmalı. Kod, tanımlayıcılar ve docstring'ler İngilizce kalır.
- Proje sahibi üçüncü sınıf bilgisayar mühendisliği öğrencisi. Amaç hem çalışan ürün hem öğrenme: algoritmanın neden seçildiğini, matematiğini, veri akışını ve ölçüm yöntemini açıkla.
- Ölçülmemiş sayı yazma. Sentetik ile gerçek görüntü, tanılama ile eğitilmiş model, hedef ile ölçüm ayrımını açık tut.

## Ortam ve komutlar

Python 3.12, mevcut `.venv`, Windows PowerShell. Global kurulum yapma.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cu132
& $py -m chessvision --help              # önizleme (yakalama kapalı açılır)
& $py -m chessvision dataset --help      # Faz 4
& $py -m chessvision augment --help      # Faz 5
& $py -m chessvision model --help        # Faz 6
& $py -m chessvision train --help        # Faz 7
& $py -m chessvision evaluate styles --help  # Faz 8.2
& $py -m chessvision evaluate real --help    # Faz 8.3
& $py -m chessvision specialist --help       # Faz 8.4, train / evaluate / results 8.4.2'dir
& $py -m chessvision live --help             # Faz 9 ve 10, pencere yakalama kapalı açılır
& $py -m chessvision track --help            # Faz 10, inspect / evaluate / sessions, ekransız
& $py -m chessvision engine --help           # Faz 11, install / status / analyze / benchmark
& $py -m pytest -m stockfish -q          # gerçek motor testleri, kurulu değilse atlanır
& $py -m pytest -q                       # testler, GPU yoksa GPU testleri atlanır
& $py -m ruff check . ; & $py -m ruff format --check . ; & $py -m pip check
```

Testleri hızlandırmak için `tests/ml` ile kalan testleri ayrı süreçlerde çalıştır (`COVERAGE_FILE` ayrı olmalı, sonra `coverage combine`). `pythonw ... preview` veya `inspect` süreci açık bir pencere olabilir, izinsiz kapatma.

## Kaynak kod

`src/chessvision/`: `capture`, `processing`, `detection`, `grid`, `visualization`, `dataset`, `augmentation`, `core`, `evaluation`, `specialist`, `live`, `tracking`, `engine`, `ml` (`core`, `models`, `data`, `diagnostics`, `training`, `specialist`). Ayarlar: `config.yaml`, `augmentation.yaml`, `ml.yaml`, `specialist.yaml`. Canlı ayarlar `config.yaml` içindeki `live`, `tracking` ve `engine` bölümlerindedir. PyTorch yalnızca `ml` içinde içe aktarılır, diğer komutlar onsuz çalışmalıdır.

## Veri

- Proje OneDrive altında olduğunda veri `%LOCALAPPDATA%\ChessVision\datasets`, raporlar `augmentation_runs` ve `model_runs`, eğitim çalışmaları `experiments`, Faz 8.2 verisi ve sonuçları `evaluations` klasöründedir. Kodda `dataset.manifest.default_root()` kullan, kullanıcıya özgü yol yazma.
- Ana veri: `chessvision_v1_20261225_142200_pilot_8d25734c`. 6.500 kare, 64×64 RGB uint8 PNG, sınıf başına 350/75/75. Klasör adı tohum hesabına girer, **değiştirme**. Pilotu yeniden üretme, üzerine yazma.
- Düzen: `{train,validation,test}/{class}/*.png`, `manifests/`, `reports/`.

### Değişmez sınıf sırası (`dataset/classes.py`)

0 empty · 1–6 white pawn, knight, bishop, rook, queen, king · 7–12 black (aynı sıra). Tek kaynak bu dosyadır, klasör sırasından türetme.

### Normalizasyon ve sızıntı

- `(piksel / 255 − mean) / std`, yalnızca o sürümün **eğitim** istatistikleriyle. Uygulayan tek yer `augmentation.loader.Normalizer`. İkinci kez uygulama.
- Rastgele artırma yalnızca eğitimde. Doğrulama ve test deterministik.
- Pilotun test bölümü 8.1'de C ile bir kez ölçüldü. Yeni model veya ayar seçmek için kullanma, yeniden açma. `open_split(..., final_evaluation=True)` yalnızca son ölçüm içindir. Testlerde sentetik veri kullan.
- Yeni çizimler yalnızca `evaluation/artwork.py` içindedir. `dataset` içindeki `STYLES` ve `THEMES` listelerine ekleme, aynı tohum başka veri üretir. Çizimleri tahminleri gördükten sonra değiştirme.
- `styles_v1` stilleri eğitime alınırsa bağımsız ölçüm için yeni stiller gerekir.
- Gerçek ekran görüntüleri (`external_data`, `evaluations\real`) ve onlardan üretilen her resim yerel kalır: Git, CI, sürüm dosyası ve belgelere koyma, eğitimde kullanma. Belgelere yalnızca sayı içeren grafik girer. Dondurulmuş `real_v1` referansını değiştirme.
- 8.3 sonuçları görüldü. Bu görüntülerle seçilen bir model için bağımsız ölçüm sayılmazlar.
- Özelleşmiş veri `%LOCALAPPDATA%\ChessVision\specialist` klasöründedir, Git'e girmez. Kabul edilen dosyaları elle değiştirme, düzeltme yeni revizyondur. Kullanıcı adına tahta kabul etme. Çizilmiş tahtalar (`rendered`) yalnızca eğitime girer, gerçek görüntü diye sayma.
- 8.4.2'nin on `final` tahtası bir kez açıldı (`specialist/experiments/final_access.json`). Defteri silme, yeni model için yeni tahta gerekir. Referans ekranı 8.3'teki `boards_13` ile neredeyse aynıdır, eğitime girerse o tahta bağımsız sayılmaz.
- Canlı tanıma: `live.recognizer.Recognizer` tek çekirdektir, pencere ve oynatma aynı kodu kullanır. Yalnızca `BoardState.confirmed` onaylı konumdur. Şüphe denetimi tahmini düzeltmez. Görüntü yalnızca `S` ile kaydedilir (`live_snapshots`). Ölçüm raporları `specialist\live_reports` içindedir.
- Oyun takibi: girdi yalnızca `BoardState.confirmed`. `Tracker` saat ve ekran bilmez, `TrackingService` iş parçacığıdır, pencere yalnızca `Snapshot` okur. Ağaçtan düğüm silinmez. Bilinmeyen FEN alanı tahmin edilmez, `full_fen` o zaman `None`'dır. Geçerken alma karesi yalnızca yasal alma varsa yazılır. Oturumlar `sessions` klasöründedir, Git'e girmez. Ölçümler `specialist\tracking_reports` içindedir.
- Şüpheli tahta: `BoardState.evidence` onay değildir. `Tracker.assist` yalnızca hamlenin kareleri görünürken ve tek yasal sonuç varken kabul eder, `assisted` diye etiketler. Eşikleri gevşetme, motor önerisini kanıt sayma. `S` teşhis kaydı bütün ekranı içerebilir, Git'e girmez. Yinele: `live --diagnose`.
- Motor: girdi yalnızca doğrulanmış `AnalysisPosition`, ağ çıktısı asla. Puanlar beyazın bakışındandır, dönüşüm tek yerdedir. Sonuç istek numarası ve konum anahtarıyla denetlenmeden gösterilmez. Analiz kendiliğinden başlamaz. Stockfish 19 `%LOCALAPPDATA%\ChessVision\engines` klasöründedir (GPL-3.0), ikili dosya ve NNUE Git'e girmez. Ölçümler `engines\reports` içindedir, başka yük varken ölçme.
- Veri imzası veya denetim hatasını atlatma, nedenini bul.
- Sürüm yükseltirken `dataset_builder.COMPATIBLE` listesini, `pyproject.toml` ve `config.yaml` sürümünü birlikte güncelle, sonra `pip install --no-deps -e .` çalıştır.

## Deneyler

- Tohum, veri sürümü ve imzası, ayarlar, paket sürümleri kaydedilir. Ayarlar `ml.yaml`'dadır. Kıyaslama önerisini sessizce ayara yazma.
- Sıra ve artırma `(seed, version, sample, epoch)` ile belirlenir. Her epoch'tan önce `loader.sampler.set_epoch(n)` çağır.
- GitHub deposu `kaanarda-dev/chessvision-ai`, ana dal `main`. Commit e-postası depoya özel noreply adresidir, kişisel adres kullanma. Gönderimden önce kullanıcı onayı al. CI Windows'ta CPU ile çalışır.
- Checkpoint'ler git dışındadır: `experiments/<çalışma>/<deney>/{best,last}.pt`. `kind="diagnostic"` üretim modeli değildir.
- Özel ağlar `specialist/experiments/phase842_*` içindedir. `protocol.json` ve `selection.json` özetle korunur, elle değiştirme. İnce ayar modeli Model C'nin normalizasyonunu kullanır, doğru değeri checkpoint'ten al.
- `train --all` yeni bir çalışma başlatır. Yarım kalanı `--resume` ile sürdür, tamamlananı yineleme.
- Deneyler yalnızca artırma profilinde farklılaşır. Sonuç görüldükten sonra ayar değiştirme, yeni hipotezi `docs/EXPERIMENTS.md` içine yaz.

## Bilinen sınırlar

- Takip, üç veya daha çok kaçan yarım hamlede eşitlemeyi kaybeder. Aynı görünen konumlar arası atlama görülemez.
- Süreli ve çok iş parçacıklı analiz aynı sonucu yinelemez. Yalnız FEN tekrar geçmişi taşımaz.
- Canlı tanıma tek yeşil-krem temaya özeldir. Fiziksel ekranla doğruluk ve hız sistematik ölçülmedi. Kare ortasında uzun tutulan taş ayırt edilemez. CPU'da CNN saniyede 10 okumaya ulaşmaz.
- Gerçek görüntüde en zayıf nokta taş çizimidir (C'de siyah şah 1/15). C, taş dokulu temada boş kareleri at sanar. Algılayıcı 15 görüntüden 3'ünü bulamadı. Küçük tahtalarda konum hatası kare hizasını belirgin bozar.
- Yeni taş çizimlerinde başarı stile göre değişir (C, D4: `heritage` %98,8, `contour` %63,1). Yeni temalar tek başına hata üretmedi. Artırma karşılaştırması tek tohumludur.
- Doğrulama tavana ulaştı (üç deneyde 975/975). Eğitimle aynı tema ve taş stillerini paylaşır, artırma profillerini ayıramaz.
- Artırma retleri neredeyse tümüyle piksel kırpılmasından ve beyaz taşlarda daha sık (STANDARD: beyaz %7,86, siyah %2,82).
- GPU 6 GB VRAM'li dizüstü RTX 4050. Ağ küçük, darboğaz CPU'daki veri hattı.

## Çalışma kuralları

- Önce incele, sonra değiştir. Çalışan bileşeni gereksiz yere yeniden yazma. Gereksiz bağımlılık ekleme.
- Fiziksel ekran yakalamayı kendiliğinden başlatma. Canlı maçta hamle yardımı ve otomatik fare/klavye ekleme. Yıkıcı git işlemi, uzak push ve veri/checkpoint yükleme yapma.
- Mevcut testleri silme, kapsam dışlamalarıyla oynama.
- Dersler `docs/NN_konu.md`, faz raporu `docs/faz_N_raporu.md`. Her faz sonunda README.md (İngilizce), README.tr.md, CHANGELOG, bu dosya ve dört durum belgesini güncelle.
