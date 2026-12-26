# ChessVision AI 0.4.0 · Faz 4 mühendislik raporu

25 Aralık 2026 · Windows · Python 3.12.10 · CPU

**Karar.** Gruplu pilotun 6.500 örneği bütünlük denetimini geçti. Veri artırma deneylerine temel olacak temiz sürüm hazır. Bu aşamada model eğitilmedi, gerçek görüntü sınıflandırma başarısı ölçülmedi ve full profili çalıştırılmadı.

## 1. Sürüm ve veri akışı

Mevcut yakalama, tespit, izleme ve ızgara katmanları korunuyor. `src/chessvision/dataset` paketi şu sorumlulukları ayırıyor.

| Aşama | Modüller | Üretilen bilgi |
|---|---|---|
| Sözleşme | classes, models | 1.0 sınıf eşlemesi, üretim planı ve çizim ayarları |
| Konum ve bölüm | position_generator, dataset_splitter | Hamleler, FEN, kaynak grubu ve kotalar |
| Görüntü | board_renderer, piece_assets, themes | BGR tahta, kesin sınırlar ve silüet kapsama oranı |
| Etiket | labeler, Faz 3 GridExtractor | 64 kare, cebirsel adresler, kimlikler ve RGB değerleri |
| Seçim | dataset_builder, deduplication | Benzersiz örnekler, ret nedenleri ve devam günlüğü |
| Denetim | manifest, quality_control, statistics | CSV, JSONL, YAML, kayıt doğrulaması ve görsel raporlar |
| Kullanım | dataset_inspector, evaluation, real_import, cli | İnceleme, ayrı geometri deneyi ve elle onaylı aktarım |

### Yeniden üretim

İlk olarak 42 tohumlu smoke üretildi ve doğrulandı. Ardından 314159 tohumlu pilot üretildi. İki sürümde de `mixed` ve `grouped` kullanıldı. OneDrive altında çalışan proje için görüntüler eşitleme dizininin dışında `%LOCALAPPDATA%\ChessVision\datasets` altında saklandı.

| Profil | Sürüm klasörü |
|---|---|
| Smoke | `chessvision_v1_20261225_142023_smoke_5a9153af` |
| Pilot | `chessvision_v1_20261225_142200_pilot_8d25734c` |

Aynı kaynak kodu, bağımlılıklar ve planla tekrarlanan üretimde tohumlar, hamleler, çizim parametreleri, bölümler ve görüntü içerikleri karşılaştırılabilir. Sürüm kimliği ve zaman ölçümleri her koşuda değişir. Piksel karşılaştırması aynı çizim ve kütüphane sürümlerini gerektirir. Klasörü taşırken sürüm adını koruyun.

## 2. Konum ve otomatik etiketleme

Sekiz açılış dizisi, özel bir terfi dizisi, merkez ve rok tercihleri, taş alma ağırlıkları ve kalan taş sayısı hedefleri kullanıldı. Her oyunun tek son konumu adaydır. Oyunlar öğretici bir dağılım sağlamak için kurallara uygun üretilir. İnsan oyunlarının sıklıklarını taklit ettikleri varsayılmaz.

Pilotun 801 farklı kaynak oyunu ve dizilimi içinde 1 başlangıç, 335 açılış, 316 oyun ortası, 84 oyun sonu ve 65 seyrek konum vardı. 27 geçmişte terfi, 385 geçmişte rok görüldü. 322 konumda en az 28 taş vardı. Bu özellikler birbiriyle örtüşebilir. **746 oyun ve 746 dizilim** en az bir kabul edilmiş örnek verdi. Kalan 55 tahta da denetim için kaynak kayıtlarında yer alır.

Tahta kenarları 512, 640, 800, 1.024 ve 1.280 piksel arasından seçilir. Kenarlık varsa asıl ızgaranın dışında kalır. Taş ölçeği %78–96, kaymalar hücre boyutunun en fazla %3'üdür. İsteğe bağlı koordinatlar, iki yön ve kesintisiz yüzey dokusu üretimi çeşitlendirir. Silüetler yüksek çözünürlükte çizilir, önceden alfa ile çarpılmış renklerle küçültülüp zeminle birleştirilir.

Çizici sayısal indeks kullanır. Izgara çıkarıcı gerçek kenarlardan hesaplanan cebirsel adresi verir. Etiketleyici konumdaki taşı bu adresle sorgular ve [sınıf tablosuna](22_etiketleme.md) dönüştürür. İki yolun sonuçları ve maskenin görünürlüğü karşılaştırılır. Algılayıcı temiz üretim yoluna girmez. Her seçilmiş örnek 64 × 64 RGB uint8 kayıpsız PNG olarak saklanır.

## 3. Görsel çeşitlilik

![Aynı başlangıç sırası için özgün taş silüetleri](images/tas_stilleri.png)

Yukarıdaki görsel, ders için ayrıca çizilmiş başlangıç sıralarıdır. Asıl pilot galerisi sürüm altındaki `previews/contact_sheets/overview.png` dosyasındadır. `previews/class_samples` altında sınıf başına bir galeri vardır. `reports` içindeki `class_name.png`, `split.png`, `style.png` ve `theme.png` dağılımları gösterir.

| Yüzey ailesi | Tema ve kabul edilen örnek sayısı |
|---|---|
| Düz | garden 701, harbor 635 |
| Ahşap | walnut 688, birch 766 |
| Arduvaz | midnight 625, graphite 642 |
| Damarlı | orchid 537, glacier 696 |
| Dokuma | terracotta 651, lagoon 559 |

Taş tasarımları regent 1.332, facet 1.126, vault 1.323, spire 1.263 ve seal 1.456 örnekte kullanıldı. Boş karelerde stil bilgisi kaynak tahtaya aittir. Her sınıf on temada ve beş stilde temsil edildi. 2.958 karede beyaz, 3.542 karede siyah alttaydı.

## 4. Ölçümler

| Ölçüt | Smoke | Pilot |
|---|---:|---:|
| Deneme sayısı | 38 | 876 |
| Çizilen kaynak tahtalar | 38 | 801 |
| Aday hücre | 2.432 | 51.264 |
| Kabul | 260 | 6.500 |
| Ret | 2.172 | 44.764 |
| Sınıf başına eğitim / doğrulama / test | 14 / 3 / 3 | 350 / 75 / 75 |
| Toplam eğitim / doğrulama / test | 182 / 39 / 39 | 4.550 / 975 / 975 |
| Kabul edilenlerde birebir kopya | 0 | 0 |
| Yakın çift / bölümler arası yakın çift | 3 / 2 | 305 / 148 |
| Ölçülen üretim süresi | 8,83 sn | 135,05 sn |
| Kabul edilen örnek / sn | 29,44 | 48,13 |
| Örneklenen en yüksek üretim belleği (RSS) | 102,80 MiB | 123,18 MiB |
| Rapor ve önizlemelerle toplam bayt | 3.092.730 | 35.947.507 |
| Toplam MiB | 2,95 | 34,28 |

Süreler konum üretimi, çizim, etiketleme, seçim ve görüntü yazımı için deneme sürelerinin toplamıdır. SQLite işlem sonlandırmaları, son manifestler ve denetim ayrıca zaman alır. RSS her deneme sonunda örneklendiği için kısa süreli bellek zirvelerini kaçırabilir. Dosya boyutları mantıksal bayt toplamıdır.

Pilot retleri aynı tahtada daha önce seçilmiş sınıftan 26.081, dolu kotadan 14.873, özdeş RGB içeriğinden 3.719 ve yinelenen düz yüzey tasarımından 91 hücredir. Tek bir aday ilk ret gerekçesine yazılır. Seçim aynı tahtadan sınıf başına en fazla bir örneğe izin verir.

### Eğitim ön işlemesi

Yalnızca 4.550 eğitim görüntüsünde 0–1 aralığındaki RGB kanalları için hesaplandı. Doğrulama ve test görüntülerini istatistik hesabına eklemeyin.

| Kanal | Ortalama | Standart sapma |
|---|---:|---:|
| R | 0,585573 | 0,310810 |
| G | 0,587281 | 0,273337 |
| B | 0,562853 | 0,255162 |

### Kabul edilen pilot görüntüleri

| Kimlik | Sınıf | Eğitim | Doğrulama | Test | Toplam |
|---:|---|---:|---:|---:|---:|
| 0 | empty | 350 | 75 | 75 | 500 |
| 1 | white_pawn | 350 | 75 | 75 | 500 |
| 2 | white_knight | 350 | 75 | 75 | 500 |
| 3 | white_bishop | 350 | 75 | 75 | 500 |
| 4 | white_rook | 350 | 75 | 75 | 500 |
| 5 | white_queen | 350 | 75 | 75 | 500 |
| 6 | white_king | 350 | 75 | 75 | 500 |
| 7 | black_pawn | 350 | 75 | 75 | 500 |
| 8 | black_knight | 350 | 75 | 75 | 500 |
| 9 | black_bishop | 350 | 75 | 75 | 500 |
| 10 | black_rook | 350 | 75 | 75 | 500 |
| 11 | black_queen | 350 | 75 | 75 | 500 |
| 12 | black_king | 350 | 75 | 75 | 500 |
| | **Toplam** | **4.550** | **975** | **975** | **6.500** |

Görüntülerin kendi boyutu 23.057.648 bayttır. Kalan alan manifestler, kayıtlar ve görsel raporlara aittir.

## 5. Bütünlük ve yalıtım

Her iki sürümde de `training_ready=true`. Eksik, sahipsiz ve okunamayan görüntü, etiket uyuşmazlığı veya kota açığı saptanmadı. Hamleler tekrar oynandı, FEN ve çizim planı kontrol edildi. PNG’ler yeniden çizilen RGB dizileriyle piksel düzeyinde eşleşti.

Oyun, tahta, konum, taş dizilimi, kaynak örnek ve görüntü parmak izi üzerinden yapılan bölümler arası denetimlerin her birinde sıfır çakışma görüldü. Türetilmiş artırma örnekleri henüz yoktur. Bu yalıtım her sürümün kendi bölümleri için geçerlidir. Smoke ve pilotu tek deneyde birleştirmeyin.

Aynı sınıfta 64 bitlik fark özetleri en fazla iki bitte ayrılan ve 9 × 8 RGB görüntülerinde ortalama mutlak farkı en fazla 6 olan çiftler incelemeye ayrıldı. Tüm 305 çift pilot inceleyicisinde D ile görülebilir. Daha büyük sürümlerde sayım tam tutulur, inceleme listesi 10.000 çiftle sınırlıdır. Yakınlık tek başına eleme nedeni değildir.

| Çift | Aynı bölüm | Farklı bölümler | Toplam |
|---|---:|---:|---:|
| Boş kareler | 109 | 105 | 214 |
| Taşlı kareler | 48 | 43 | 91 |
| Toplam | 157 | 148 | 305 |

### Doğal dağılım ve algılayıcı deneyi

Pilotun test bölümündeki 113 kaynak tahtanın 7.232 karesi kota uygulanmadan değerlendirildi. Bunların 4.589'u boştu. Algılayıcı 113 tahtayı buldu. Ortalama tahta IoU ve kare IoU 1,0000, uçtan uca en az 0,95 IoU sağlayan kare oranı %100 oldu. Bu deney doğrudan çizilmiş, tamamen görünür, en fazla dar bir kenarlık taşıyan tahtalar kullanır. Karmaşık bir ekranın yerini tutmaz. Faz 3'teki geniş sahne deneyi farklı koşulları ölçer. Sonuçlar bir taş tanıma modelinin başarısını göstermez.

## 6. Bağımlılıklar ve varlıklar

Mevcut Python 3.12.10 sanal ortamına eklenen [python-chess 1.999](https://pypi.org/project/python-chess/1.999/) üst paketi ve [chess 1.11.2](https://pypi.org/project/chess/1.11.2/) kural kütüphanesinin yazarı Niklas Fiekas'tır. Her ikisi GPL-3.0-or-later olarak bildirilmiştir. Uygulama dağıtımı planlandığında bağımlılıkların lisans koşullarını ve kaynak kodu sunumunu ayrıca inceleyin.

Kurulu ortamın paket üst verilerine göre diğer sürümler ve lisans bildirimleri aşağıdadır. Dağıtımda pakete eklenmiş üçüncü taraf bileşenlerin kendi bildirimleri de incelenmelidir.

| Paket | Sürüm | Bildirim |
|---|---|---|
| NumPy | 2.5.5 | BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0 |
| opencv-python | 5.1.0.95 | Apache-2.0 |
| MSS | 10.2.0 | MIT |
| psutil | 7.2.2 | BSD-3-Clause |
| PyYAML | 6.0.5 | MIT |
| pytest, pytest-cov, Ruff | 9.2.0, 7.1.0, 0.17.8 | MIT |
| coverage | 7.18.0 | Apache-2.0 |

Taş silüetleri ve tahta yüzeyleri ChessVision AI için kodla oluşturulmuştur. Platform simgesi, hazır taş takımı veya dışarıdan alınmış doku kullanılmadı. `piece_assets.ASSETS` ve sürümün `dataset_config.yaml` dosyası kaynak, tasarım kimliği ve ChessVision AI atfını taşır. Özgün görseller için ayrıca açık lisans tanımlanmadı. Gerçek görüntüler bu kayda dahil değildir.

## 7. Testler ve Faz 5 kararı

Önceki 134 teste 46 test eklendi. Son koşuda 180 test geçti. Kullanıcı etkinleştirmesi gerektiren fiziksel ekran deneyi atlandı. Kapsam dışlama ayarları değiştirilmeden 3.288 çalıştırılabilir satırın 3.215'i kapsandı (%97,78). Ruff denetimi, biçim denetimi ve pip bağımlılık denetimi geçti.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pytest -q -rs --cov=chessvision --cov-report=term
& $py -m coverage report --precision=2
& $py -m ruff check .
& $py -m ruff format --check .
& $py -m pip check
```

[PowerShell üretim, doğrulama, devam, inceleme ve elle aktarım komutları](../README.tr.md#faz-4--sentetik-veri-kümesi) proje kılavuzundadır.

### Full üretiminden önce

1. Önce bölümler arası 43 taşlı ve 105 boş çifti gözden geçirin. Tekrarlanan tasarım, koordinat yazısı ve zemin benzerliğini ayrı değerlendirin. Test sonuçlarına bakarak üretim parametreleri seçmeyin.
2. Görülmemiş stil için ayrı bir `--protocol style` deneyi planlayın. Mevcut pilotun eğitiminde seal bulunduğundan bu iki protokolü birbirine karıştırmayın.
3. İzinli gerçek dışa aktarımları bilinen FEN ve yönle elle doğrulayın. Gerçek görüntülerin ayrı kalmasını ve testteki oyunların eğitimden uzak tutulmasını sağlayın.
4. Faz 5'te artırmayı yalnızca eğitim bölümüne uygulayın. Kaynak örnek kimliğini koruyun. Doğrulama ve test görüntülerini sabit tutun.
5. Full için tahmini alan 1.515.971.520 bayttır. Geçici dosyalara da yer ayırın. Kullanılabilir benzersiz örnek sayısı ve süreler bu ölçekte henüz sınanmadı. Kota açığı olursa üretim raporunu inceleyin.
