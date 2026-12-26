# ChessVision AI 0.5.0 · Faz 5 mühendislik raporu

25 Aralık 2026 · Windows · Python 3.12.10 · NumPy 2.5.5 · opencv-python 5.1.0.95

**Sonuç.** Kaynakları doğrulanan pilot, kontrollü bir başlangıç eğitimi ve ilerideki veri yükleyici entegrasyonu için kullanılabilir. Bu fazda yalnızca görüntü işleme, veri aktarımı ve yazılım davranışı ölçüldü. Sınıflandırma sonucu yoktur.

## 1. Kaynak veri ve değişiklik sınırı

Kullanılan sürüm `chessvision_v1_20261225_142200_pilot_8d25734c` olarak kayıtlıdır. Faz 4'teki `procedural-v1` çizici ve 1.0 sınıf sözleşmesi korundu. Ek paket kurulmadı. Uygulama mevcut sanal ortamda 0.5.0 olarak yeniden kuruldu.

Kaynakta `flags.json` boştu. Önceki kalite raporunda `training_ready=false` ve `Manual review: revalidate` vardı. Faz 4 inceleyicisi bir işaret kaldırıldığında yeniden doğrulama ister. Bu kayıt kaynakta korundu. Faz 5 denetimi tüm hamleleri tekrar oynattı, görüntüleri yeniden çizdi ve sonuçları farklı bir klasöre yazdı. Yeni denetimin sonucu `verified=true` ve `training_ready=true` oldu. Açık inceleme kaydı, bozuk dosya, eksik görüntü, hatalı etiket, kota açığı, piksel özeti uyuşmazlığı ve tam kopya bulunmadı.

| Bölüm | Sayı | Sınıf başına | Kullanım |
|---|---:|---:|---|
| Eğitim | 4.550 | 350 | Deney, galeri, normalizasyon istatistikleri |
| Doğrulama | 975 | 75 | Kaynak denetimi ve dönüşüm yalıtımı |
| Test | 975 | 75 | Kaynak denetimi ve dönüşüm yalıtımı |

Kaynak dosyaların tamamı RGB olarak doğrulandı. Her bir PNG 64 × 64 × 3 uint8 biçimindedir. Veri sürümünün raporu ve manifestleri değişirse dış doğrulama kaydı geçersiz olur. Okunan örneklerin piksel özeti her seferinde denetlenir.

## 2. Yakın çiftler

Yedi sayfada her çiftin iki özgün karesi ve dört kat büyütülmüş mutlak piksel farkı incelendi. Önce 43 taşlı çift, ardından 105 boş çift karşılaştırıldı. Bu inceleme yalnızca kaynak yalıtımı içindir. Profil aralıkları nihai test görüntülerine göre seçilmedi.

| Görsel bulgu | Çift |
|---|---:|
| Aynı taş tasarımı, farklı konum, ölçek veya kenar örneklemesi | 32 |
| Farklı taş çizimleri, aynı sınıf ve benzer dış hatlar | 11 |
| Düz zemin, farklı küçük koordinat yazıları veya yazısız yüzey | 103 |
| Benzer dokulu zemin | 2 |
| Toplam | 148 |

Aynı yerde iki maskenin de sıfır olduğu pikseller karşılaştırıldığında 33 çiftte görünür zemin özdeşti. Bu sayım üstteki kategorilerle örtüşür. 43 taşlı çiftin hiçbirinde yeniden oluşturulan iki kapsama maskesi birebir aynı değildi. İlk otomatik taramada farklı çizimler nedeniyle açık kalan 4, 9, 16, 23, 25, 26, 29, 37, 38, 39 ve 42 numaralı çiftler görsel olarak incelendi. Bunlarda örneğin filin kesik çizgisi, şahın tacı ve taban biçimi değişirken genel şekil benzer kalıyordu. Son incelemede açıklanamayan çift kalmadı. Oyun, dizilim, tahta veya içerik çakışması bulunmadı. Etiket, dosya veya bölüm değişikliği yapılmadı.

`audit/pairs.csv` ve `audit/comparison.json` otomatik sınıflandırmayı, `audit/visual_review.csv` ve `audit/visual_review.json` bu pilota ait görsel inceleme kararlarını saklar. Aday listesi benzerlik eşiğiyle sınırlıdır. Benzer tüm olası görsellerin tarandığı iddia edilemez.

## 3. Mimari ve uygulanan dönüşümler

- `audit.py` ile `review.py` kaynak denetimi ve çift incelemesini eğitimden ayırır.
- `models.py`, `presets.py` ve `reproducibility.py` geçerli aralıkları ve örnek bazlı yerel rastgele sayı üretecini tanımlar. Anahtar global tohum, veri sürümü, örnek kimliği, epoch ve görünüm numarasından türetilir. İşçi sırası ve Python'un süreç bazlı hash değeri kullanılmaz.
- `pipeline.py` bölüm denetiminden sonra `transforms.py` üzerinden işlemleri seçer. Uygulama sırası zemin vurgusu, birleşik geometrik dönüşüm, fotometrik işlemler ve görüntü bozulması biçimindedir. Başlangıç görüntüsü kopyalanır. Sınıf kimliği değiştirilmez.
- `masks.py` aynı prosedürel varlığın alfa kanalını kaynak reçetesiyle 64 × 64 boyutuna getirir. Seçili kare, son hamle ve tahta tonu yalnızca maskesi sıfır olan piksellerde uygulanır. Güvenilir maske yoksa bu adım atlanır.
- `geometric.py` medyan RGB kenar dolgusu ve doğrusal interpolasyon kullanır. En fazla ±2 piksel kayma, %95–105 ölçek, isteğe bağlı 3° dönüş ve 63 pikselden yeniden örnekleme vardır. Kırpma, bağımsız kayma veya ölçekle birleştirilmez. Gerçek komşu kare içeriği eklenmez.
- `photometric.py` parlaklık, kontrast, gama ve doygunluk için en geniş durumda 0,85–1,15 kullanır. Standart renk tonu ±3° aralığındadır. Kayan noktalı RGB ve HSV işlemleri sonrası sınırlandırma uygulanır.
- `degradation.py` 3 × 3 Gauss bulanıklığı, σ ≤ 4 gürültü, 40–64 piksel ara çözünürlük ve 75–100 JPEG kalitesini destekler. JPEG bellek içindedir. OpenCV'nin BGR sınırlarında açık dönüşüm yapılır.
- `validation.py` tür, boyut, uç değerler, kontrast, keskinlik, taş tonu ve silüet korumasını sınar. `loader.py` yalnızca gereken görüntüleri okur. `preview.py`, `statistics.py` ve `cli.py` görsel karşılaştırmaları, raporlamayı ve komutları sunar.

### Profiller

| Profil | Doğrudan geçiş olasılığı | En çok işlem | En çok bozulma | Amaç |
|---|---:|---:|---:|---|
| NONE | %100 | 0 | 0 | Başlangıç karşılaştırması |
| LIGHT | %38 | 2 | 0 | Hafif parlaklık, kontrast ve ±1 piksel |
| STANDARD | %15 | 3 | 1 | Dengeli başlangıç, dönüş kapalı |
| STRONG | %4 | 5 | 2 | Deneysel, dönüş açık |
| LOCALIZATION | %8 | 2 | 0 | Kare hizası ve ölçeği |
| DEGRADATION | %8 | 2 | 2 | Çözünürlük ve görüntü kalitesi |

Doğrudan geçiş olasılığı toplam değişmeden kalma oranından farklıdır. Hiçbir işlemin seçilmemesi, etkisiz bir parametre, tek renkli zemin veya geri dönüş de aynı görüntüyü verebilir. [YAML örneği](../augmentation.yaml) profil varsayılanlarını gösterir. Yansıtma, renk tersleme, perspektif, ağır kırpma, elastik deformasyon, MixUp ve CutMix uygulanmaz.

## 4. Eğitim verisi hattı

`Dataset` yalnızca manifest kayıtlarını bellekte tutar. Her örneğin özgün RGB verisi dönüşümden önce doğrulanır. Görüntü artırıldıktan sonra float32 dönüşümü, 255'e bölme ve eğitim istatistikleriyle kanal standardizasyonu uygulanır. Son adım HWC veya CHW düzenidir. Etiketler int64 türündedir. `drop_last` varsayılan olarak kapalıdır.

4.550 öğrenme görüntüsündeki kanal başına 18.636.800 pikselden yeniden hesaplanan değerler eski kayıtlarla eşleşti.

| Kanal | Ortalama | Standart sapma |
|---|---:|---:|
| R | 0,585573091 | 0,310809584 |
| G | 0,587281206 | 0,273337189 |
| B | 0,562852561 | 0,255162427 |

Her veri sürümü kendi istatistiklerini kullanır. Formül z = (p / 255 − μ) / σ şeklindedir. Ters işlem görsel inceleme içindir. Girdi türü denetimi çift standardizasyonu önler.

## 5. Eğitim görüntülerindeki deney

Tohum 42 ve epoch 0 ile beş profilin her biri için 4.550 örnekten ikişer görünüm üretildi. Her profilde 700 boş, 8.400 taşlı görüntü değerlendirildi. Toplam 45.500 görünüm bellekte işlendi. Yeniden kullanılacak artırılmış bir eğitim klasörü oluşturulmadı.

| Profil | Değişmedi | Ret gören görünüm | Reddedilen deneme | Özgüne dönüş | Uç değerler |
|---|---:|---:|---:|---:|---:|
| LIGHT | %65,24 | %2,20 | 221 (%2,37) | 2 (%0,022) | %0,655 |
| STANDARD | %22,49 | %4,65 | 489 (%5,10) | 10 (%0,110) | %0,686 |
| STRONG | %5,07 | %7,55 | 790 (%8,00) | 15 (%0,165) | %0,819 |
| LOCALIZATION | %13,47 | %0,05 | 5 (%0,05) | 0 | %0,406 |
| DEGRADATION | %18,88 | %0,25 | 23 (%0,25) | 0 | %0,709 |

Uç değer yüzdesi 0 veya 255 olan kanal elemanlarının oranıdır. Özgün görüntülerde %0,474 idi. Ret gören görünüm oranı en az bir reddi olan çıktıları sayar. Deneme oranı yeniden denemeleri de paydaya alır. Üç denemenin de reddedildiği 27 görünüm güvenli biçimde özgün örneğe döndü. Bir geri dönüş değişmeyenler içinde de sayılır.

| Profil | Ort. parlaklık farkı | Ort. kontrast farkı | Ort. mutlak parlaklık farkı | Ort. mutlak kontrast farkı |
|---|---:|---:|---:|---:|
| LIGHT | −0,205 | −0,107 | 0,843 | 0,463 |
| STANDARD | −0,242 | −2,204 | 3,510 | 2,882 |
| STRONG | −0,508 | −4,572 | 6,559 | 5,267 |
| LOCALIZATION | −0,024 | −2,023 | 0,480 | 2,034 |
| DEGRADATION | −0,039 | −3,746 | 0,075 | 3,782 |

Parlaklık ve kontrast, 0–255 gri görüntüdeki ortalama ve standart sapmadır. Farklar dönüşüm sonrası değerden özgün değer çıkarılarak bulundu.

### Sınıflar ve kalite kontrolü

STANDARD için 489 reddin 487'si aşırı uç değer artışı, ikisi silüetin kenara ulaşması yüzündendi. Uç değer payında 10 yüzde puanından büyük artış reddedilir. Maske varsa düzeltilmiş ön plan alan oranı en az %99,5 olmalıdır. Taşlı karede diğer kontroller gri standart sapmasının en az 3 ve ilk değerin en az %45'i olması, Laplasyen varyansının ilk değerin en az %3,5'ini koruması ve koyu/açık taş tonunun tutarlı kalmasıdır. Bunlar sayısal güvenlik kontrolleridir. Semantik doğruluğun ispatı değildir.

| STANDARD sınıfı | Değişmedi | En az bir ret | Geri dönüş |
|---|---:|---:|---:|
| Boş | %24,71 | %1,86 | 0 |
| Beyaz piyon | %25,14 | %7,14 | 3 |
| Beyaz at | %21,86 | %9,00 | 3 |
| Beyaz fil | %24,71 | %5,29 | 2 |
| Beyaz kale | %21,14 | %8,14 | 0 |
| Beyaz vezir | %23,86 | %7,57 | 0 |
| Beyaz şah | %20,57 | %6,86 | 0 |
| Siyah piyon | %21,29 | %2,71 | 1 |
| Siyah at | %20,14 | %1,43 | 1 |
| Siyah fil | %19,86 | %2,57 | 0 |
| Siyah kale | %23,86 | %2,86 | 0 |
| Siyah vezir | %24,00 | %1,43 | 0 |
| Siyah şah | %21,29 | %3,57 | 0 |

Beyaz taşlarda açık piksellerden dolayı ret sıklığı daha yüksektir. STANDARD profilinde taşlı örneklerde en az bir ret oranı %4,88, boşlarda %1,86 oldu. Başlangıç karşılaştırmasında bu asimetri izlenmelidir. Eğitimin sonucunu görmeden sınıfa göre ayrı renk kuralları tanımlamak yeni bir görsel ipucu oluşturabilir.

STANDARD için son kabul edilen dönüşümlerde 2.210 kayma, 1.503 ölçek, 428 kırpma, 1.055 zemin vurgusu, 1.965 parlaklık, 1.912 kontrast, 1.251 gama, 1.256 doygunluk, 550 ton, 609 bulanıklık, 628 gürültü, 894 çözünürlük ve 774 JPEG işlemi kaydedildi. Bir örnek birkaç işlem içerebilir. Tüm profillerin sınıf, boş ve taşlı gruplarına ait 80 satırlık sonuçlar `evaluation.csv` ve `evaluation.json` dosyalarındadır.

## 6. Süre ve bellek

Deneyin görüntü yükleme ve ölçümler dahil süresi 206,63 saniye oldu. Saniyede ortalama 220,21 görünüm işlendi. Bir görüntü belleğe bir kez yüklenip on görünümde kullanıldı. Örneklenen en yüksek süreç belleği 130,64 MiB oldu.

| Bellek içi profil | Ortalama ms | Medyan ms | P95 ms | Görünüm/sn |
|---|---:|---:|---:|---:|
| LIGHT | 3,43 | 2,43 | 9,33 | 291,23 |
| STANDARD | 3,60 | 3,00 | 9,45 | 277,78 |
| STRONG | 4,97 | 4,30 | 12,51 | 201,36 |
| LOCALIZATION | 3,27 | 2,93 | 8,44 | 306,17 |
| DEGRADATION | 3,48 | 3,03 | 8,62 | 287,77 |

Ayrı CPU kıyaslamasında her grup boyutuna aynı sıradaki 2.048 gerçek eğitim örneği verildi. Tablo yükleme, artırma, standartlaştırma ve birleştirme dahil **grup başına** gecikmeleri gösterir. Tek işlemli ölçümde ekran yakalama, GPU aktarımı ve model hesabı yoktur.

| Boyut | Grup sayısı | Ort. ms | Medyan ms | P95 ms | Görüntü/sn | En yüksek RSS MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.048 | 15,86 | 13,38 | 31,41 | 63,06 | 127,77 |
| 16 | 128 | 280,57 | 270,05 | 423,08 | 57,03 | 130,57 |
| 32 | 64 | 512,69 | 504,92 | 686,72 | 62,42 | 131,82 |
| 64 | 32 | 857,94 | 812,97 | 1.107,38 | 74,60 | 135,08 |
| 128 | 16 | 2.103,73 | 2.145,99 | 2.412,34 | 60,84 | 137,27 |

| Boyut | Dosya, doğrulama ve çözme ms/örnek | Artırma ms/örnek | Standardizasyon ve birleştirme ms/örnek |
|---:|---:|---:|---:|
| 1 | 6,77 | 8,44 | 0,64 |
| 16 | 7,44 | 9,52 | 0,58 |
| 32 | 7,09 | 8,40 | 0,53 |
| 64 | 5,76 | 7,10 | 0,55 |
| 128 | 6,85 | 8,93 | 0,66 |

Bellek örneklemesi kısa süreli zirveleri kaçırabilir. Dosya önbelleği temizlenmedi. Profillerin aynı örneği paylaştığı deneyle ayrı kıyaslama farklı çalışma koşullarında yürütüldü. Sonuçlar tek makinede örnek ölçümlerdir. Özellikle 128'lik gruptaki P95 yalnızca 16 gruba dayanır. 64 bu koşuda en yüksek aktarım hızını verdi. Gelecekteki bir CNN için en uygun grup boyutunu model belleği ve hesap yükü de belirleyecektir.

## 7. Doğrulama ve teslim

İşlem öncesinde ve sonrasında sıralı göreli dosya adları ve dosya içerikleriyle hesaplanan SHA-256 değeri aynıydı.

```text
e64b5c020ca9dfc53a6a1ffc53c4d287c18d88f3b13a4c68e1f63d78132d2d2f
```

Ayrıca STRONG seçilerek epoch 5 ve görünüm 2'de tüm 975 doğrulama ve 975 test örneğinin eğitim dönüşümlerine kapalı olduğu denetlendi. Tüm çıktılar özgün RGB görüntüyle birebir aynıydı. Eğitim yükleyicisinin gerçek pilot grubunda görüntü biçimi (32, 3, 64, 64) float32 ve etiket biçimi (32,) int64 olarak doğrulandı.

Mevcut 180 test ve yeni 43 test geçti. Fiziksel yakalama için kullanıcı etkinleştirmesi gerektiren bir test atlandı. Test süresi 90,87 saniye, kapsam %98,06 (4.081 satır, 79 eksik). Kapsam dışlama ayarları değiştirilmedi. Ruff, biçim ve pip bağımlılık kontrolleri geçti.

### Çıktılar ve yeniden çalıştırma

Bu makinede çıktı kökü `%LOCALAPPDATA%\ChessVision\augmentation_runs\chessvision_v1_20261225_142200_pilot_8d25734c` klasörüdür. Pilotun görüntüleri eşitlenen proje klasörüne kopyalanmadı. Galeride 13 sınıf için dörder özgün kare ve beş karşılaştırma sütunuyla toplam 312 kutucuk vardır. Tek başına büyük sayıda artırılmış eğitim dosyası kaydedilmez. Galeri görünür örnek seçimi yapar, deney değişmeden kalanları da içerir.

```powershell
$py = '.\.venv\Scripts\python.exe'
$ver = 'chessvision_v1_20261225_142200_pilot_8d25734c'
$out = Join-Path $env:LOCALAPPDATA "ChessVision\augmentation_runs\$ver"
& $py -m chessvision augment preview --version $ver --preset standard
Invoke-Item (Join-Path $out 'gallery\white_knight.png')
Invoke-Item (Join-Path $out 'gallery\overview.png')
Invoke-Item (Join-Path $out 'audit\pairs_01.png')
```

Ölçümleri tekrarlarken yeni bir çalışma klasörü kullanabilirsiniz. Komutlar bu klasöre yazar. Elle inceleme kararları otomatik üretimin parçası değildir.

```powershell
$run = Join-Path $env:LOCALAPPDATA ('ChessVision\augmentation_runs\' + [guid]::NewGuid())
& $py -m chessvision augment validate --version $ver --output $run
& $py -m chessvision augment compare --version $ver --output $run
& $py -m chessvision augment gallery --version $ver --output $run --config .\augmentation.yaml
& $py -m chessvision augment evaluate --version $ver --output $run --seed 42 --epoch 0 --views 2
& $py -m chessvision augment benchmark --version $ver --output $run --preset standard --samples 2048
& $py -m pytest -q -rs --cov=chessvision --cov-report=term-missing
& $py -m coverage report --precision=2
& $py -m ruff check .
& $py -m ruff format --check .
& $py -m pip check
```

[Komut ve tuş kılavuzu](../README.tr.md) · [Eğitim örneği ve görsel karşılaştırma](28_data_augmentation.md) · [Veri yükleyici örneği](34_veri_yukleme_pipeline.md)

## 8. Faz 6 için karar

Pilot, 13 sınıfta dengeli, sınıf başına 350 eğitim görüntüsü ile ilk kontrollü deneyi kurmaya yeterli bir başlangıçtır. Gerçek görüntülerde veya yeni tasarımlarda yeterli veri miktarı eğitim ve ölçüm yapılmadan bilinemez. Sınıf başına 75 doğrulama örneğiyle bir hata, o sınıfın duyarlılığını yaklaşık 1,33 yüzde puanı değiştirir. Bu belirsizlik küçük farkların yorumlanmasında önemlidir.

1. Faz 6'da ince bir bağdaştırıcıyla CHW float32 ve int64 etiketleri koruyun. İşçi başına global rastgele durum kullanmadan epoch ve görünümü iletin.
2. Gelecekteki eğitimde aynı veri, başlangıç ve süre koşullarında NONE, LIGHT ve STANDARD profillerini karşılaştırın. STRONG deneysel kalsın. Başarı artışı henüz sınanmadı.
3. PNG açma, yol ve özet denetimi ile maske üretimi ve artırma CPU süresinin çoğunu oluşturuyor. Ön yükleme ve sınırlı sayıda işçiyi ölçün. Tekrarlanabilirliği ve örnek kimliği denetimini koruyun.
4. Test bölümünü model veya profil seçimi için kullanmayın. Gerçek görüntüleri ve görülmemiş stilleri ayrı değerlendirin. Gruplu pilotun eğitiminde bütün stiller yer aldığından aynı modelin seal sonuçlarını görülmemiş stil başarısı diye raporlamayın.
5. Tam veri üretimine geçmeden önce hangi sınıfların ve gerçek koşulların hata oluşturduğunu doğrulama sonuçlarıyla belirleyin. Faz 5'te tam veri üretimi, ağ tasarımı, ağırlık eğitimi, masaüstü yakalama veya gerçek taş tanıma yapılmadı.
