# Faz 8.2 · Görülmemiş stil ve alan kayması raporu

26 Aralık 2026 · Sürüm 0.7.0 üzerine · Eğitim çalışması `phase7_20261226_131019_5491ee` · Veri `styles_v1_20261226_144346_f9cfb503`

**Sonuç.** Modeller yeni tahta temalarında hiç hata yapmadı. Yeni taş çizimlerinde ise belirgin biçimde zorlandı. En iyi model C, yeni çizimlerde taşların yaklaşık %82'sini doğru bildi, ama tahtaların yalnızca %20–22'sini eksiksiz okudu. Bu düzey gerçek kullanım için yeterli değildir. Bütün veriler sentetiktir, gerçek ekran başarısı ölçülmedi.

![Dolu kare doğruluğu](images/phase_8_2_occupied.png)

## On iki ölçüm

| Alan | Model | Doğruluk | Makro F1 | Dolu kare | Tam tahta | Kayıp | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| D1 | A | %100,00 | 1,0000 | %100,00 | %100,0 | 0,0002 | 0,0002 |
| D1 | B | %100,00 | 1,0000 | %100,00 | %100,0 | 0,0001 | 0,0001 |
| D1 | C | %100,00 | 1,0000 | %100,00 | %100,0 | 0,0001 | 0,0001 |
| D2 | A | %90,21 | 0,6531 | %64,69 | %0,0 | 0,3011 | 0,0574 |
| D2 | B | %91,86 | 0,6748 | %70,64 | %2,5 | 0,2717 | 0,0404 |
| D2 | C | %95,06 | 0,8058 | %82,19 | %20,5 | 0,1447 | 0,0122 |
| D3 | A | %100,00 | 1,0000 | %100,00 | %100,0 | 0,0002 | 0,0002 |
| D3 | B | %100,00 | 1,0000 | %100,00 | %100,0 | 0,0002 | 0,0002 |
| D3 | C | %100,00 | 1,0000 | %100,00 | %100,0 | 0,0003 | 0,0003 |
| D4 | A | %90,52 | 0,6660 | %65,82 | %1,0 | 0,2989 | 0,0547 |
| D4 | B | %92,15 | 0,6812 | %71,68 | %4,0 | 0,2674 | 0,0402 |
| D4 | C | %94,91 | 0,7985 | %81,63 | %22,0 | 0,1546 | 0,0123 |

D1: bilinen taş ve tema. D2: yeni taş. D3: yeni tema. D4: ikisi de yeni. Karelerin %72,3'ü boştur, bu yüzden asıl ölçüt **dolu kare** doğruluğudur.

## Çizimler

![Taş stilleri](images/phase_8_2_styles.png)

Beş yeni stil: `monolith`, `heritage`, `contour`, `cutout`, `signal` ([ayrıntı](69_unseen_style_generalization.md)). Taş renkleri eğitimdekiyle aynıdır. Beş yeni tema:

| Tema | Açık (RGB) | Koyu (RGB) | Doku |
|---|---|---|---|
| `sakura` | 252, 216, 228 | 208, 92, 122 | Çapraz şerit |
| `solar` | 255, 236, 168 | 236, 168, 48 | Noktalar |
| `ember` | 178, 108, 98 | 104, 44, 46 | Yatay fırça |
| `paper` | 235, 231, 224 | 192, 185, 176 | Lif gürültüsü |
| `iris` | 172, 190, 246 | 98, 100, 104 | Dairesel ışık geçişi |

![Yeni temalar](images/phase_8_2_themes.png)

Çizimler hiçbir tahmin görülmeden kesinleşti. Tek ayar, 64 pikselde okunurluk için `cutout` kenarını ve `paper` zeminini biraz koyulaştırmaktı.

## Veri kümesi

| Özellik | Değer |
|---|---:|
| Kaynak oyun ve konum | 200 oyun, 200 farklı konum |
| Tahta | 800 (alan başına 200) |
| Kare | 51.200 (alan başına 9.251 boş, 3.549 dolu) |
| Benzersiz kare görüntüsü | 29.716 |
| Kategori | Açılış, oyun ortası, oyun sonu, seyrek: 50'şer. 46 konum kalabalık (28+ taş) |
| Yön, çözünürlük | 100 beyaz ve 100 siyah altta. 5 çözünürlük, 40'ar |
| Stil | Alan başına stil başına 40 tahta |
| Tema | Bilinen temalarda 20'şer, yenilerde 40'ar tahta |
| Tohum | 820 |

Sınıf desteği (alan başına, beyaz/siyah): piyon 832/835, at 204/188, fil 204/202, kale 252/265, vezir 83/84, şah 200/200.

**Kaynak ayrımı.** Smoke ve pilotun 838 farklı konumuyla ne oyun ne konum çakışması var. Yalnızca manifest dosyaları okundu, pilotun test görüntüleri açılmadı.

**Tekrarlar.** Konumlar yeni olsa da düz zeminli **boş kareler** piksel düzeyinde aynı çıkabiliyor. D1'de 1.758, D2'de 1.734 kare eğitim bölümündeki bir görüntüyle özdeştir. D1'de 27 taş karesi de önceki verilerden bir görüntüyle özdeştir. D2, D3 ve D4'te böyle taş karesi yoktur.

**Dondurma.** Bütün manifest ve görüntülerin tek imzası ilk çıkarımdan önce kaydedildi. Ölçüm komutu imza uyuşmazsa durur.

## Yöntem

- Üç kontrol noktasının mimarisi, sınıf sırası, normalizasyonu, artırma profili, epoch'u ve ağırlık özeti denetlendi. Ağırlıklar her çıkarımdan sonra yeniden karşılaştırıldı.
- CUDA, `eval()`, `inference_mode()`, tam float32. Artırma yok. Eğitim, BatchNorm güncellemesi veya kalibrasyon yapılmadı.
- Tahta sınırları bilinen değerlerdir. Sonuçlar tespit hatasını içermez.
- Asıl ölçüt ve belirsizlik yöntemi çıkarımdan önce `protocol.json` dosyasına yazıldı.
- Ölçüm ayrı bir klasörde yinelendi. Ölçüt ve belirsizlik dosyaları bayt düzeyinde aynı çıktı.

## Taş ve renk

| Alan | Model | Beyaz | Siyah | Taş türü | Taş rengi | Doluluk |
|---|---|---:|---:|---:|---:|---:|
| D2 | A | %50,0 | %79,4 | %74,3 | %88,4 | %99,9 |
| D2 | B | %68,7 | %72,5 | %72,8 | %96,9 | %99,8 |
| D2 | C | %74,6 | %89,7 | %87,0 | %94,8 | %100,0 |
| D4 | A | %50,6 | %81,1 | %74,9 | %88,7 | %99,8 |
| D4 | B | %69,4 | %74,0 | %74,1 | %97,2 | %100,0 |
| D4 | C | %76,0 | %87,3 | %85,5 | %95,3 | %100,0 |

Üç model de D1 ve D3'te bütün bu ölçütlerde %100'dür. Boş kare doğruluğu 12 ölçümün hepsinde %100'dür.

### Sınıf bazında F1 (D4)

| Sınıf | A | B | C |
|---|---:|---:|---:|
| Boş | 0,998 | 1,000 | 1,000 |
| Beyaz piyon | 0,598 | 0,798 | 0,824 |
| Beyaz at | 0,669 | 0,676 | 0,778 |
| Beyaz fil | 0,686 | 0,631 | 0,808 |
| Beyaz kale | 0,342 | 0,539 | 0,571 |
| Beyaz vezir | 0,704 | 0,657 | 0,683 |
| Beyaz şah | 0,336 | 0,515 | 0,934 |
| Siyah piyon | 0,742 | 0,779 | 0,869 |
| Siyah at | 0,676 | 0,712 | 0,823 |
| Siyah fil | 0,768 | 0,789 | 0,829 |
| Siyah kale | 0,725 | 0,428 | 0,736 |
| Siyah vezir | 0,701 | 0,699 | 0,552 |
| Siyah şah | 0,713 | 0,631 | 0,972 |

### Stil bazında dolu kare doğruluğu

| Stil | A, D2 | B, D2 | C, D2 | A, D4 | B, D4 | C, D4 | C tam tahta, D4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `monolith` | %48,2 | %62,1 | %82,1 | %51,8 | %66,7 | %83,1 | %2,5 |
| `heritage` | %83,3 | %88,3 | %98,7 | %83,2 | %87,7 | %98,8 | %80,0 |
| `contour` | %49,4 | %65,9 | %65,1 | %49,4 | %65,3 | %63,1 | %2,5 |
| `cutout` | %75,7 | %68,7 | %87,0 | %76,0 | %70,8 | %85,5 | %17,5 |
| `signal` | %67,2 | %68,8 | %78,6 | %69,1 | %68,4 | %78,2 | %7,5 |

Beş bilinen stil D1 ve D3'te üç modelde de %100'dür.

### Yeni temalarda dolu kare doğruluğu (D4)

| Tema | A | B | C |
|---|---:|---:|---:|
| `sakura` | %65,9 | %72,0 | %80,9 |
| `solar` | %71,9 | %74,1 | %77,3 |
| `ember` | %61,4 | %71,6 | %85,7 |
| `paper` | %67,0 | %73,1 | %82,5 |
| `iris` | %62,7 | %67,6 | %81,9 |

Bu farkları temaya bağlamak için dikkat gerekir. Her temada stiller eşit sayıdadır, ama konumlar farklıdır.

## Tahta düzeyi

| Alan | Model | 0 hata | 1 | 2 | 3+ | Ortalama | Medyan | En çok |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| D2 | A | %0,0 | %8,0 | %11,0 | %81,0 | 6,26 | 5,0 | 18 |
| D2 | B | %2,5 | %11,0 | %14,0 | %72,5 | 5,21 | 5,0 | 16 |
| D2 | C | %20,5 | %18,0 | %14,5 | %47,0 | 3,16 | 2,0 | 16 |
| D4 | A | %1,0 | %6,5 | %15,5 | %77,0 | 6,07 | 5,0 | 19 |
| D4 | B | %4,0 | %6,5 | %15,5 | %74,0 | 5,03 | 4,0 | 20 |
| D4 | C | %22,0 | %17,0 | %11,0 | %50,0 | 3,26 | 2,5 | 17 |

Bütün taşları doğru olan tahta oranı, boş karelerde hata olmadığı için 0 hata sütunuyla aynıdır. Satranç kuralıyla düzeltme yapılmadı.

![Model C, D4, ortadaki tahta](images/phase_8_2_board.png)

## Güven ve kalibrasyon

| Alan | Model | Güven, doğru | Güven, yanlış | Dolu kare ECE | Brier | Hata ≥0,80 | ≥0,90 | ≥0,95 | ≥0,99 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D2 | A | 0,983 | 0,744 | 0,2072 | 0,1460 | 596 | 431 | 277 | 63 |
| D2 | B | 0,976 | 0,754 | 0,1458 | 0,1247 | 527 | 369 | 247 | 96 |
| D2 | C | 0,976 | 0,698 | 0,0442 | 0,0727 | 198 | 91 | 55 | 11 |
| D4 | A | 0,982 | 0,746 | 0,1976 | 0,1424 | 576 | 425 | 282 | 78 |
| D4 | B | 0,977 | 0,761 | 0,1454 | 0,1217 | 509 | 369 | 256 | 95 |
| D4 | C | 0,976 | 0,687 | 0,0447 | 0,0758 | 197 | 84 | 45 | 6 |

ECE 15 eşit genişlikte kutuyla, Brier 13 sınıf toplamıyla hesaplandı. D1 ve D3'te hata yoktur, ECE 0,0003 veya altındadır.

## Artırma karşılaştırması

| Fark | Alan | Dolu kare (puan) | %95 aralık | Tam tahta (puan) | %95 aralık |
|---|---|---:|---:|---:|---:|
| B − A | D2 | 5,9 | 3,9; 8,0 | 2,5 | 0,5; 5,0 |
| B − A | D4 | 5,9 | 3,8; 8,0 | 3,0 | 0,5; 6,0 |
| C − A | D2 | 17,5 | 15,8; 19,3 | 20,5 | 15,0; 26,0 |
| C − A | D4 | 15,8 | 13,8; 17,9 | 21,0 | 15,5; 27,0 |
| C − B | D2 | 11,6 | 9,6; 13,5 | 18,0 | 13,0; 23,5 |
| C − B | D4 | 9,9 | 8,0; 11,9 | 18,0 | 13,0; 23,5 |

Aralıklar 200 konum üzerinden, 10.000 tekrarlı eşleştirilmiş küme bootstrap ile hesaplandı.

- **Taş biçimi:** en az kaybeden C'dir (−18 puan). B −29, A −35 puan kaybetti.
- **Zemin:** tek başına yeni tema hiçbir modeli bozmadı. Bu alan modelleri ayıramadı.
- **Yüksek güvenli hata:** C'de en az. 0,99 eşiğinde B, A'dan daha kötüdür.
- **Gerileme:** B, siyah kalede A'dan 42 puan düşük recall verdi. C'nin siyah vezir F1 değeri A'dan düşüktür.
- **Tek stil istisnası:** `contour` stilinde B, C'den 1–2 puan iyidir.

Stil birim sayılınca (n = 5) D4'te C − A farkı 15,9 puan [4,6; 27,1], C − B farkı 9,9 puan [0,9; 19,0], B − A farkı 5,9 puan [−5,7; 17,6] olur.

**Sınır.** Her model tek tohumla eğitildi. Sonuç standart artırmanın yararıyla uyumludur, ama kesin üstünlük kanıtı değildir.

## Hatalar

En sık karışıklıklar (C, D4): beyaz piyon → siyah piyon 119, beyaz kale → beyaz piyon 82, beyaz at → beyaz fil 48. En zayıf hücreler: `contour` beyaz at (0/38), `signal` siyah kale (0/56), `cutout` siyah vezir (0/16). Kanıt ve hipotez ayrımı [74. derstedir](74_error_analysis.md).

## Faz 8.3'e hazırlık

Değerlendirme altyapısı hazırdır: dondurulmuş veri, tahta düzeyi ölçüt, belirsizlik ve denetleyici gerçek görüntülerde de kullanılabilir. **Model ise hazır değildir.** 8.3 bir başarı kanıtı değil, başlangıç ölçümü olarak planlanmalıdır. İzinli kaynak, elle doğrulanmış FEN ve yön hâlâ gereklidir.

## Veri önerileri

1. **Taş çizimi çeşitliliğini artırın.** Kayıp oradadır. Tema sayısını artırmak şimdilik öncelik değildir.
2. Kenar kalınlığını, taban biçimini ve gövde oranını sürekli değişen parametreler yapın.
3. Kale, at ve vezir için daha çok farklı silüet ekleyin.
4. Farklı taş renklerini ekleyin, bu fazda ölçülmediler.
5. Bu beş stil eğitime alınırsa bağımsız ölçüm için **yeni** stiller ayırın.
6. Karşılaştırmaları profil başına en az üç tohumla yineleyin.

## Yazılım denetimi

- Testler: 370 başarılı, 1 atlandı (fiziksel ekran testi). 80'i bu fazda eklendi. Kapsam %98.
- Ruff, biçim ve bağımlılık denetimleri temiz.
- Çizici değişikliğinden sonra pilotun 86 eğitim tahtasından alınan 777 kare yeniden üretildi, hepsi kayıtlı özetle aynı çıktı.

## Dosyalar ve komutlar

Kayıtlar `%LOCALAPPDATA%\ChessVision\evaluations` altındadır: `datasets`, `galleries`, `results`. Görüntüler ve sonuçlar Git'e girmez.

```powershell
& $py -m chessvision evaluate styles --validate
& $py -m chessvision evaluate styles --compare
& $py -m chessvision evaluate styles --inspect
```

Dersler: [68](68_domain_shift.md) · [69](69_unseen_style_generalization.md) · [70](70_model_robustness.md) · [71](71_softmax_guven_skoru.md) · [72](72_model_calibration.md) · [73](73_exact_board_accuracy.md) · [74](74_error_analysis.md) · [75](75_statistical_uncertainty.md)
