# Faz 8.3 · Gerçek görüntü değerlendirmesi raporu

26 Aralık 2026 · Sürüm 0.8.0 · Eğitim çalışması `phase7_20261226_131019_5491ee` · Referans `real_v1_6575c3f0`

**Sonuç.** Hiçbir model 15 gerçek tahtanın birini bile eksiksiz okuyamadı. En iyi model C, doğrulanmış kutuyla taşların %76,9'unu, uçtan uca %60,4'ünü doğru bildi. Asıl sınır **taş çizimine genellemedir**. İkinci sorun, C'nin taş dokulu bir temada boş kareleri taş sanmasıdır. Üçüncüsü, 15 tahtanın 3'ünün bulunamamasıdır. Bu düzey kullanıma uygun değildir.

> **Sınır.** 15 tahtanın hepsi başlangıç konumudur. 960 kare bağımsız gözlem değildir: 6 taş çizimi ve 7 tema vardır. Bu sayılar genel oyun başarısı sayılamaz.

![Sentetikten gerçeğe](images/phase_8_3_gap.png)

## R-A · Yalnızca sınıflandırıcı (referans kutu)

| Model | Doğruluk | Dolu kare | Boş kare | Makro F1 | Tam tahta |
|---|---:|---:|---:|---:|---:|
| A | %72,50 | %45,00 | %100,00 | 0,4344 | 0 / 15 |
| B | %73,75 | %50,42 | %97,08 | 0,3574 | 0 / 15 |
| C | %81,77 | %76,88 | %86,67 | 0,6760 | 0 / 15 |

| Model | Kayıp | Taş türü | Taş rengi | Beyaz | Siyah | Ortalama hata | En çok hata |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1,129 | %63,1 | %68,5 | %41,2 | %48,7 | 17,6 | 28 |
| B | 1,481 | %55,2 | %80,2 | %58,3 | %42,5 | 16,8 | 28 |
| C | 0,911 | %78,1 | %95,2 | %74,2 | %79,6 | 11,7 | 53 |

C en iyi dört tahtada 2 hata yaptı (`05`, `08`, `09`, `12`).

## R-B · Uçtan uca (otomatik kutu)

| Model | Tespit | Ortalama tahta IoU | Dolu kare | Tam tahta | Bulunanlarda dolu kare |
|---|---:|---:|---:|---:|---:|
| A | 12 / 15 | 0,9985 | %36,67 | 0 / 15 | %45,8 |
| B | 12 / 15 | 0,9985 | %41,25 | 0 / 15 | %51,6 |
| C | 12 / 15 | 0,9985 | %60,42 | 0 / 15 | %75,5 |

Bulunan tahtalarda ortalama en büyük köşe hatası 0,58 piksel, en kötüsü 3,6 pikseldir. Bulunamayanlar: `06`, `11` (periyodiklik yetersiz) ve `13` (renk değişimi yetersiz). Algılayıcı ayarı değiştirilmedi.

**Konumun etkisi.** C'de R-A ile R-B arasındaki 16,5 puanlık farkın tamamı bulunamayan üç tahtadan gelir. Bulunan tahtalarda konum sapması 6 dolu kareyi bozdu, 6 kareyi düzeltti.

## Kontrol · Bilinen taş, gerçek zemin

Eğitimdeki beş taş stili, yedi gerçek temanın boş karelerine yerleştirildi (35 tahta). Ölçek, kırpma ve ön işleme gerçek görüntüdekiyle aynıdır.

| Model | Dolu kare | Boş kare | Tam tahta |
|---|---:|---:|---:|
| A | %100,0 | %100,0 | 35 / 35 |
| B | %100,0 | %96,9 | 30 / 35 |
| C | %99,0 | %85,7 | 30 / 35 |

B ve C'nin bütün hataları tek temadadır (`b10`, taş doku). Öbür altı temada üç model de hatasızdır. Bu, geometri, yeniden boyutlandırma ve normalizasyonun asıl neden olmadığını gösterir.

## Görüntü bazında

![Tahtalar](images/phase_8_3_boards.png)

## Taş stili ve tema bazında (dolu kare, referans kutu)

| Taş | Tahta | A | B | C |
|---|---:|---:|---:|---:|
| s01 | 5 | %36,2 | %50,0 | %83,8 |
| s02 | 3 | %18,8 | %16,7 | %74,0 |
| s03 | 2 | %68,8 | %70,3 | %93,8 |
| s04 | 1 | %68,8 | %65,6 | %84,4 |
| s05 | 2 | %64,1 | %57,8 | %59,4 |
| s07 | 2 | %51,6 | %67,2 | %60,9 |

| Tema | Tahta | A | B | C | C, boş kare |
|---|---:|---:|---:|---:|---:|
| b01 yeşil, düz | 5 | %55,0 | %57,5 | %79,4 | %100 |
| b02 ahşap | 2 | %21,9 | %28,1 | %75,0 | %100 |
| b03 koyu mavi | 2 | %21,9 | %28,1 | %81,2 | %100 |
| b04 kahverengi, düz | 2 | %53,1 | %65,6 | %93,8 | %100 |
| b05 mavi mermer | 1 | %40,6 | %59,4 | %93,8 | %100 |
| b08 açık mavi, düz | 1 | %53,1 | %65,6 | %65,6 | %100 |
| b10 taş doku | 2 | %56,2 | %50,0 | %48,4 | **%0** |

Stil ve tema tam çaprazlanmadı. Bir satır tek başına neden göstermez.

Stil düzeyinde, 6 birimle kaba bir %95 aralık: C için %76,0 [61,5; 90,5], C − A farkı 24,7 puan [0,6; 48,8]. Stiller rastgele seçilmedi, aralık yalnızca belirsizliğin büyüklüğünü anlatır.

## 3×3 taş önizlemeleri

| Küme | Kare (dolu) | A | B | C |
|---|---:|---:|---:|---:|
| Asıl küme, 35 görüntü | 314 (209) | %50,7 | %39,2 | %60,3 |
| Olağan 2B, 26 görüntü | 234 (156) | %54,5 | %41,0 | %62,2 |
| Sıra dışı 2B, 9 görüntü | 80 (53) | %39,6 | %34,0 | %54,7 |
| Kırpık, 3 görüntü (ayrı) | 9 (9) | %0,0 | %0,0 | %11,1 |

C yalnızca iki önizlemeyi (01 ve 10) eksiksiz okudu. Önizlemeler yaklaşık 17 çizim ailesinden gelir ve bazıları tam tahtalarda da vardır, bağımsız değildir. Beyaz piyon, fil, vezir ile siyah at, kale ve şah önizlemelerde bulunmadığı için ölçülmedi.

## Boş zeminler (324 kare, yineleme sayılmadan)

| | A | B | C |
|---|---:|---:|---:|
| Boş recall | %97,5 | %97,5 | %94,4 |
| Yanlış doluluk | %2,5 | %2,5 | %5,6 |
| Hatalı tema (36'da) | 2 | 2 | 4 |
| Yanlışta ortalama güven | 0,88 | 0,79 | 0,83 |

![Hayalet taş](images/phase_8_3_false_occupancy.png)

Düz (17) ve ahşap (5) temalarda hata yok. Hatalar şeritli `06`, parıltılı `09`, taş dokulu `10` ve paslı `23` zemindedir. Uydurulan taşların çoğu attır. İki koyu temada hata çıkmadı. Zemin 15 ve 27 kare içlerinde aynı pikselleri taşır.

## En sorunlu taşlar

![Sınıflar](images/phase_8_3_classes.png)

C'de recall: siyah şah %6,7 (1 / 15), beyaz at %53,3, beyaz kale %60,0, beyaz şah %60,0, siyah vezir %66,7. Önizlemelerde beyaz şah %17,1, beyaz at %48,6. A ve B siyah şahı hiç tanımadı.

## Güven

| Referans kutu | A | B | C | C, 8.2 D4 |
|---|---:|---:|---:|---:|
| ECE | 0,196 | 0,187 | 0,066 | 0,012 |
| Dolu kare ECE | 0,393 | 0,356 | 0,079 | 0,045 |
| Brier | 0,450 | 0,438 | 0,281 | |
| Ortalama entropi | 0,239 | 0,220 | 0,372 | |
| Yanlış ≥ 0,80 / 0,90 / 0,95 / 0,99 | 163 / 111 / 95 / 33 | 165 / 115 / 99 / 68 | 54 / 38 / 24 / 9 | |

C'nin ≥ 0,90 güvenli 38 hatasının 30'u boş karededir. Kalibrasyon eğitimi yapılmadı.

## Faz 8.2 ile karşılaştırma

| Dolu kare | A | B | C |
|---|---:|---:|---:|
| 8.2 D1, bilinen sentetik | %100,0 | %100,0 | %100,0 |
| 8.2 D4, yeni sentetik | %65,8 | %71,7 | %81,6 |
| 8.3 R-A, gerçek | %45,0 | %50,4 | %76,9 |

Sıralama aynı kaldı (C > B > A). 8.2 taş çizimi zayıflığını öngördü, hayalet taşı öngörmedi. Konumlar ve sınıf dağılımları farklı olduğundan karşılaştırma yaklaşıktır.

## Süre

| Aşama (C, RTX 4050 dizüstü) | Medyan | Ortalama | P95 |
|---|---:|---:|---:|
| Dosyadan okuma | 7,3 ms | 9,8 ms | 17,7 ms |
| Tahta tespiti | 33,1 ms | 44,8 ms | 100,5 ms |
| Izgara ve kareler | 7,9 ms | 8,0 ms | 9,2 ms |
| Normalizasyon | 8,6 ms | 8,5 ms | 9,8 ms |
| CNN, 64 kare | 9,4 ms | 10,2 ms | 18,5 ms |
| Toplam, okuma hariç | 59,4 ms | 72,0 ms | 127,1 ms |

**Tahmini** işleme hızı medyandan 16,8 kare/s'dir. Canlı yakalama ölçülmedi. Ortalama 1,35 CPU çekirdeği (makinenin %11'i) kullanıldı, GPU'da en çok 104 MiB ayrıldı.

## Asıl sınır hangisi?

| Neden | Kanıt | Etki |
|---|---|---|
| **Taş çizimi** | Aynı gerçek zeminde bilinen taş %99–100, gerçek taş %45–77 | En büyük. Kusursuz tespitte de 0 / 15 |
| Zemin dokusu | C'de `b10` boş kareleri 0 / 64, kontrolde de aynı | Yalnızca B ve C'de, tek temada çok büyük |
| Tespit | 3 / 15 bulunamadı | C'de 16,5 puan |
| Renk | C'de renk %95, A'da %69 | A'da büyük, C'de küçük |
| Kutu konumu, ön işleme | Bulunan tahtalarda net etki 0, kontrol hatasız | İhmal edilebilir |

## Faz 8.4 için öneriler

1. **Taş çizimi çeşitliliği.** Yeni özgün çizimler ekleyin. Öncelik: haçlı ve iki loblu şah, tabanlı at, tuğlalı kale, yalın siluetler, sıra dışı renkler.
2. **Dokulu boş kare.** Kaya, şerit, parıltı ve pas gibi yordamsal zeminleri boş karelerle birlikte ekleyin.
3. **En az üç tohum.** A, B ve C farkı tek tohuma dayanıyor.
4. **Yeni ölçüm seti.** Bu görüntülerin sonucu artık görüldü. 8.4'te bunlara göre karar verilirse bağımsız sayılmazlar. Farklı konumlar, siyah altta tahtalar ve yeni çizimler gerekir.
5. **Tespit.** Kenarından kırpılmış tahtalarda önce sentetik bir test yazın, sonra değiştirin.

Görüntülerdeki çizimler eğitim verisine kopyalanmamalıdır. Üçüncü taraf eserleridir.

## Referans ve dışlananlar

Referans, ilk tahminden önce donduruldu (90 kabul, 1 dışlanan). Dışlanan: önizleme 39 (3B perspektif). Belirsiz 19 kare: 18, 37 ve 38'in üst iki sırası, 17'nin sol üst karesi. Etiketler yapay zekâ asistanının görsel incelemesiyle onaylandı, proje sahibi ayrıca denetlemedi. Yöntem: [78. ders](78_ground_truth_annotation.md).

## Doğrulama

- 417 test geçti, 1 test atlandı (fiziksel ekran). Kapsam %98. Ruff ve `pip check` temiz.
- Bütün ölçüm ikinci kez çalıştırıldı, `metrics.json` birebir aynı çıktı.
- Üç arşivin SHA-256 özeti değişmedi. Model ağırlıkları ölçüm sırasında özetle denetlendi.
- Testler yalnızca projenin kendi sentetik çizimlerini kullanır. Etiketi değiştirmenin model çıktısını değiştirmediği ayrıca sınanır.

## Sınırlamalar

- Tek konum, tek yön, tek görüntü boyutu, 6 taş çizimi, 7 tema.
- Bütün tahtalar benzer görünüşlü bir kaynaktan gelir, başka platformlar temsil edilmez.
- Referans kırpılmış kenarları piksel yineleyerek doldurur. Bu, R-A'yı çok az kolaylaştırabilir.
- Artırma profili başına tek eğitim tohumu vardır.
- Dersler: [76](76_real_world_evaluation.md), [77](77_synthetic_to_real_gap.md), [78](78_ground_truth_annotation.md), [79](79_end_to_end_accuracy.md), [80](80_model_failure_analysis.md).
