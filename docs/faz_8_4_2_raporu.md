# Faz 8.4.2 · Özelleşmiş model eğitimi ve bağımsız ölçüm

26 Aralık 2026 · Sürüm 0.8.0 (yayımlanmamış ek)

**Sonuç.** Tek yeşil-krem tema için altı ağ eğitildi ve on ayrılmış gerçek tahtada bir kez ölçüldü. Altı ağın hepsi ve şablon eşleştirme **640 / 640 kareyi ve 10 / 10 tahtayı** doğru okudu. Genel Model C aynı tahtalarda 607 / 640 kareyi ve **0 / 10** tahtayı doğru okudu.

**Bu sonuç ne değildir?** Genelleme garantisi değildir. 640 karenin yalnızca 84'ü birbirinden farklıdır, hepsi aynı tema, aynı taş çizimi ve aynı tahta boyutundadır. Özel yöntemlerin birbirinden üstünlüğü de gösterilemedi, dördü de tavandadır.

## Karşılaştırma

| Yöntem | Kare | Dolu | Boş | Makro F1 | Eksiksiz tahta | 64 karelik çıkarım (ortanca) |
|---|---:|---:|---:|---:|---:|---|
| Model C (genel) | %94,84 | %84,93 | %100 | 0,7137 | 0 / 10 | 7,5 ms CUDA, 145 ms CPU |
| Sıfırdan CNN (tohum 2026) | %100 | %100 | %100 | 1,0000 | 10 / 10 | 7,7 ms CUDA, 147 ms CPU |
| **İnce ayar CNN (tohum 123, birincil aday)** | %100 | %100 | %100 | 1,0000 | 10 / 10 | 7,3 ms CUDA, 146 ms CPU |
| Şablon eşleştirme (MSE) | %100 | %100 | %100 | 1,0000 | 10 / 10 | 36 ms CPU |

Kare sayıları: 640 toplam, 219 dolu, 421 boş. Doğrulanmış tahta sınırları kullanıldı.

![Yöntem karşılaştırması](images/phase_8_4_2_method_comparison.png)

## Veri

`specialist_v1_7341191cc44c`, değişmedi. Bütün dosyalar açılışta yeniden okundu ve imza tuttu.

| Bölüm | Tahta | Kare | Boyut |
|---|---|---:|---|
| Eğitim | 5 gerçek, 25 çizilmiş | 1.920 (93 farklı) | 744 piksel |
| Doğrulama | 1 gerçek | 64 | 520 piksel |
| Son ölçüm | 10 gerçek | 640 (84 farklı) | 640 piksel |

Bölümler arasında ortak konum, oyun veya görüntü yoktur. 84 farklı son ölçüm karesinin hiçbiri eğitimde piksel piksel bulunmaz, ama en yakın aynı sınıf eğitim karesine ortanca fark yalnızca 1,4 gri düzeyidir. Sabit temada bu kaçınılmazdır. Ölçümün sınadığı şey yeni konum ve eğitimde görülmemiş boyuttur, yeni çizim değildir.

## Dondurulmuş protokol

Ayarlar, örnek kimlikleri, seçim kuralı ve ölçütler ilk ağırlık değişmeden yazıldı (`1a128a53…`). Seçim ayrıca donduruldu (`f38899c9…`), on tahta ancak bundan sonra açıldı. Erişim defterinde tek açılış vardır.

| | Sıfırdan | İnce ayar |
|---|---|---|
| Başlangıç | Kaiming, tohum başına farklı | Faz 7 Model C, epoch 28 |
| Öğrenme oranı | 0,001 → 0,00001 | 0,0001 → 0,000001 |
| Normalizasyon | özelleşmiş eğitim kareleri | Model C'nin istatistikleri |

Ortak: ChessVisionNetV1, 40 epoch, batch 32, AdamW, ağırlık azaltma 0,0001 (BatchNorm ve bias dışında), kosinüs planı, dropout 0,25, tam FP32, tohum 42, 123, 2026. Aynı tohumda iki strateji aynı kareleri aynı sırada ve aynı artırmayla gördü.

**Sınıf dengesi.** Karelerin %60'ı boştu. Her epoch'ta taş sınıfları 140'ar, boş sınıf 240 kez örneklendi (1.920). Kayıp ağırlıklandırılmadı.

**Artırma.** 8.4.1'de yazılan yumuşak profil değişmeden kullanıldı. Denemelerin ortalama %2,4–2,5'i reddedildi. Koşu başına 76.800 görünümden 6–9'u asıl resme döndü.

## Eğitim

| Koşu | Doğrulama | Seçilen epoch | Doğrulama kaybı | Süre |
|---|---:|---:|---:|---:|
| Sıfırdan 42 | 64 / 64 | 24 | 6,6·10⁻⁵ | 87 sn |
| Sıfırdan 123 | 64 / 64 | 38 | 5,5·10⁻⁵ | 162 sn |
| Sıfırdan 2026 | 64 / 64 | 40 | 4,4·10⁻⁵ | 88 sn |
| İnce ayar 42 | 64 / 64 | 36 | 2,3·10⁻⁵ | 126 sn |
| İnce ayar 123 | 64 / 64 | 34 | 2,2·10⁻⁵ | 90 sn |
| İnce ayar 2026 | 64 / 64 | 33 | 2,8·10⁻⁵ | 123 sn |

Toplam 675 saniye. Bazı koşular sırasında bilgisayarda testler de çalıştı, uzun süreler ağın hızını göstermez. Tepe GPU belleği 177 MiB, en yüksek sıcaklık 83 °C.

![Eğitim eğrileri](images/phase_8_4_2_training_curves.png)
![Doğrulama eğrileri](images/phase_8_4_2_validation_curves.png)

Sıfırdan eğitimin 2026 tohumu 6. ve 9. epoch'ta doğrulamada %76,6 ve %84,4'e düştü, sonra toparladı. İnce ayar baştan sona hatasızdı.

## Seçim

Bütün koşular doğrulamada hatasız olduğundan kural ortalama kayba geçti: ince ayar 2,4·10⁻⁵, sıfırdan 5,5·10⁻⁵. Birincil aday `fine_tune_seed123` oldu. Bu, güven farkıdır, doğruluk farkı değildir. Şablonda üç ölçü de (MSE, NCC, siluet) hem doğrulamada hem birini dışarıda bırak sınamasında hatasızdı, sabit sıradaki ilk ölçü MSE seçildi.

## Son ölçüm

![Tohumlar](images/phase_8_4_2_seed_comparison.png)

| Ölçüt | Model C | 6 özel CNN (her biri) | Şablon |
|---|---:|---:|---:|
| Yanlış kare | 33 / 640 | 0 / 640 | 0 / 640 |
| Tahta başına hata, ortalama / en çok | 3,3 / 4 | 0 / 0 | 0 / 0 |
| Yanlış şah | **20 / 20** | 0 / 20 | 0 / 20 |
| Hayalet taş (boş → dolu) | 0 / 421 | 0 / 421 | 0 / 421 |
| Kaçan taş (dolu → boş) | 0 / 219 | 0 / 219 | 0 / 219 |
| Taş türü | %84,93 | %100 | %100 |
| Taş rengi | %100 | %100 | %100 |
| Çapraz entropi | 0,176 | 1,4·10⁻⁵ – 7,6·10⁻⁵ | tanımsız |
| ECE | 0,031 | 8·10⁻⁵'in altında | tanımsız |
| 0,90 üstü güvenle yanlış | 8 | 0 | tanımsız |

Yalnızca gerçek karelerden kurulan ikinci şablon kümesi de 640 / 640 verdi.

**Tahta başına.** Özel yöntemler on tahtanın hepsinde 0 hata. Model C: 4, 4, 4, 4, 4, 3, 2, 2, 2, 4.

**Sınıf zayıflıkları.** Model C üç sınıfı hiç tanımadı: beyaz at (13 karede 0), beyaz şah (10'da 0), siyah şah (10'da 0). Şahları çoğunlukla piyon, atları vezir veya fil sandı. Diğer on sınıfın recall'u %100. Sorun rastgele değil, bu çizimlere özgüdür.

![Sınıf recall](images/phase_8_4_2_class_recall.png)

**Otomatik tahta tespitiyle.** Algılayıcı 10 / 10 tahtayı doğrulanmış sınırla birebir (IoU 1,0) buldu. Bu yüzden uçtan uca sonuçlar aynıdır. Tahta yönü tahmin edilmedi, kayıttan alındı.

## Hız

Test dışı altı ekran görüntüsünde, 20 yineleme, ısınma ve CUDA eşitlemesiyle. Milisaniye, ortalama / ortanca / P95:

| | Şablon CPU | İnce ayar CPU | İnce ayar CUDA |
|---|---|---|---|
| Tek kare | 1,7 / 1,7 / 2,2 | 4,3 / 4,2 / 5,1 | 1,8 / 1,6 / 2,7 |
| 64 kare | 36 / 36 / 40 | 150 / 146 / 164 | 7,4 / 7,3 / 8,9 |
| Standartlaştırma | yok | 6,1 / 5,6 / 8,7 | 4,0 / 4,0 / 4,6 |
| Uçtan uca | 55 / 55 / 58 | 188 / 189 / 205 | 34 / 34 / 39 |

Ortak aşamalar: tespit 15,8 ms, kare kesme 4,7 ms (ortalama). Süreç belleği 717–900 MiB, CUDA tepe belleği 113 MiB. Uçtan uca ölçüm bellekteki görüntüden 64 sınıfa kadardır, ekran yakalamayı içermez. Canlı kare hızı ölçülmedi.

## Hedefler

| Hedef | Gözlenen | Kanıtlandı mı? |
|---|---|---|
| Kare, dolu, boş ≥ %99,9 | %100 | Hayır. 640 bağımsız kare bile yalnızca hata < %0,47 derdi, farklı kare sayısı 84 |
| Eksiksiz tahta ≥ %95 | 10 / 10 | Hayır. %95 güven için hatasız en az 59 bağımsız tahta gerekir |
| Yanlış şah yok, hayalet taş yok | 0 / 20, 0 / 421 | Gözlendi, garanti değil |

## Sınırlar

- Tek tema, tek taş çizimi, tek ölçüm boyutu (640 piksel), tek bilgisayar.
- Doğrulama tek tahtadır ve tavandadır. Yöntemler arasında sıralama yapamaz.
- Sürüklenen taş, animasyon, ok, şah uyarısı rengi, fare imleci ve üstü örtülü tahta ölçülmedi.
- Başka temada özel modelin başarısı ölçülmedi.
- On tahta artık görüldü. Yeni bir model için bağımsız sayılmazlar.

## Canlı sınıflandırmaya hazırlık

Bu tema için durağan görüntüde sınıflandırıcı, bir sonraki fazda denenmeye hazırdır. Ürün olarak hazır denemez: önce farklı pencere boyutları ve yukarıdaki geçici görüntüler ölçülmelidir. CNN ve şablonun hataları farklı nedenlerden doğabileceğinden ikisinin anlaşmazlığı ucuz bir uyarı olabilir. Bu bir öneridir, sınanmadı.

## Dosyalar ve komutlar

`%LOCALAPPDATA%\ChessVision\specialist\experiments\phase842_20261226_184525_8ef216`

```text
protocol.json, selection.json     dondurulmuş plan ve seçim
runs/<strateji>_seed<n>/          best.pt, last.pt, history, metrics, config
final/                            tahminler ve sonuçlar (tek açılış)
benchmark.json, report/           hız, grafikler, tahta görüntüleri (yerel)
```

```powershell
& $py -m chessvision specialist train             # protokolü dondurur, eğitir, seçer
& $py -m chessvision specialist train --resume    # yarım kalan deneyi sürdürür
& $py -m chessvision specialist evaluate          # saklanan sonucu gösterir
& $py -m chessvision specialist evaluate --final  # ayrılmış tahtaları bir kez açar
& $py -m chessvision specialist benchmark
& $py -m chessvision specialist report
& $py -m chessvision specialist results           # Specialist Evaluation Inspector
```

Model C dosyası değişmedi, SHA-256 `c9b43c3f…` eğitimden önce ve sonra aynıdır.

## Testler

493 test geçti, 1 test atlandı (izin isteyen fiziksel ekran testi). Kapsam %98. Testler yalnızca projenin kendi çizimlerini kullanır, gerçek tahta içermez. `ruff check`, `ruff format --check` ve `pip check` temiz.

Dersler: [85](85_transfer_ogrenme_ve_ince_ayar.md), [86](86_sablon_eslestirme.md), [87](87_ozel_ve_genel_model.md), [88](88_tohum_duyarliligi.md), [89](89_bagimsiz_test_ve_secim_yanliligi.md).
