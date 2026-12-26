# 76. Gerçek görüntü değerlendirmesi

**Amaç:** Yalnızca sentetik kareyle eğitilmiş modelleri gerçek ekran görüntülerinde ölçmek ve hatanın hangi aşamadan geldiğini bulmak.

## Neden gerekli?

Sentetik ölçümde görüntüyü de etiketi de aynı kod üretir. Gerçek platformun taş çizimi, dokusu ve ekran görüntüsünün kırpılma biçimi bu kodun dışındadır. Model bu yüzden 975 sentetik karede hatasız olup gerçekte başarısız olabilir.

## Veri

Proje sahibinin sağladığı üç arşiv yalnızca ölçüm için kullanıldı:

| Arşiv | Görüntü | Kullanım |
|---|---:|---|
| Tam tahta | 15 | Asıl ölçüm. Hepsi başlangıç konumu, beyaz altta |
| 3×3 taş önizlemesi | 39 | Taş çizimi duyarlılığı |
| 3×3 boş zemin | 37 | Boş karede uydurulan taşlar |

Arşivler, görüntüler ve bunlardan üretilen galeriler Git'e girmez. Eğitimde kullanılmadılar.

## Üç deney

- **R-A, yalnızca sınıflandırıcı:** Doğrulanmış kutu → ızgara → ön işleme → CNN.
- **R-B, uçtan uca:** Ekran görüntüsü → otomatik `BoardDetector` → aynı adımlar. Referans kutu verilmez.
- **Kontrol:** Eğitimde bilinen taşlar, gerçek ekran görüntüsünün **boş karelerine** yapıştırılır. Zemin, ölçek, kırpma ve yeniden boyutlandırma aynı kalır, yalnızca taş çizimi değişir.

Kontrol koşulu ilk tahminden önce tanımlandı. Mantığı şudur: Kontrol iyi, R-A kötüyse sorun taş çizimidir. İkisi de kötüyse sorun zemin, geometri veya ön işlemededir.

## Sonuç

| Dolu kare doğruluğu | A | B | C |
|---|---:|---:|---:|
| Kontrol (35 tahta) | %100,0 | %100,0 | %99,0 |
| R-A (15 tahta) | %45,0 | %50,4 | %76,9 |
| R-B (15 tahta) | %36,7 | %41,2 | %60,4 |

Hiçbir model hiçbir tahtayı eksiksiz okuyamadı (0 / 15).

## Bu sayılar neyi göstermez?

15 tahtanın hepsi **aynı konumdur**. 960 kare 960 bağımsız gözlem değildir: 6 taş çizimi ve 7 tema vardır. Oyun ortası, taşların farklı karelerdeki görünüşü ve siyahın altta olduğu tahtalar hiç ölçülmedi. Sonuç genel oyun başarısı sayılamaz.

## Komutlar

```powershell
& $py -m chessvision evaluate real --import     # arşivleri denetleyip açar
& $py -m chessvision evaluate real --annotate   # sınır ve etiket düzenleyicisi
& $py -m chessvision evaluate real --validate   # denetler ve dondurur
& $py -m chessvision evaluate real --run        # üç model, R-A, R-B, kontrol
& $py -m chessvision evaluate real --benchmark  # aşama süreleri
& $py -m chessvision evaluate real --compare    # tablolar
& $py -m chessvision evaluate real --report     # grafikler ve galeriler
& $py -m chessvision evaluate real --inspect    # Real World Evaluation penceresi
```

## Sık yapılan hatalar

- Gerçek görüntüdeki sonuca bakıp algılayıcı eşiğini değiştirmek ve aynı görüntüde yeniden ölçmek.
- Referans kutuyla alınan sonucu uçtan uca başarı diye sunmak.
- Etiketleri model tahminine bakarak düzeltmek.

## Kendinizi sınayın

1. Kontrol koşulu olmasaydı hangi iki açıklamayı ayıramazdık?
2. R-B neden R-A'dan yüksek olamaz diye bir kural yoktur?

<details><summary>Yanıtlar</summary>

1. Taş çizimi ile zemin, ölçek ve ön işleme etkisini. 2. Bir iki piksellik farklı kesim bazı kareleri şans eseri doğru yapabilir. C'de 6 dolu kare yalnızca otomatik kutuyla doğru okundu.
</details>

[Sonraki: Sentetikten gerçeğe fark](77_synthetic_to_real_gap.md)
