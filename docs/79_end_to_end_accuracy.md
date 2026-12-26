# 79. Uçtan uca doğruluk

**Tanım:** Ekran görüntüsünden sınıfa kadar her aşamanın birlikte ölçülmesi. Bulunamayan tahta ölçümden çıkarılmaz, 64 karesi de yanlış sayılır.

$$\text{uçtan uca} = \text{tespit oranı} \times \text{koşullu doğruluk}$$

Bu eşitlik her tahtada aynı sayıda dolu kare olduğu için geçerlidir. C için: $\frac{12}{15} \times 0{,}7552 = 0{,}6042$.

## Tespit

| Ölçüt | Değer |
|---|---:|
| Bulunan tahta | 12 / 15 (%80) |
| Ortalama tahta IoU (bulunanlar) | 0,9985 |
| Ortalama en büyük köşe hatası | 0,58 piksel |
| En kötü köşe hatası | 3,6 piksel (`boards_02`) |
| Ortalama ve en düşük kare IoU | 0,980 ve 0,899 |

Algılayıcı tahtayı ya çok doğru buluyor ya da hiç bulamıyor. Bulunamayan üç tahtadan ikisi (`boards_06`, `boards_11`) en çok kırpılmış iki görüntüdür ve periyodiklik eşiğinde reddedildi. Kırpılmanın neden olduğu **sınanmamış bir hipotezdir**. Bu görüntüler tahtanın kenarından kesildiği için algılayıcı dış çerçeveyi de göremiyor. Tam ekran yakalamada sonuç farklı olabilir.

## Hata hangi aşamadan geliyor?

480 dolu karenin dağılımı:

| | A | B | C |
|---|---:|---:|---:|
| Otomatik kutuyla doğru | 176 | 198 | 290 |
| Sınıflandırıcı hatası (iki kutuyla da yanlış) | 206 | 184 | 88 |
| Yalnız konum hatası | 2 | 2 | 6 |
| Bulunamayan tahtalar | 96 | 96 | 96 |

C'de iki etki öne çıkıyor. Bulunamayan 3 tahta 96 kare götürdü. Referans kutuyla bunların 79'u doğru okunuyordu, R-A ile R-B arasındaki 16,5 puanlık farkın tamamı buradan gelir. Bulunan tahtalarda küçük konum sapmaları 6 kareyi bozdu, 6 kareyi düzeltti.

Yine de kusursuz tespit tek başına yetmezdi: R-A'da da tam okunan tahta yok.

## Süre

![Aşama süreleri](images/phase_8_3_latency.png)

RTX 4050 dizüstü, model C, 15 kayıtlı görüntü × 10 tekrar, ısınma ve CUDA eşitlemesiyle. Tespitten sınıfa medyan 59,4 ms, P95 127,1 ms. Buradan **tahmini** 16,8 kare/s çıkar. Canlı yakalama ölçülmedi. En pahalı aşama 33,1 ms ile tahta tespitidir, CNN 9,4 ms sürer. İşlem ortalama 1,35 CPU çekirdeği kullandı, GPU'da en çok 104 MiB ayrıldı.

## Sık yapılan hatalar

- Yalnızca bulunan tahtaların doğruluğunu uçtan uca başarı diye vermek (C'de %75,5, doğrusu %60,4).
- Yüksek IoU'yu yüksek tespit oranı sanmak.
- Kayıtlı görüntüdeki gecikmeden canlı FPS iddiası çıkarmak.

## Kendinizi sınayın

1. Tespit oranı %100 olsaydı C'nin uçtan uca dolu kare doğruluğu yaklaşık ne olurdu?
2. Bu tam tahta sayısını artırır mıydı?

<details><summary>Yanıtlar</summary>

1. R-A değerine yakın, yaklaşık %77. 2. Hayır. R-A'da da 0 / 15.
</details>

[Sonraki: Hata çözümlemesi](80_model_failure_analysis.md)
