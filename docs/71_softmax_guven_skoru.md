# 71. Softmax güven skoru

Güven skoru, softmax çıktısındaki en büyük değerdir. Modelin kendi içindeki göreli tercihini gösterir. Doğru olma olasılığı olarak okunabilmesi için ayrıca sınanması gerekir.

## Ölçütler

$p$ 13 olasılık, $p_{(1)}$ en büyük ve $p_{(2)}$ ikinci büyük değer olsun:

- **Güven:** $p_{(1)}$
- **Marj:** $p_{(1)} - p_{(2)}$
- **Entropi:** $-\sum_k p_k \ln p_k$. Sıfır tam kararlı, $\ln 13 = 2{,}565$ tam kararsız demektir.

## Softmax neden "bilmiyorum" diyemez?

Olasılıkların toplamı 1 olmak zorundadır. Model hiç görmediği bir çizimle karşılaşınca da bütün payı 13 sınıfa dağıtır. "Hiçbirine benzemiyor" seçeneği yoktur.

## Ölçüm (D4)

| | A | B | C |
|---|---:|---:|---:|
| Doğru tahminde ortalama güven | 0,982 | 0,977 | 0,976 |
| Yanlış tahminde ortalama güven | 0,746 | 0,761 | 0,687 |
| Yanlış tahminde ortalama entropi | 0,720 | 0,669 | 0,862 |
| 0,90 üstü güvenli hata | 425 | 369 | 84 |
| 0,99 üstü güvenli hata | 78 | 95 | 6 |

C yanıldığında daha kararsızdır. Bu yararlıdır, çünkü düşük güven kullanıcıya uyarı olarak gösterilebilir. Yine de C'nin D4'teki 652 hatasının 84'ü 0,90 eşiğini geçer. Tek bir eşik bütün hataları yakalamaz.

Uç bir örnek: `monolith` beyaz kalesi 0,99'un üstünde güvenle beyaz piyon sanıldı.

## Eşik seçmek

Eşik yükseldikçe kalan hatalar azalır, ama daha çok doğru tahmin de reddedilir. Dengeyi kurmak için hata sayısı ile kapsam birlikte raporlanmalıdır. Bu fazda eşik **seçilmedi**, yalnızca dört sabit değer raporlandı.

## Sık yapılan hatalar

- "Güven 0,95, demek ki %95 doğru" demek. Bunun için bir sonraki dersteki ölçüm gerekir.
- Boş kareleri katarak ortalama güven yazmak. Boşlar çok kolay ve çok sayıdadır.

## Kendinizi sınayın

1. $p = (0{,}5; 0{,}5; 0; \dots)$ için marj ve entropi nedir?
2. Güven yüksekken entropi de yüksek olabilir mi?

<details><summary>Yanıtlar</summary>

1. Marj 0, entropi $\ln 2 = 0{,}693$. 2. Hayır. Güven 1'e yaklaştıkça kalan pay küçülür ve entropi sıfıra gider.
</details>

[Sonraki ders: Model kalibrasyonu](72_model_calibration.md)
