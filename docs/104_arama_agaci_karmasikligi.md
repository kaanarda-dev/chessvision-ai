# 104. Arama ağacı ve karmaşıklık

**Amaç:** Kaçan hamleleri aramanın neden iki yarım hamlede durduğunu görmek.

## Dallanma

Her konumda ortalama $b$ yasal hamle varsa $d$ yarım hamle derinlikte

$$ N(d) \approx b^d $$

yol vardır. Başlangıç konumunda kesin sayılar:

| Derinlik | Yol sayısı |
|---:|---:|
| 1 | 20 |
| 2 | 400 |
| 3 | 8.902 |
| 4 | 197.281 |

Oyun ortasında $b$ çoğu zaman 30–40 olur. Dördüncü derinlik milyona yaklaşır.

## Budama

Son hamle en çok dört kareyi değiştirebilir (rok). Öyleyse birinci hamleden sonra hedefle fark dörtten çoksa ikinci hamleyi hiç denemeye gerek yoktur:

```text
her yasal a için:
    fark ← kare_farkı(a sonrası, hedef)
    fark > 4 ise geç
    her yasal b için, yalnızca farklı karelerde:
        sonuç = hedef ise (a, b) bir açıklamadır
```

Baştaki fark 8'den büyükse arama hiç başlamaz. Budama **hiçbir doğru yanıtı atmaz**, çünkü sınır kuraldan gelir. Ölçümde kurtarma başına ortanca 28 hamle uygulandı.

## Bütçe

Hız garantisi için iki sınır vardır: en çok 20.000 uygulanan hamle ve 50 ms ([config.yaml](../config.yaml), `tracking`). Sınır dolarsa **bulunan kısmi yanıt kullanılmaz**. Aramanın yarısında tek açıklama görmek, açıklamanın tek olduğunu göstermez.

## Neden üç değil?

Maliyet tek neden değildir. Derinlik arttıkça aynı resme giden yol sayısı da artar. Örneğin `e2e3` sonra `e3e4`, `e2e4` ile aynı yerleşimi verir, hamle sırası da değişebilir. Yani daha derin arama daha çok sahte açıklama üretir. Doğru çözüm daha çok bilgi vermektir: oyunun PGN'ini içe aktarmak bütün konumları bilinen yapar.

## Kendinizi sınayın

1. $b=35$ için iki ve üç derinlikte kaç yol vardır?
2. Neden sınır 4, 2 değil?

<details><summary>Yanıtlar</summary>

1. 1.225 ve 42.875. 2. İkinci hamle rok olabilir, o dört kareyi değiştirir.
</details>

[Önceki ders](103_belirsizlik_ve_esitleme.md) · [Sonraki ders](105_gecmis_agaci_ve_geri_alma.md)
