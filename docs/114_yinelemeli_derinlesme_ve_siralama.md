# 114. Yinelemeli derinleşme ve hamle sıralama

**Amaç:** Süre dolduğunda her an kullanılabilir bir yanıta sahip olmak.

## Yinelemeli derinleşme

Motor doğrudan 20 derinliğe inmez. Önce 1, sonra 2, sonra 3...

```text
derinlik 1  ► e4 +0.30   ┐
derinlik 2  ► e4 +0.29   │ her turun sonunda
...                      │ kullanılabilir bir yanıt var
derinlik 18 ► e4 +0.33   ┘
süre doldu  ► son tamamlanan turu kullan
```

Baştan yinelemek israf gibi görünür. Oysa son tur bütün öncekilerden büyüktür:

$$ \frac{\sum_{i=1}^{d} b^i}{b^d} \approx \frac{b}{b-1} $$

$b=35$ için fazlalık yalnızca %3'tür. Karşılığında bir sonraki tur için çok iyi bir **hamle sırası** elde edilir, bu da alfa-betayı hızlandırır. Toplam süre çoğu zaman kısalır.

Ekranda sayıların canlı değişmesinin sebebi budur. Aramayı erken durdurduğunuzda gördüğünüz satırlar geçerlidir, yalnızca daha sığdır (`CANCELLED`).

## Sıralama ipuçları

1. Önceki turda en iyi çıkan hamle (bellek tablosundan)
2. Kazançlı alışlar: ucuz taşla pahalı taşı almak
3. Başka dallarda kesme yapmış sessiz hamleler (*killer*, *history*)
4. Kalan sessiz hamleler

## Aday satırları neden titreyebilir?

MultiPV'de motor her derinlik turunda önce 1., sonra 2., sonra 3. adayı yazar. Eski ikinci hamle birinciye yükseldiğinde, yeni ikinci gelene kadar iki satır **aynı hamleyi** gösterirdi. `Collector` sınıfı bir tur tamamlanana kadar eski tutarlı kümeyi korur.

## Kendinizi sınayın

1. $b = 2{,}3$ için aynı formül ne verir? Yorumlayın.
2. Süre 5. derinlik turunun ortasında bitti. Hangi yanıt güvenlidir?

<details><summary>Yanıtlar</summary>

1. $2{,}3/1{,}3 \approx 1{,}77$. Etkin dallanma küçükken yineleme %77 pahalıdır, sıralama ve bellek tablosu bunu geri kazandırır. 2. 4. derinliğin yanıtı. Yarım turda, önceki en iyi hamleyle başlandıysa bulunan daha iyi hamle de kullanılabilir.
</details>

[Önceki ders](113_alfa_beta_budama.md) · [Sonraki ders](115_sakinlik_aramasi.md)
