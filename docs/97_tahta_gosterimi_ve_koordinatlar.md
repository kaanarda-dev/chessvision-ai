# 97. Tahta gösterimi ve cebirsel koordinatlar

**Amaç:** Ağın verdiği 64 sayının nasıl satranç tahtasına dönüştüğünü anlamak.

## Görsel sıra ile satranç karesi farklıdır

Ağ kareleri resimdeki sırayla okur: sol üst köşe 0, sağ alt köşe 63. Satrançta ise her karenin adı bellidir. Dosya a–h, sıra 1–8. Beyaz alttaysa sol üst köşe `a8`, siyah alttaysa `h1` olur.

```text
beyaz altta                 siyah altta
0 → a8  ...  7 → h8         0 → h1  ...  7 → a1
...                         ...
56 → a1 ... 63 → h1         56 → h8 ... 63 → a8
```

python-chess kareleri `a1 = 0`, `b1 = 1`, …, `h8 = 63` diye numaralar:

$$ \text{kare} = 8\cdot(\text{sıra}-1) + \text{dosya} $$

Dönüşümü tek yer yapar: [`board_converter.to_placement`](../src/chessvision/tracking/board_converter.py). Yön bilgisi burada tüketilir. Sonrasında kodun hiçbir yeri tahtanın hangi yönden göründüğünü bilmez. Bu yüzden `O` tuşu ile yön değiştirmek hamle üretemez.

## Bitboard

64 karelik bir evet/hayır bilgisi tek bir 64 bitlik tam sayıya sığar. "Beyaz piyonlar nerede?" sorusunun yanıtı tek sayıdır. python-chess tahtayı altı taş türü ve iki renk için sekiz sayıyla tutar.

Projede bu sekiz sayıya *imza* denir. İki tahtanın farklı kareleri XOR ile bulunur:

```python
out = 0
for x, y in zip(a, b, strict=True):
    out |= x ^ y  # Aynı bitler sıfırlanır, farklar kalır.
```

Örnek: 1. e4 sonrasında yalnızca `e2` ve `e4` bitleri 1 olur. Metin karşılaştırmaktan çok daha hızlıdır, bu da yüzlerce olası hamleyi denemeyi ucuzlatır.

## Kendinizi sınayın

1. `h1` karesinin python-chess numarası kaçtır?
2. Siyah alttayken görsel sıra 60 hangi karedir?
3. Yön yanlış seçilirse başlangıç konumunda ne görülür?

<details><summary>Yanıtlar</summary>

1. 8·0 + 7 = 7. 2. Alt satır `h8`'den `a8`'e gider, beşinci kare `d8`. 3. Beyaz ve siyah taşlar yer değiştirmiş görünür. Program bunu tanır ve "Press O" der, ama yönü kendisi değiştirmez.
</details>

[Önceki ders](96_real_time_error_analysis.md) · [Sonraki ders](98_fen.md)
