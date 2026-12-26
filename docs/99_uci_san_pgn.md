# 99. UCI, SAN ve PGN

**Amaç:** Aynı hamlenin üç yazılışını ve her birinin ne işe yaradığını bilmek.

| Hamle | UCI | SAN |
|---|---|---|
| Şah piyonu iki kare | `e2e4` | `e4` |
| Beyaz kısa rok | `e1g1` | `O-O` |
| Geçerken alma | `e5d6` | `exd6` |
| Vezire çıkıp şah çekme | `g2h1q` | `gxh1=Q+` |
| Mat | `d8h4` | `Qh4#` |

**UCI** makine içindir: kalkış, varış ve gerekirse terfi harfi. Konumu bilmeden okunur, ama taşı söylemez.

**SAN** insan içindir. Kısadır, çünkü konumu bildiğimizi varsayar. İki at `d2`'ye gidebiliyorsa `Nbd2` gibi ayırt edici eklenir. Bu yüzden SAN üretmek için bütün yasal hamleler gerekir. Projede [`describe`](../src/chessvision/tracking/move_detector.py) SAN'ı hamleden **önceki** tahtayla hesaplar.

**PGN** bütün oyunun metnidir: köşeli parantezli başlıklar, SAN hamleler, varyantlar ve sonuç.

```text
[White "?"]
[SetUp "1"]
[FEN "1n4k1/P7/8/8/8/8/6p1/K6R w - - 0 1"]

1. axb8=N gxh1=Q+ *
```

- Başlangıç standart değilse `SetUp` ve `FEN` başlıkları gerekir.
- Oyuncu adları ve tarih resimde yoktur, `?` kalır. Program uydurmaz.
- Görülmeden bulunan hamlelerin yanına `recovered, not seen` notu düşülür.
- Geri dönülüp başka hamle oynandıysa eski hamle varyant olarak parantez içinde kalır.
- Başlangıç alanları eksikse dışa aktarma reddedilir.

## Alıştırma

```powershell
.\.venv\Scripts\python.exe -m chessvision track inspect --demo promotion --json
```

Çıktıdaki `accepted` (UCI) ile `moves` (SAN) alanlarını eşleştirin.

## Kendinizi sınayın

1. `e7e8` geçerli bir piyon hamlesi olabilir mi?
2. SAN neden konumsuz okunamaz?

<details><summary>Yanıtlar</summary>

1. Hayır, terfi harfi zorunludur: `e7e8q`. 2. `Nf3` hangi attan söz ettiğini yazmaz, bunu yalnızca konum belirler.
</details>

[Önceki ders](98_fen.md) · [Sonraki ders](100_yasal_hamle_uretimi.md)
