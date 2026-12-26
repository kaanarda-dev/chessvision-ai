# 98. FEN ve bir resmin söyleyemedikleri

**Amaç:** FEN'in altı alanını ve bunlardan yalnızca birinin neden resimden okunabildiğini öğrenmek.

## Altı alan

```text
r3k2r/pppq1ppp/2n5/3pP3/8/2N5/PPPQ1PPP/R3K2R  w  KQkq  d6  0  12
              1                               2   3    4   5  6
```

| # | Alan | Anlamı | Resimde görünür mü? |
|---|---|---|---|
| 1 | Taş yerleşimi | 8. sıradan 1. sıraya, rakam = boş kare sayısı, büyük harf = beyaz | **Evet** |
| 2 | Sıra | `w` beyaz, `b` siyah | Hayır. Yalnızca bir taraf şah çekiliyorsa çıkarılır |
| 3 | Rok hakları | `K` `Q` beyaz kısa/uzun, `k` `q` siyah, `-` yok | Hayır. Şah gidip dönmüş olabilir |
| 4 | Geçerken alma karesi | İki kare ilerleyen piyonun atladığı kare | Hayır. Yalnızca son hamlede geçerlidir |
| 5 | Yarım hamle sayacı | Son piyon hamlesi veya alıştan beri yarım hamle (50 hamle kuralı) | Hayır |
| 6 | Hamle numarası | Siyahın her hamlesinden sonra bir artar | Hayır |

Konum tekrarı FEN'de hiç yoktur, ancak hamle geçmişinden bilinir.

## Bilinmeyeni uydurmamak

Oyun ortasında açılan bir tahta için [`Position`](../src/chessvision/tracking/fen_manager.py) üç şey tutar: çalışan bir FEN, hangi alanların varsayım olduğu ve olası rok hakları.

```text
r3k2r/... ? ? - ? ?      ekranda görünen (NOT COMPLETE)
full_fen → None          eksik alan varken tam FEN verilmez
```

Bilgi zamanla çoğalır:

- Şahta olan taraf belliyse sıra bellidir.
- İlk hamle, sıranın kimde olduğunu gösterir.
- İlk alış veya piyon hamlesi yarım hamle sayacını sıfırlar, sayaç artık bilinir.
- Şah oynayınca o tarafın rok hakkı kesin olarak biter.

Kalanları kullanıcı tıklayarak girer.

## Projenin geçerken alma kuralı

FEN'in ilk tanımında, iki kare ilerleyen her piyondan sonra kare yazılır. Biz yalnızca **yasal bir geçerken alma varsa** yazarız (`board.fen(en_passant="legal")`). Böylece aynı durumlar aynı metni verir. Başka programların `e3` yazdığı yerde bizim `-` yazmamız hata değildir.

## Kendinizi sınayın

1. 1. e4 sonrasında bizim FEN'imizin dördüncü alanı nedir?
2. `4k3/8/8/8/8/8/8/K3R3` konumunda sıra kimdedir?
3. İki tahta aynı görünüyor. FEN'leri farklı olabilir mi?

<details><summary>Yanıtlar</summary>

1. `-`, çünkü `d4` veya `f4`'te siyah piyon yoktur. 2. Siyahtadır. Siyah şah çekilmiş, sıra beyazda olsaydı konum yasa dışı olurdu. 3. Evet, sıra, haklar veya sayaçlar farklı olabilir.
</details>

[Önceki ders](97_tahta_gosterimi_ve_koordinatlar.md) · [Sonraki ders](99_uci_san_pgn.md)
