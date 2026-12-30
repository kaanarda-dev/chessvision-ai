# 116. Bellek tablosu ve Zobrist özeti

**Amaç:** Aynı konumu ikinci kez hesaplamamak.

## Aynı konuma farklı yollar

`1. d4 Af6 2. c4` ile `1. c4 Af6 2. d4` aynı konuma varır (*transposition*). **Bellek tablosu** (*transposition table*) bakılan konumun derinliğini, puanını, puanın kesin mi sınır mı olduğunu ve en iyi hamlesini saklar.

## Zobrist özeti

Tahtayı her düğümde baştan özetlemek pahalıdır. Bir kez rastgele 64 bitlik sayılar üretilir:

| Özellik | Adet |
|---|---:|
| 12 taş × 64 kare | 768 |
| Sıra siyahta | 1 |
| Rok hakları | 4 |
| Geçerken alma sütunu | 8 |
| **Toplam** | **781** |

$$ Z = \bigoplus_{\text{taş } t,\ \text{kare } k} R[t][k] \;\oplus\; \text{sıra} \;\oplus\; \text{rok} \;\oplus\; \text{sütun} $$

$x \oplus x = 0$ olduğundan hamle yapınca yalnızca değişen parçalar işlenir. At g1'den f3'e giderken:

$$ Z' = Z \oplus R[A][g1] \oplus R[A][f3] \oplus \text{sıra} $$

Tahtanın büyüklüğünden bağımsız, birkaç işlem.

## Çakışma

İki farklı konumun özeti eşit olabilir. $n$ konumda en az bir çakışma olasılığı yaklaşık $n^2 / 2^{65}$'tir. Bir milyar konumda $\approx \%2{,}7$ eder. Motorlar bunu göze alır ve tablodan gelen hamlenin yasal olduğunu denetler.

## Hash ayarı

Stockfish 19'da bir kayıt 10 bayttır, üç kayıt 32 baytlık bir kümede durur. 256 MiB için:

$$ \frac{256 \cdot 2^{20}}{32} \cdot 3 = 25.165.824 \text{ kayıt} $$

Tablo dolunca (`hashfull` 1000'e yaklaşınca) değerli kayıtlar ezilir. Bir saniyelik aramada bu olmaz, dakikalarca süren aramada olur. Ölçümlerimiz [Faz 11 raporundadır](faz_11_raporu.md). Daha büyük bellek kendi başına hız getirmez.

## Bizim önbelleğimizle karıştırmayın

Motorun tablosu milyonlarca **ara** konumu tutar. Projenin önbelleği ([121. ders](121_analiz_onbellegi.md)) yalnızca tamamlanmış analizleri tutar.

## Kendinizi sınayın

1. Şah f1’e gidip rok hakkı kaybolursa kaç XOR gerekir?
2. Tablodaki kayıt 8 derinlikte, bize 12 gerekiyor. Kayıt işe yarar mı?

<details><summary>Yanıtlar</summary>

1. Eski kare, yeni kare, sıra ve kaybolan her rok hakkı için birer tane: iki hakla toplam 5. 2. Puanı kullanılamaz, ama en iyi hamlesi sıralama için çok değerlidir.
</details>

[Önceki ders](115_sakinlik_aramasi.md) · [Sonraki ders](117_nnue.md)
