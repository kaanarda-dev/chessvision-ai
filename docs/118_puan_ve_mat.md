# 118. Puan, mat ve değerlendirme çubuğu

**Amaç:** +1,25 ile +M3 arasındaki farkı ve çubuğun neyi göstermediğini bilmek.

## Santipiyon

100 santipiyon (cp) = 1 piyon birimi. Ama bu artık "bir piyon fazla" demek değildir. Stockfish puanı şöyle ölçekler: **+1,00, motorun kendisiyle uzun süreli oyununda kazanma olasılığı %50 olan konumdur.** İnsan oyunu için bir olasılık vermez.

## Bakış açısı

UCI puanı sırası gelen tarafa göredir. Ekranda hep beyaza göre gösterilir:

$$ s_{\text{beyaz}} = \begin{cases} s & \text{beyazın sırası} \\ -s & \text{siyahın sırası} \end{cases} $$

| Ekran | Anlamı |
|---|---|
| `+1.25` | Beyaz daha iyi |
| `-2.40` | Siyah daha iyi |
| `+M3` | Beyaz 3 hamlede zorla mat eder |
| `-M5` | Siyah 5 hamlede zorla mat eder |
| `1-0` | Mat oldu, oyun bitti |

Mat puanı büyük bir cp sayısı **değildir**. "Mat 3" ile "+900 cp" farklı türden bilgilerdir, bu yüzden [evaluation.py](../src/chessvision/engine/evaluation.py) içinde ayrı türde saklanır. Sayıya çevirip ortalama almak anlamsız olurdu.

## Çubuk

Beyazın payı:

$$ f(s) = 0{,}5 + 0{,}46 \cdot \tanh\!\left(\frac{s}{400}\right) $$

| $s$ (cp) | $f(s)$ |
|---:|---:|
| 0 | 0,500 |
| 50 | 0,557 |
| 100 | 0,613 |
| 300 | 0,792 |
| 1000 | 0,954 |
| mat | 1,000 |

Neden $\tanh$? Sıfırın çevresinde neredeyse doğrusaldır, küçük farklar görünür. Büyük değerlerde doyar, +9 ile +15 aynı görünür. Tek işlevdir, $f(-s) = 1 - f(s)$ olur. 0,46 çarpanı tam dolu çubuğu yalnızca mata ayırır. Sabitler okunaklılık için seçildi, veriden kestirilmedi. **Çubuk kazanma olasılığı değildir.**

Geçiş yumuşaktır: her çizimde $x \leftarrow x + (1 - e^{-\Delta t/0{,}12})(f - x)$. Zaman farkı kullanıldığı için pencere hızı değişse de hareket aynı görünür.

## WDL

`win/draw/loss 7/92/1` satırı, Stockfish geliştiricilerinin kendi oyunlarına uydurduğu bir modelin kazanma, berabere ve kaybetme tahminidir. İki insanın oyunu için geçerli değildir.

## Kendinizi sınayın

1. Siyahın sırasında motor `score cp -150` yazdı. Ekranda ne görünür?
2. +0,30 ile +0,35 arasındaki fark önemli midir?

<details><summary>Yanıtlar</summary>

1. `+1.50`, beyaz iyidir. 2. Genellikle hayır. Aynı arama yinelendiğinde bile bu kadar oynayabilir.
</details>

[Önceki ders](117_nnue.md) · [Sonraki ders](119_ana_yol_ve_multipv.md)
