# 113. Alfa-beta budama

**Amaç:** Sonucu değiştirmeden ağacın büyük bölümünü atlamak.

## Fikir

Önceki dersteki ağaçta A = 3 bulundu. B'nin ilk yaprağı 2 çıkınca iş biter: siyah en az bu kadar iyisini yapabilir, yani B en çok 2'dir. Beyazın elinde zaten 3 vardır. **9'a hiç bakılmaz.**

- $\alpha$: sırası gelen tarafın şimdiden garantilediği en iyi puan
- $\beta$: rakibin izin vereceği en yüksek puan
- $\alpha \ge \beta$ olunca kalan hamleler atlanır

```python
def search(board, depth, alpha, beta):
    if depth == 0 or board.is_game_over():
        return evaluate(board)
    for move in ordered(board.legal_moves):
        board.push(move)
        score = -search(board, depth - 1, -beta, -alpha)  # pencere ters döner
        board.pop()
        if score >= beta:
            return score  # kesme
        alpha = max(alpha, score)
    return alpha
```

## Kazanç

Hamleler en iyiden kötüye sıralıysa bakılan yaprak sayısı:

$$ N_{\text{en iyi}} = b^{\lceil d/2 \rceil} + b^{\lfloor d/2 \rfloor} - 1 $$

$b=35$, $d=4$ için $1225 + 1225 - 1 = 2449$. Tam ağaç 1.500.625'tir. Kabaca aynı sürede **iki kat derinlik** demektir. En kötü sıralamada kazanç sıfırdır, bu yüzden sıralama ayrı bir derstir.

### Kendi ölçümümüz

Taktik bir konumda (48 yasal hamle), yalnızca taş sayan küçük bir programla sayılan yapraklar:

| | Derinlik 2 | Derinlik 3 | Kök puanı |
|---|---:|---:|---|
| Minimax | 2.039 | 97.862 | aynı |
| Alfa-beta, sırasız | 643 | 10.842 | aynı |
| Alfa-beta, alışlar önce | 83 | 2.123 | aynı |

Üç yöntem de aynı puanı buldu, sıralı alfa-beta derinlik 3'te 46 kat az yaprağa baktı.


## Kesin olan ve olmayan

Alfa-beta **kesindir**: kökteki puan minimax ile aynıdır. Stockfish buna kesin olmayan yöntemler ekler: *null move pruning*, *futility pruning*, *razoring*, *late move reductions*. Bunlar "büyük olasılıkla gereksiz" der ve nadiren yanılır. Karşılığında çok daha derine inilir.

Budanan bir dalın gerçek puanı bilinmez, yalnızca sınırı bilinir. UCI'daki `lowerbound` ve `upperbound` bundan gelir. Program sınır olan puanları göstermez, yalnızca kesin puanları gösterir ([principal_variation.py](../src/chessvision/engine/principal_variation.py)).

## Kendinizi sınayın

1. Yapraklar A(3, 5), B(6, 1) olsaydı budama olur muydu?
2. Neden $\alpha$ ve $\beta$ bir alt katta yer ve işaret değiştirir?

<details><summary>Yanıtlar</summary>

1. Hayır. B’nin ilk yaprağı 6, 3’ten büyüktür, ikinciye bakmak gerekir. 1 bulununca B = 1 olur. 2. Alt katta rakip oynar. Benim alt sınırım onun üst sınırıdır ve puanlar ters işaretlidir.
</details>

[Önceki ders](112_minimax_ve_negamax.md) · [Sonraki ders](114_yinelemeli_derinlesme_ve_siralama.md)
