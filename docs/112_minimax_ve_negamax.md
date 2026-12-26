# 112. Minimax ve negamax

**Amaç:** İki tarafın da en iyisini oynadığı varsayımını koda çevirmek.

## Minimax

Beyaz puanı büyütmek, siyah küçültmek ister. Yapraktan köke doğru:

```text
                 kök (beyaz, en büyüğü seçer)  → 3
                /                             \
        A (siyah, en küçüğü)  → 3      B (siyah, en küçüğü)  → 2
          /        \                     /        \
         3          5                   2          9
```

A'da siyah 3'ü, B'de 2'yi seçer. Beyaz için A daha iyidir. B'deki 9 aldatıcıdır, çünkü siyah oraya izin vermez.

## Negamax

Satranç sıfır toplamlıdır: birinin kazancı diğerinin kaybıdır.

$$ \min(a, b) = -\max(-a, -b) $$

Böylece iki ayrı durum yerine tek formül yeter:

$$ V(p) = \max_{h} \big( -V(p \cdot h) \big) $$

```python
def negamax(board, depth):
    if depth == 0 or board.is_game_over():
        return evaluate(board)  # sırası gelen tarafa göre
    best = -INFINITY
    for move in board.legal_moves:
        board.push(move)
        best = max(best, -negamax(board, depth - 1))
        board.pop()
    return best
```

Eksi işareti taraf değişimidir. En sık hata, `evaluate` işlevinin hep beyaza göre puan vermesidir. O zaman işaretler bir katta doğru, bir katta ters olur. UCI puanının sırası gelen tarafa göre olması da bu yüzdendir.

## Değerlendirme örneği

Eğitim amaçlı en basit işlev taş sayar: piyon 100, at 320, fil 330, kale 500, vezir 900. Stockfish'in değerlendirmesi böyle **değildir**, bir sinir ağıdır.

## Kendinizi sınayın

1. Yukarıdaki ağaçta B’nin yaprakları 4 ve 9 olsaydı kök kaç olurdu?
2. `evaluate` siyahın sırasında beyaza göre +3 verirse negamax ne döndürmelidir?

<details><summary>Yanıtlar</summary>

1. B = 4, kök = 4. Beyaz B’yi seçer. 2. −3, çünkü puan sırası gelen siyaha göre olmalıdır.
</details>

[Önceki ders](111_oyun_agaci_ve_derinlik.md) · [Sonraki ders](113_alfa_beta_budama.md)
