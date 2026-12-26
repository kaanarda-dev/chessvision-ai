# 115. Sakinlik araması

**Amaç:** Aramayı kavganın ortasında kesmenin neden yanlış puan verdiğini görmek.

## Sorun

Derinlik sınırı tam şu anda bitsin: `Vxd5`. Vezir bir piyon aldı, taş sayımı +100 der. Bir sonraki hamlede piyon veziri geri alacaktır: gerçek sonuç −800'dür. Bu, **ufuk etkisinin** en sık görülen biçimidir.

## Çözüm

Yaprakta durmadan önce yalnızca **gürültülü** hamleleri (alışlar, terfiler) sakinleşene kadar sürdürmek:

```python
def quiet(board, alpha, beta):
    stand = evaluate(board)  # "hiçbir şey almak zorunda değilim"
    if stand >= beta:
        return stand
    alpha = max(alpha, stand)
    for move in captures(board):
        board.push(move)
        score = -quiet(board, -beta, -alpha)
        board.pop()
        if score >= beta:
            return score
        alpha = max(alpha, score)
    return alpha
```

`stand` satırı önemlidir. Alış yapmak zorunlu değildir, kötü alışlar geri çevrilebilir. İstisna şah çekilmesidir: o zaman beklemek seçenek değildir, bütün kaçışlara bakılır.

## Neden sonsuza gitmez?

Her alış tahtadan bir taş eksiltir. En çok 30 taş alınabilir (şahlar alınmaz). Pratikte birkaç hamlede biter.

## Ekrandaki izi

`depth 18/36` yazısındaki ikinci sayının birinciden büyük olmasının nedenlerinden biri sakinlik aramasıdır, diğeri uzatmalardır.

Stockfish'in uygulaması daha ayrıntılıdır: umutsuz alışları eler ve bellek tablosunu burada da kullanır.

## Kendinizi sınayın

1. Yalnızca alışlara bakan bir arama hangi tehdidi kaçırır?
2. `stand` satırı silinirse ne olur?

<details><summary>Yanıtlar</summary>

1. Sessiz hamleyle gelen matı veya çatalı. 2. Program her yaprakta alış yapmaya zorlanır. Savunulan piyonu alan veziri bile oynamış sayar ve puanlar anlamsızlaşır.
</details>

[Önceki ders](114_yinelemeli_derinlesme_ve_siralama.md) · [Sonraki ders](116_bellek_tablosu_ve_zobrist.md)
