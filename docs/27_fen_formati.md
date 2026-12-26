# 27 · FEN biçimi

Forsyth–Edwards Notation (FEN), bir satranç konumunu tek satırda gösterir. Başlangıç konumunu inceleyelim.

```text
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

| Alan | Başlangıç değeri | Anlamı |
|---|---|---|
| Taş dizilimi | İlk boşluğa kadar olan bölüm | 8. yataydan 1. yataya, her yatayda a'dan h'ye |
| Hamle sırası | w | Beyaz oynar. Siyah için b kullanılır |
| Rok hakları | KQkq | Beyaz kısa ve uzun, siyah kısa ve uzun rok hakları |
| Geçerken alma | - | Hedef kare belirtilmemiş |
| Yarım hamle sayacı | 0 | Son piyon hamlesi veya taş almadan beri geçen yarım hamleler |
| Tam hamle numarası | 1 | Siyahın hamlesinden sonra bir artar |

Büyük harfler beyaz, küçük harfler siyah taşları gösterir. P piyon, N at, B fil, R kale, Q vezir, K şahtır. Bir rakam yan yana kaç boş kare bulunduğunu söyler. Her yatayı açtığınızda tam sekiz kare elde etmelisiniz.

## e2–e4 hamlesini izleyelim

```python
import chess
from chessvision.dataset.labeler import label

board = chess.Board()
board.push_uci("e2e4")
print(board.fen())
print(label(board, "e2").name, label(board, "e4").name)
```

Dördüncü yatay `4P3` olur. Dört boş karenin ardından e4'te bir beyaz piyon ve sonra üç boş kare gelir. İkinci yatay `PPPP1PPP` olur. Etiketler sırasıyla `empty` ve `white_pawn` çıkar. Tahtayı ekranda çevirmek FEN'i değiştirmez.

## FEN'in sınırı

Tek bir FEN tüm oyun geçmişini saklamaz. `is_valid()` konumdaki temel tutarsızlıkları denetler. Üretilen örneklerin başlangıçtan yasal hamlelerle elde edildiğini sınamak için kaynak kaydındaki UCI dizisi de tekrar oynanır. Oyun kimliği hamlelerden, yerleşim kimliği ise yalnızca ilk alandan hesaplanır. Böylece sayaçları farklı iki özdeş taş dizilimi tek grup olarak ele alınır.

[Dersler ve kullanım kılavuzu](../README.tr.md)
