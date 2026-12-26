# 110. UCI: motorla konuşma dili

**Amaç:** Programımızın başka bir programla satır satır nasıl konuştuğunu izlemek.

**UCI** (Universal Chess Interface), motor ile arayüz arasında düz metin protokolüdür. Motor ayrı bir süreçtir. Biz standart girdisine (`stdin`) yazarız, o standart çıktısına (`stdout`) yazar.

## Bir konuşma

```text
program ►  uci
motor   ◄  id name Stockfish 19
motor   ◄  option name Hash type spin default 16 min 1 max 33554432
motor   ◄  uciok                              ← el sıkışma bitti
program ►  setoption name Threads value 4
program ►  isready
motor   ◄  readyok                            ← ayarlar uygulandı
program ►  position startpos moves e2e4 e7e5
program ►  go movetime 1000
motor   ◄  info depth 12 seldepth 19 multipv 1 score cp 31 nodes 48211 pv g1f3 b8c6
motor   ◄  bestmove g1f3 ponder b8c6
```

| Alan | Anlamı |
|---|---|
| `depth` | Tamamlanan derinlik, yarım hamle |
| `seldepth` | En uzun incelenen dal |
| `multipv` | Kaçıncı aday |
| `score cp` / `score mate` | Puan veya zorunlu mat, **sırası gelen tarafa göre** |
| `nodes`, `nps` | Bakılan konum, saniyedeki konum |
| `hashfull` | Belleğin doluluğu, binde |
| `pv` | Beklenen devam yolu |

## Üç tuzak

1. **Bakış açısı.** Siyahın sırası varken `score cp 40` siyah iyidir demektir. Biz her puanı beyaza çeviririz ([118. ders](118_puan_ve_mat.md)).
2. **`stop` hemen bitirmez.** Motor `stop` alınca bir `bestmove` daha yazar. O satır okunmadan yeni aramaya geçilirse eski yanıt yeni konumun sanılır.
3. **Geçmiş.** Yalnızca FEN gönderilirse motor konum tekrarını bilemez. Biz başlangıcı ve bütün hamleleri göndeririz.

Protokolün ayrıştırılmasını `python-chess` yapar. Bizim kodumuz ([stockfish_engine.py](../src/chessvision/engine/stockfish_engine.py)) süreci açar, ayarları motorun bildirdiği aralığa sığdırır ve kapanışı yönetir. Dört yöntemi olan başka bir motor da aynı yere takılabilir.

## Kendiniz deneyin

PowerShell'de motoru doğrudan açıp yukarıdaki satırları yazın:

```powershell
& "$env:LOCALAPPDATA\ChessVision\engines\stockfish\sf_19\stockfish-windows-x86-64-universal.exe"
```

## Kendinizi sınayın

1. `isready` neden gerekli, ayarı gönderip geçemez miyiz?
2. `info ... score mate -3` siyahın sırasında geldi. Kim mat ediyor?

<details><summary>Yanıtlar</summary>

1. `setoption` yanıt vermez. Büyük bellek ayırmak zaman alır, hazır olduğunu ancak `readyok` söyler. 2. Eksi, sırası gelen tarafın (siyah) mat olacağını söyler. Beyaz üç hamlede mat eder, ekranda `+M3` görünür.
</details>

[Önceki ders](109_satranc_motoru_nedir.md) · [Sonraki ders](111_oyun_agaci_ve_derinlik.md)
