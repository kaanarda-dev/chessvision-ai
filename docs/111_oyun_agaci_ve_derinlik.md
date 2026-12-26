# 111. Oyun ağacı, dallanma ve derinlik

**Amaç:** Aramanın neden bu kadar pahalı olduğunu hesaplamak.

## Ağaç

Kök şimdiki konumdur. Her yasal hamle bir dal, her sonuç bir düğümdür. **Derinlik** yarım hamleyle (*ply*) ölçülür: beyaz oynar 1, siyah yanıtlar 2.

$$ N(d) \approx b^d $$

$b$ dallanma katsayısıdır. Oyun ortasında 35 almak iyi bir yaklaşımdır.

| Derinlik | $35^d$ | Saniyede 1 milyon konumla |
|---:|---:|---:|
| 2 | 1.225 | 1,2 ms |
| 4 | 1.500.625 | 1,5 s |
| 6 | 1,84 milyar | 31 dakika |
| 8 | 2,25 trilyon | 26 gün |

Stockfish bir saniyede 15'in üstünde derinlik bildirir. Bunu ağacın tamamına bakarak yapmaz. İyi sıralama, budama ve azaltma ile **etkin dallanma katsayısı** çok düşer:

$$ b_{\text{etkin}} = N^{1/d} $$

Örneğin 2.400.000 düğümle 18 derinlik için $2400000^{1/18} \approx 2{,}3$ olur. 35 yerine yaklaşık iki dal!

## Derinlik eşit değildir

- `depth 20`, bütün yolların 20 yarım hamle incelendiği anlamına gelmez. Umutsuz dallar daha erken kesilir, zorlayıcı dallar uzatılır.
- `depth 20/36` yazısında 36 **seçici derinliktir** (*seldepth*), en uzun dal.
- İki farklı motorun derinliği karşılaştırılamaz.
- Aynı derinlik her konumda aynı süreyi almaz. Bu yüzden programda her derinlik aramasının bir de zaman tavanı vardır (`cap_ms`, 60 saniye).

## Ufuk etkisi

Arama bir yerde durur. Kayıp tam o noktadan sonraysa motor onu görmez. Çözüm sonraki derslerdedir, özellikle [115. ders](115_sakinlik_aramasi.md).

## Kendinizi sınayın

1. Dallanma 35 yerine 6 olsaydı 8 yarım hamle kaç konum ederdi?
2. Neden DEPTH 25 için kesin bir süre yazamayız?

<details><summary>Yanıtlar</summary>

1. $6^8 = 1.679.616$. 2. Konumun karmaşıklığı, iş parçacığı, bellek ve işlemci hızı süreyi değiştirir. Süre ancak ölçülür.
</details>

[Önceki ders](110_uci_protokolu.md) · [Sonraki ders](112_minimax_ve_negamax.md)
