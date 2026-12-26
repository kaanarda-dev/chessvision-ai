# 101. İki resimden hamleyi bulmak

**Amaç:** Hamleyi karelere bakıp tahmin etmek yerine neden bütün olasılıkları denediğimizi anlamak.

## Kolay ama yanlış yol

"Bir kare boşaldı, bir kare doldu, demek ki taş oraya gitti." Bu kural sıradan hamlede işler, şunlarda bozulur:

| Hamle | Değişen kare |
|---|---:|
| Sıradan hamle, alış, terfi | 2 |
| Geçerken alma | 3 |
| Rok | 4 |

Ayrıca kural, hamlenin yasal olup olmadığını hiç sormaz.

## Doğru yol: üret ve karşılaştır

```text
eşleşen ← []
her yasal h için:
    h'nin kalkış ve varış kareleri değişmediyse geç
    kopyada h'yi oyna
    sonuç, görülen tahtanın 64 karesiyle aynıysa eşleşen ← eşleşen + h
tam bir eşleşme varsa kabul et
```

Değişen kareler yalnızca **iş azaltır**. Kararı 64 karenin tam karşılaştırması verir. Bu yüzden rok, geçerken alma ve terfi için ayrı kod gerekmez, hepsi hamle üretiminden bedava gelir. Kod: [`detect`](../src/chessvision/tracking/move_detector.py).

## Tek yasal hamle neden tektir?

Aynı konumdan çıkan iki farklı yasal hamle farklı yerleşim üretir: kalkış, varış veya terfi taşı değişiktir. Dolayısıyla konum tam biliniyorsa tek adımda belirsizlik oluşmaz. Hatasız 20 rastgele oyunluk testte de oluşmadı. Belirsizlik, konum eksik bilindiğinde veya hamle kaçırıldığında başlar ([103. ders](103_belirsizlik_ve_esitleme.md)).

## Gözle görün

```powershell
.\.venv\Scripts\python.exe -m chessvision track inspect --demo castling
```

`N` ile ilerleyin. Sağda her yasal hamlenin neden elendiği yazar: "g1 did not change" (kare değişmedi) veya "differs on f1 h1" (şu kareler tutmuyor).

## Kendinizi sınayın

1. Bir piyon yanlışlıkla fil okundu. Ne olur?
2. Neden kopya üzerinde deniyoruz?

<details><summary>Yanıtlar</summary>

1. Hiçbir yasal hamle bu tahtayı vermez, okuma kabul edilmez, oyun yerinde kalır ve durum `RECOVERING`, ardından `DESYNCHRONIZED` olur. 2. Elenen bir hamle doğrulanmış konumu bozmasın diye.
</details>

[Önceki ders](100_yasal_hamle_uretimi.md) · [Sonraki ders](102_durum_makineleri_ve_zaman.md)
