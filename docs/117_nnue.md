# 117. NNUE: aramanın içindeki sinir ağı

**Amaç:** Bir sinir ağının saniyede milyonlarca kez nasıl çalıştığını anlamak.

**NNUE** (Efficiently Updatable Neural Network), yaprak konumu puanlayan küçük bir ağdır. Bizim CNN'imiz resme bakar, NNUE zaten bilinen taşlara bakar.

## Yapı

Kurduğumuz Stockfish 19 açılışta ağını şöyle bildiriyor: `(86896, 1024, 32, 32, 1)`.

```text
86.896 seyrek girdi (0/1)     "şah şu karedeyken şu taş şurada" gibi
        │  büyük ama seyrek katman
        ▼
1.024 sayılık birikeç (accumulator)     ← asıl numara burada
        ▼
32 ► 32 ► 1                             → puan
```

## Artımlı güncelleme

İlk katman $a = b + \sum_{i \in \text{etkin}} w_i$ toplamıdır. Sessiz bir hamlede bir özellik söner, bir özellik yanar:

$$ a' = a - w_{\text{eski}} + w_{\text{yeni}} $$

86.896 × 1.024 çarpım yerine birkaç toplama yeter. Bu, Zobrist'teki XOR hilesinin toplama ile yapılmış halidir. Şah kare değiştirdiğinde ise özelliklerin çoğu değişir ve daha pahalı bir yenileme gerekir. Gerçek ağda taş yerlerinden başka tehdit ve piyon ilişkisi özellikleri de vardır.

Ağırlıklar tam sayıdır (*quantization*). İşlemcinin vektör komutları bir seferde onlarcasını işler. Evrensel derleme sizin i5-12450H işlemcinizde `x86-64-avxvnni` kodunu seçti. Bu yüzden NNUE için ekran kartı gerekmez: veriyi GPU'ya taşımak tek bir hesaptan uzun sürerdi.

## Arama ile iş bölümü

| | Yalnız ağ | Yalnız arama | İkisi |
|---|---|---|---|
| Uzun vadeli yapı | Sezer | Göremez | Görür |
| Üç hamlelik taktik | Kaçırabilir | Bulur | Bulur |

Ağ, konumsal bilgiyi tek sayıya sıkıştırır. Arama, ağın kaçırdığı somut taktiği düzeltir.

## Bizim CNN ile karşılaştırma

| | ChessVisionNetV1 | NNUE |
|---|---|---|
| Girdi | Piksel | Taş ve kare özellikleri |
| Katman | Evrişim | Tam bağlı, seyrek |
| Çalıştığı yer | GPU, 64 karelik küme | CPU, tek konum |
| Çıktı | 13 sınıf olasılığı | Tek puan |

Bu fazda **hiçbir ağ eğitilmedi**. NNUE dosyası motorun içindedir.

## Kendinizi sınayın

1. Taş alınan bir hamlede kaç özellik değişir?
2. Neden ilk katmanın girdisi seyrek olmalıdır?

<details><summary>Yanıtlar</summary>

1. En az üç: alan taşın eski yeri söner, yeni yeri yanar, alınan taş söner. 2. Değişen az sayıda özellik varsa toplam ucuza güncellenir. Yoğun girdide her hamlede hepsi değişirdi.
</details>

[Önceki ders](116_bellek_tablosu_ve_zobrist.md) · [Sonraki ders](118_puan_ve_mat.md)
