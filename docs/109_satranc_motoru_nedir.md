# 109. Satranç motoru nedir?

**Amaç:** Motor ile taş tanıyan ağımızın farklı sorulara yanıt verdiğini görmek.

## İki ayrı soru

| | Taş tanıyan CNN (Faz 6–9) | Satranç motoru (Faz 11) |
|---|---|---|
| Soru | Bu karede hangi taş var? | Bu konumda hangi hamle iyi? |
| Girdi | 64×64 piksel | Tam FEN ve oynanan hamleler |
| Yöntem | Tek ileri geçiş | Milyonlarca konumda arama ve puanlama |
| Çıktı | 13 sınıf | Hamle, puan, devam yolu |
| Aynı girdiye aynı yanıt | Evet | Süre sınırlı ve çok iş parçacıklı aramada garanti değil |
| Daha çok süre | İşe yaramaz | Yanıtı iyileştirir |

CNN **algılar**, motor **düşünür**. Motor resim görmez. CNN de bir hamlenin iyi olup olmadığını bilmez.

## Bir motorun iki parçası

```text
          ┌──────────── arama ────────────┐
konum ──► │ hamleleri dene, dalları ele   │ ──► en iyi hamle + puan
          │        ▲              │       │
          │        └─ değerlendirme ◄─────│  "bu yaprak kimin için iyi?"
          └───────────────────────────────┘
```

Arama geleceğe bakar, değerlendirme durulan yeri puanlar. Stockfish'te değerlendirmeyi küçük bir sinir ağı yapar ([117. ders](117_nnue.md)). Yani motor da "yapay zekâ mı, klasik algoritma mı?" sorusuna "ikisi birden" yanıtını verir.

## Projedeki yeri

```text
piksel ► CNN ► onaylı tahta ► kurallar (Faz 10) ► tam FEN ► motor ► analiz sayfası
```

Motora hiçbir zaman ham CNN tahmini gitmez. Yalnızca Faz 10'un doğruladığı oyun gider. Kural [position.py](../src/chessvision/engine/position.py) dosyasındadır: tahta kararsızsa, kaybolduysa veya FEN'de bilinmeyen alan varsa analiz başlamaz.

Neden bu kadar katı? Tek yanlış okunan kare, örneğin vezir yerine fil, motorun puanını tamamen değiştirir. Motor yanlış girdiye de kendinden emin yanıt verir.

## Dürüst kullanım

Motor insandan çok güçlüdür. Süren bir oyunda kullanmak hiledir. Bu projede motor analiz tahtaları, çalışma ve bitmiş oyunlar içindir. Analiz elle başlar.

## Kendinizi sınayın

1. Aynı FEN iki kez analiz edildi ve puan +0,33 ile +0,36 çıktı. Bu bir hata mı?
2. CNN bir atı fil okudu. Motor bunu fark edebilir mi?

<details><summary>Yanıtlar</summary>

1. Hayır. Süre sınırında ulaşılan nokta ve iş parçacıklarının sırası değişir. 2. Hayır. Fark etmesi gereken yer motordan önceki kurallardır.
</details>

[Önceki ders](108_hata_kurtarma_ve_stres_testi.md) · [Sonraki ders](110_uci_protokolu.md)
