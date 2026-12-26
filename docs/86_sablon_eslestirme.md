# 86. Şablon eşleştirme

**Amaç:** Sinir ağı kullanmadan sabit bir temayı tanımak ve bu yöntemin sınırını bilmek.

## Fikir

Etiketi bilinen kareler saklanır. Yeni kare hepsiyle karşılaştırılır ve en çok benzeyenin sınıfı seçilir. Eğitim yoktur, karşılaştırma vardır. Her kare 64×64'e getirilir ve küçük kesim hataları için ±1 piksellik dokuz kayma denenir.

## Üç benzerlik ölçüsü

| Ölçü | Tanım | Güçlü yanı | Zayıf yanı |
|---|---|---|---|
| MSE | piksel farklarının karesinin ortalaması | basit, düz karelerde de tanımlı | parlaklık değişiminden etkilenir |
| NCC | ortalaması çıkarılmış, uzunluğu 1 yapılmış iki vektörün iç çarpımı | parlaklık ve kontrast değişimine dayanıklı | düz karede tanımsız |
| Siluet | iki maskenin kesişim / birleşimi ve parlaklık farkı | zemin renginden az etkilenir | iç ayrıntıyı görmez |

## Düz kare sorunu

`NCC = Σ (a − ā)(b − b̄) / (‖a − ā‖ ‖b − b̄‖)`

Boş karede bütün pikseller aynıdır, `a − ā = 0` olur ve payda sıfırlanır. Kural açık yazılmalıdır: iki düz kare eşleşir, düz ile desenli eşleşmez. Bu kural olmadan sonuç sayı değil `NaN` olur.

## Ölçü nasıl seçildi?

Kural eğitimden önce yazıldı: doğrulama makro F1, eşitse eğitim karelerinde **birini dışarıda bırak** doğruluğu, yine eşitse sabit sıra. Birini dışarıda bırak, her şablonu diğerleriyle sınıflandırır, böylece şablon kendini bulamaz.

## Neden güçlü bir rakip?

Tek temada bir taş her karede neredeyse aynı pikseldir. Az sayıda şablon bütün görünümleri kapsar. Tema veya taş çizimi değişince benzerlik çöker, çünkü yöntem "at" kavramını değil yalnızca bu atın piksellerini bilir.

Şablon maliyeti bir olasılık değildir. CNN güveniyle aynı eksende karşılaştırılmaz.

## Sık yapılan hatalar

- Şablonları doğrulama veya test tahtasından almak.
- Konum bilgisini veya FEN'i yönteme sızdırmak.
- Ölçüyü test sonucuna bakarak seçmek.

## Kendinizi sınayın

1. Vurgulanmış boş kare NCC ile neden sorun çıkarır?
2. Birini dışarıda bırak neden eğitim doğruluğundan daha dürüsttür?

<details><summary>Yanıtlar</summary>

1. Renk farklı olsa da kare düzdür, varyansı sıfırdır ve bölme tanımsızdır. 2. Aksi hâlde her şablon kendisiyle eşleşir ve sonuç hep %100 olur.
</details>

[Önceki ders](85_transfer_ogrenme_ve_ince_ayar.md) · [Sonraki ders](87_ozel_ve_genel_model.md)
