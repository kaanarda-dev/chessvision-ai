# 85. Transfer öğrenme, ince ayar ve sıfırdan eğitim

**Amaç:** Aynı ağın iki farklı başlangıçtan nasıl eğitildiğini ve karşılaştırmanın neden ancak eşit koşulda anlamlı olduğunu görmek.

## Üç terim

- **Sıfırdan eğitim:** Ağırlıklar rastgele başlar. Ağ kenar bulmayı da taşları ayırmayı da bu veriden öğrenir.
- **Transfer öğrenme:** Bir görevde öğrenilen ağırlıkları başka bir görevde kullanmaktır.
- **İnce ayar:** Transferin bir türüdür. Hazır ağırlıklarla başlanır ve ağ yeni veriyle, küçük adımlarla eğitilmeye devam eder.

Bu projede kaynak, 4.550 çizilmiş kareyle eğitilen Model C'dir. Hedef, tek temanın 93 farklı karesidir. Sınıflar aynı olduğundan son katman da korunur.

## Neden küçük öğrenme oranı?

Güncelleme `w ← w − η · g` biçimindedir. Rastgele ağırlıklarda kaybedilecek bilgi yoktur, `η = 0,001` kullanılır. Hazır ağırlıklarda büyük adım, öğrenilmiş filtreleri ilk epoch'larda bozabilir. İnce ayarda bu yüzden `η = 0,0001` seçildi. İki oran da kosinüs eğrisiyle başlangıcın %1'ine iner:

`η(t) = η_son + (η_0 − η_son) · (1 + cos(π t / T)) / 2`

## Normalizasyon neden farklı?

Ağın ilk katmanı ve BatchNorm istatistikleri, eğitimde gördüğü ölçeğe göre oluşur. İnce ayarda girdi Model C'nin ortalama ve sapmasıyla ölçeklenir. Başka bir ölçek, aynı pikselleri ağ için kaymış girdilere çevirir. Sıfırdan eğitimde böyle bir geçmiş yoktur, özelleşmiş verinin kendi istatistikleri kullanılır.

## Taşınmayanlar

Optimizer ve öğrenme oranı planı yeniden kurulur. AdamW'nin birikmiş ortalamaları eski verinin gradyanlarına aittir, yeni eğitime taşınırsa ilk adımları yanlış yöne iter. Kaynak dosya yalnızca okunur, eğitimden önce bayt düzeyinde SHA-256 ile denetlenir.

## Eşit koşul

Aynı tohumda iki strateji aynı kareleri aynı sırada ve aynı artırmayla görür. Farklılaşan üç şey vardır: başlangıç ağırlıkları, öğrenme oranı ve normalizasyon. Bu yüzden sonuç "hazır ağırlık etkisi" değil, **bu üçünün birlikte etkisidir**.

## Sık yapılan hatalar

- İnce ayarda eski optimizer durumunu sürdürmek.
- Kaynak checkpoint'in üzerine yazmak.
- Hazır ağırlığın her zaman daha iyi olduğunu varsaymak. Hedef görev çok kolaysa iki yol da tavana ulaşır.

## Kendinizi sınayın

1. İnce ayarda normalizasyon neden Model C'den alınır?
2. Üç tohumlu ince ayar koşularında başlangıç ağırlıkları neden aynıdır, o zaman tohum neyi değiştirir?

<details><summary>Yanıtlar</summary>

1. Ağırlıklar ve BatchNorm o ölçekteki girdilere göre oluştu. 2. Hepsi Model C'den başlar. Tohum kare sırasını, artırmayı ve dropout'u değiştirir.
</details>

[Önceki ders](84_konum_duzeyinde_bolme.md) · [Sonraki ders](86_sablon_eslestirme.md)
