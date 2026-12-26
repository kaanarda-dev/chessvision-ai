# 25 · Veri sızıntısı

**Veri sızıntısı**, modelin değerlendirme sırasında erişememesi gereken bilgiden yararlanmasıdır. Örneğin aynı oyunun taşlarını rastgele klasörlere dağıtırsak eğitim ve test görüntülerinde aynı zemin, ölçek ve taş yerleşimi tekrarlanabilir. Modelin yeni bir oyuna genelleme yeteneğini olduğundan yüksek ölçebiliriz.

## Üç farklı eşleşme

1. **Kaynak eşleşmesi.** Aynı oyun veya tahta farklı bölümlere gidemez. Örneğin `Nf3 Nf6 Nc3 Nc6` ile `Nc3 Nc6 Nf3 Nf6` aynı dizilime ulaşır. Hamle geçmişleri farklı olsa da FEN'in ilk alanı aynıdır. Bu duruma transpozisyon denir. Üretici dizilimi tek kez kullanır.
2. **Tam görüntü eşleşmesi.** PNG'lerin dosya adları ve sıkıştırmaları farklı olabilir. Çözülmüş RGB verisinin SHA-256 özeti karşılaştırılır. Aynı görüntünün ikinci kopyası alınmaz.
3. **Yakın benzerlik.** Aynı sınıftaki görüntüler 9 × 8 boyutuna küçültülür. Komşu parlaklık karşılaştırmalarından 64 bit oluşturulur. En fazla iki bit farklıysa ve küçük görüntülerdeki ortalama mutlak RGB farkı en fazla 6 ise çift incelemeye alınır.

Son ölçüt bir kestirimdir. İki ayrı boş karede yalnızca kenardaki küçük bir koordinat farklı olabilir. Pilotun 305 aday çiftinden 214'ü boş karelerdir. Bir çiftin listede bulunması aynı kaynaktan geldiğinin kanıtı değildir. Tersine, tüm benzer görüntülerin bulunması da garanti edilmez.

## Kontrol listesi

- Bölümü hücreleri seçmeden önce belirleyin. Gelecekte bir örnekten türetilen tüm görüntüler kaynağının bölümünde kalmalıdır.
- Ortalama ve standart sapmayı yalnızca eğitimden hesaplayın.
- Aynı deneye farklı sürümleri eklemeden önce kaynak ve görüntü çakışmalarını yeniden denetleyin. Smoke ile pilot aynı başlangıç dizilimini kullanabilir.
- `reports/leakage_report.json` içindeki `cross_split` değerlerini kontrol edin. İnceleyicide D ile benzer çiftleri açın.

[Sonraki ders · Veri kalitesi](26_veri_kalitesi.md)
