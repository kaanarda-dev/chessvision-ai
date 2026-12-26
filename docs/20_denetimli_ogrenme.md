# 20 · Denetimli öğrenme

**Denetimli öğrenmede** her girdinin beklenen çıktısı bilinir. Örnek çiftlerini D = {(xᵢ, yᵢ)} şeklinde gösterebiliriz. ChessVision için xᵢ bir karenin RGB pikselleri, yᵢ ise 0 ile 12 arasındaki sınıf etiketidir. Etiket taşın rengini ve türünü birlikte taşır.

| Örnek | Girdi | Bilinen etiket |
|---|---|---|
| Başlangıç e2 | Beyaz piyon | 1 |
| Başlangıç e4 | Yalnızca zemin | 0 |
| Başlangıç d8 | Siyah vezir | 11 |

## Neden eğitim verisi gerekir?

Modelin hangi görüntü örüntüsünün hangi çıktıya karşılık geldiğini öğrenebilmesi için örnekler gerekir. Gelecekte eğitim sırasında modelin verdiği olasılıklarla doğru etiket karşılaştırılacak. Örneğin çapraz entropide tek örneğin kaybı L = −ln p(y|x) olur. Gerçek sınıfa 0,8 olasılık veren tahminin kaybı yaklaşık 0,223, 0,1 verenin kaybı 2,303'tür. İkinci tahmin daha büyük bir hata sinyali üretir. Bu bir hesap örneğidir. Faz 4'te model eğitilmez.

## Girdi ile kayıt bilgilerini ayırın

Manifestteki FEN, sınıf adı ve dosya yolu denetim içindir. Bunları özellik olarak kullanmak cevabı modele verebilir. Kare sınıflandırıcısının girdisi yalnızca karenin görüntüsü olmalıdır.

Diskte 8 bitlik tam sayılar saklanır. Yüklerken örneğin 128 değeri float32 ile 128 / 255 ≈ 0,502 olur. İsteğe bağlı kanal standardizasyonu z = (x − μ) / σ formülünü kullanır. Pilotun eğitim bölümünde kırmızı kanalın ortalaması 0,585573 ve standart sapması 0,310810 olduğundan bu örnekte z ≈ −0,269 olur. Doğrulama ve testte aynı eğitim istatistiklerini kullanın.

[Sonraki ders · Veri kümesi oluşturma](21_veri_kumesi_olusturma.md)
