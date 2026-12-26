# 19 · Makine öğrenmesine giriş

Bir siyah atı tanıyan bir program yazdığınızı düşünün. Taşın koyu olması yeterli mi? Koyu bir tahta karesi veya siyah bir fil de aynı koşulu sağlayabilir. Atın boynu, yüzü, tabanı ve çevresi birlikte daha fazla bilgi taşır. Taş stilini değiştirdiğimizde bu ipuçlarının bir kısmı da değişir.

![Aynı dizilim için beş taş tasarımı](images/tas_stilleri.png)

**Makine öğrenmesi**, bir görevin başarısını örneklerden yararlanarak iyileştiren yöntemleri inceler. Buradaki görev, bir karenin hangi sınıfa ait olduğunu bulmaktır. Çıktı sonlu bir seçenek kümesinden seçildiği için bu bir **sınıflandırma** problemidir. Sayısal sınıf kimliklerinde büyüklük ilişkisi aranmaz. 12 numaralı siyah şah, 6 numaralı beyaz şahın iki katı değildir.

## Pikselden karara

Girdi 64 × 64 × 3 biçimli bir RGB dizisidir. Toplam 12.288 kanal değeri vardır. Her biri bir girdi özelliği sayılabilir. Daha karmaşık özelliklere bir kenarın yönü veya iki koyu bölgenin birbirine göre konumu örnek verilebilir.

Bir modelin 13 olasılık ürettiğini düşünelim. En yüksek değer 0,62 ile 8. sınıftaysa tahmin siyah attır. Tek bir olasılık, modelin bütün veri kümesindeki başarı oranını vermez.

## Neyi genellemek istiyoruz?

Üstte her satırda aynı sekiz taş vardır. Bir model yalnızca yeşil zeminde kale görürse yeşili kalenin ipucu sanabilir. Bu yüzden üretici temayı taş sınıfından bağımsız seçer. Pilot kümede her sınıf on temada da temsil edilir. Gerçek bir arayüzdeki yeni simgelerle başarı ayrıca ölçülmelidir.

**Alıştırma.** Aynı taşı iki satırda karşılaştırın. Zemine ve şekle ait üç ayırt edici özellik yazın. Bu özelliklerin siyah taşlarda geçerli olup olmayacağını düşünün.

[Sonraki ders · Denetimli öğrenme](20_denetimli_ogrenme.md)
