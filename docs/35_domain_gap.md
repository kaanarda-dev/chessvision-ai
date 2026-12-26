# 35 · Sentetik görüntü ile gerçek ekran arasındaki alan farkı

Modelin eğitimde gördüğü görüntülerin dağılımıyla kullanımdaki görüntülerin dağılımı farklı olabilir. Bu farkı **alan farkı** olarak adlandırırız. Sentetik bir tahta ideal sınırlarla çizilir. Ekran ölçekleme, arayüzün son hamle vurgusu veya yanlış konumlandırılmış bir ızgara gerçek karelerin görünümünü değiştirebilir.

| Gerçek koşul | Faz 5 benzetimi | Sınır |
|---|---|---|
| Seçili kare | Maske dışında hafif renk karışımı | Arayüzün özel ikonları üretilmez |
| Piksel hizası | Küçük kayma ve kırpma | Komşu karenin içeriği geri getirilmez |
| Ölçeklendirme | Küçültme ve yeniden büyütme | Her görüntüleyici aynı süzgeci kullanmaz |
| Sıkıştırma | Bellekte JPEG dönüşümü | Video kodlayıcıları farklı izler bırakabilir |

Pilotun d1 boş karesinin standart görünümünde görüntü bir piksel sola, bir piksel aşağı taşındı. Doygunluk çarpanı yaklaşık 0,909 ve gürültü standart sapması 3,19 idi. Bu örneği `gallery/empty.png` dosyasının ilk satırında karşılaştırabilirsiniz. `gallery/views.json` hangi örneğin hangi parametrelerle çizildiğini saklar.

## Gerçek kullanım nasıl sınanır?

Yalnızca izinli ve konumu bilinen dışa aktarımları kullanın. FEN ve yön bilgilerini elle kontrol edin. Kaynak oyunları ayrı tutun. Gerçek değerlendirme örneklerini rastgele eğitim dönüşümlerine sokmayın. Bütün karelerin doğru olduğu tahta oranı ile sınıf başına sonuçları birlikte raporlayın.

Sentetik bir bozulmaya karşı dayanıklılık ayrıca araştırılacaksa kopyalar üzerinde, adı ve ayarları önceden tanımlanmış ayrı bir deney kurulmalıdır. Bu fazdaki deney yalnızca eğitim örneklerini kullanır.

[Aşırı öğrenme ve genelleme](36_overfitting_ve_generalization.md)
