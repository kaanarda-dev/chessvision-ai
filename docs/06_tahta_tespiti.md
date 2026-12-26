# 6. Görüntüde satranç tahtasını bulmak

Bir oyun penceresinde saat, hamle listesi, sohbet alanı ve tahta aynı görüntüdedir. Görüntü 960 × 540 pikselken tahta yalnızca 432 × 432 piksel kaplayabilir. Amacımız tahtanın sol üst köşesini, genişliğini ve yüksekliğini bulmaktır. Bu probleme **nesne konumlandırma** denir.

![Sentetik panel ve taşların arasındaki tahta](images/detection.png)

Mavi çizgi üreticinin verdiği gerçek sınırı, yeşil çizgi algoritmanın tahminini gösterir. Yakın tahminlerde çizgiler üst üste gelir. Bu örnekte kare genişliği 432 / 8 = 54 pikseldir.

## Bir tahtayı ele veren ipuçları

Kare biçimi ilk ipucudur. Aynı biçimi bir profil resmi de taşıyabilir. İkinci ipucu, her eksende yaklaşık eşit aralıklı yedi iç sınır bulunmasıdır. Son olarak yan yana gelen hücrelerin arka planları farklı, çapraz komşuların arka planları benzer olmalıdır.

`BoardDetector.detect` önce olası kutuları üretir. Ardından bu kutularda renk düzenini, çizgi konumlarını ve dış sınırları ölçer. Yeterli kanıt yoksa boş sonuç döndürür.

```python
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.synthetic import Scene, render_scene

scene = Scene(canvas=(960, 540), position=(48, 54), size=432)
result = BoardDetector().detect(render_scene(scene))
print(result.bounding_box)
print(result.corners)
```

Beklenen kutu (48, 54, 432, 432) olur. Sağ alt dış sınır (480, 486), son piksel ise (479, 485) konumundadır. Bu ayrım NumPy dilimlerinin bitiş indeksini dışarıda bırakmasıyla uyumludur.

## Üç farklı koordinat sistemi

Yakalanan bölge masaüstünde (−1200, 100) konumunda başlıyorsa tahtanın sol üst köşesi masaüstünde (−1152, 154) olur. Önizleme yarı boyuta küçültülürse aynı köşe önizlemede (24, 27) olur. `models.translate` ötelemeyi, `models.scale_box` ölçek değişimini hesaplar. Masaüstü ofsetini önizlemeye eklemek kutuyu yanlış yere taşır.

## Klasik görüntü işleme ve öğrenme

Burada mühendis hangi özelliklerin ölçüleceğini ve bunların nasıl birleştirileceğini tanımlar. Bir sinir ağı yaklaşımında ise eğitim görüntüleri ve hedef etiketler kullanılarak parametreler bir kayıp fonksiyonunu küçültecek biçimde ayarlanır. Tahta geometrisini bildiğimiz için açık kurallarla başlayabiliyoruz. Eğik kamera görüntülerinde paralel çizgiler birbirine yaklaşabilir ve bu varsayım bozulur.

**Alıştırma.** Örnek tahtayı (0, 0) konumuna taşıyın. Hangi köşelerin değiştiğini, kare boyutunun neden sabit kaldığını inceleyin.

[Sonraki ders — Kenar tespiti](07_kenar_tespiti.md)
