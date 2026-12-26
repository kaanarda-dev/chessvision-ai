# 3. OpenCV temelleri

OpenCV görüntüleri dönüştürmek, boyutlandırmak ve göstermek için kullandığımız kütüphanedir. ChessVision'da temel işlemler `processing/image_converter.py` dosyasında toplanır. Örnekler için kamera veya fiziksel ekran gerekmez.

## Renk sırasını sınamak

```python
import numpy as np
from chessvision.processing.image_converter import (
    bgra_to_bgr,
    bgr_to_rgb,
    bgr_to_gray,
    resize,
    crop,
)

pixels = np.array([[[255, 0, 0, 0], [0, 0, 255, 0]]], dtype=np.uint8)
bgr = bgra_to_bgr(pixels)
print(bgr_to_rgb(bgr).tolist())  # [[[0, 0, 255], [255, 0, 0]]]
print(bgr_to_gray(bgr).tolist())  # [[29, 76]]
```

İlk piksel mavi, ikinci piksel kırmızıdır. RGB'ye geçerken dıştaki iki kanal yer değiştirir. Gri tonlamada ise yaklaşık olarak aşağıdaki ağırlıklı toplam kullanılır.

**Y = 0,114 B + 0,587 G + 0,299 R**

Saf kırmızı için 0,299 × 255 = 76,245 bulunur. Sonuç 8 bitlik görüntüde 76 olur. Aynı parlaklık değerine farklı renk birleşimleri karşılık gelebilir. Gri görüntüden özgün renkleri tek başına geri çıkaramayız.

## Yeniden boyutlandırma ve kırpma

```python
frame = np.zeros((600, 800, 3), dtype=np.uint8)
small = resize(frame, 320, 320, keep_aspect=True)
square = crop(frame, 100, 80, 64, 64)
print(small.shape, square.shape)  # (240, 320, 3) (64, 64, 3)
```

Görüntüyü bir kutuya sığdırırken ölçek katsayısı iki orandan küçük olanıdır. Bu örnekte min(320/800, 320/600) = 0,4. Yükseklik 600 × 0,4 = 240 piksel olur. İki kenarı da 320 piksele zorlamak taşların oranlarını değiştirir. Kırpma işleminde ise belirlenen dikdörtgenin içindeki pikseller kendi çözünürlüklerinde kalır.

## Sinir ağları açısından önemi

Bir ağ eğitimde RGB sırasına alıştıysa BGR girişte kırmızıya ait ağırlıklar mavi kanala uygulanır. Veri şekli doğru olduğunda bu hata bir istisna üretmeden sonuçları bozabilir. Benzer biçimde 0–1 aralığı bekleyen modele 0–255 aralığı vermek etkinleştirme değerlerini değiştirir.

```python
rgb = bgr_to_rgb(bgr)
normalized = rgb.astype(np.float32) / 255.0
chw = normalized.transpose(2, 0, 1)
print(chw.shape)  # (3, 1, 2)
```

Bu örnekte eksenleri HWC'den CHW'ye taşıdık. İlerideki modelin giriş sözleşmesi hangi sıra, ölçek ve normalleştirmenin gerekli olduğunu belirleyecek. Bugünkü yakalama katmanı BGR ve `uint8` kullanır. Eğitim ve çıkarımda aynı dönüşümleri uygulamak için renkli özgün kareyi koruruz.

[Sonraki ders — Ekran yakalama](04_ekran_yakalama.md)
