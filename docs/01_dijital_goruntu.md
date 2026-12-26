# 1. Dijital görüntü ve piksel

Bir satranç tahtasını fotoğrafladığımızda merceğe sürekli bir ışık dağılımı ulaşır. Bu dağılımı belirli konumlarda örnekleyip ölçümleri sonlu sayıda seviyeye yuvarlayabiliriz. İlk işleme **örnekleme**, ikincisine **nicemleme** denir. Ekran yakalarken ise görüntü zaten sayısal biçimdedir. Programımız işletim sisteminden bu değerleri okur.

## Piksel, çözünürlük ve bit derinliği

Bir **piksel**, görüntü ızgarasındaki tek bir konumun değeridir. Gri görüntüde bu konum için bir sayı, renkli görüntüde ise genellikle üç sayı saklanır. Bir satranç karesi çok sayıda pikselden oluşabilir. Örneğin 800 × 800 piksellik, kenar boşluğu olmayan bir tahtada her kare 100 × 100 piksel kaplar.

Çözünürlük yazılırken önce genişlik, sonra yükseklik belirtilir. 1920 × 1080 çözünürlükte 2.073.600 piksel bulunur. Sol üst pikselin koordinatı (0, 0), sağ alt pikselinki (1919, 1079) olur.

**Bit derinliği** bir değeri kaç bitle temsil ettiğimizi anlatır. Kanal başına 8 bit için 2⁸ = 256 seviye vardır. NumPy'daki `uint8` işaretsiz bir tam sayı türüdür ve 0 ile 255 arasındaki değerleri tutar. Üç adet 8 bitlik kanala sahip bir piksel toplam 24 bit, yani 3 bayt yer kaplar.

| Biçim | Aynı kırmızı pikselin değerleri | Piksel başına bayt |
|---|---|---|
| RGB | (255, 0, 0) | 3 |
| BGR | (0, 0, 255) | 3 |
| BGRA | (0, 0, 255, 255) | 4 |
| Gri tonlama | Yaklaşık 76 | 1 |

R kırmızı, G yeşil, B mavidir. A genellikle saydamlık için kullanılır. Ekran tamponunda bu alan dolgu verisi de olabilir. ChessVision bu dördüncü kanalı atar. Gri tonlamada 0 siyahı, 255 beyazı gösterir.

## Deney

```python
import numpy as np
from chessvision.processing.image_converter import metadata

image = np.zeros((2, 3, 3), dtype=np.uint8)
image[0, 2] = [0, 0, 255]
print(metadata(image))
```

İlk satırın sağındaki piksel kırmızı oldu. Görüntüde 2 × 3 × 3 = 18 bayt veri var. En küçük değer 0, en büyük değer 255. Bunlar tek tek kanal değerlerinin uçlarıdır.

**Alıştırma.** 1920 × 1080 çözünürlüklü BGR kare kaç bayt tutar? Sonucu 1024² ile bölerseniz yaklaşık 5,93 MiB elde edersiniz. PNG dosyasının boyutu ise görüntünün içeriğine ve sıkıştırmaya bağlıdır.

[Sonraki ders — NumPy ve matrisler](02_numpy_ve_matrisler.md)
