# 2. NumPy, matrisler ve tensörler

Bir **matris**, satır ve sütunlarla düzenlenmiş sayı tablosudur. Küçük bir gri görüntüyü aşağıdaki 2 × 3 matrisle temsil edelim.

```text
A = [  0   64  128 ]
    [ 32  192  255 ]
```

Programlamada indisleri sıfırdan başlatırsak A[1, 2] = 255 olur. Bu değer ekranda x = 2, y = 1 konumundadır. İlk indisin satır olması önemlidir.

## Bir görüntü neden üç boyutlu olabilir?

NumPy'ın `ndarray` türü aynı veri türünde elemanlar saklayan çok boyutlu bir dizidir. Makine öğrenmesinde bu tür çok boyutlu sayısal yapılara **tensör** denir. Bir skalerin sıfır, bir vektörün bir, bir matrisin iki ekseni vardır.

BGR görüntünün her konumunda üç değer bulunur. Bu yüzden `frame[y, x, c]` ifadesindeki üçüncü indis kanalı seçer. Üçüncü eksen sahnedeki fiziksel derinliği göstermez.

| Örnek | Boyutlar | Anlam |
|---|---|---|
| Gri kare | (480, 640) | Yükseklik, genişlik |
| BGR kare | (480, 640, 3) | Yükseklik, genişlik, kanal (HWC) |
| 16 renkli örnek | (16, 480, 640, 3) | Örnek, yükseklik, genişlik, kanal (NHWC) |

## Görünüm ve bağımsız kopya

```python
import numpy as np
from chessvision.processing.image_converter import crop

a = np.array([[0, 64, 128], [32, 192, 255]], dtype=np.uint8)
view = a[:, 1:3]
part = crop(a, 1, 0, 2, 2)
print(np.shares_memory(a, view))  # True
print(np.shares_memory(a, part))  # False
part[0, 0] = 200
print(a[0, 1])  # 64
```

Dilimde başlangıç indisi kapsanır, bitiş indisi dışarıda kalır. NumPy dilimi belleği asıl diziyle paylaşır. Bu nedenle bir görünüme yazmak kaynak görüntüyü de değiştirebilir. Projedeki `crop` ve önizleme işlemleri bağımsız sonuçlar verir.

## Hesap yaparken veri türü

İki adet 200 değerini toplarsanız matematiksel sonuç 400 olur. Sekiz bitlik işaretsiz bir dizide bu sonuç 256'ya göre kalan olan 144'e dönebilir. Parlaklık hesabı yapmadan önce daha geniş bir türe dönüştürün.

```python
brighter = np.clip(a.astype(np.int16) + 50, 0, 255).astype(np.uint8)
print(brighter[1, 2])  # 255
```

**Alıştırma.** 640 × 480 piksellik bir BGR karede yalnızca kırmızı kanalı seçmek için `frame[:, :, 2]` yazın. Sonucun şekli (480, 640) olur. Bu kanalın tek başına gri tonlamayla aynı bilgiyi taşıyıp taşımadığını sonraki derste inceleyin.

[Sonraki ders — OpenCV temelleri](03_opencv_temelleri.md)
