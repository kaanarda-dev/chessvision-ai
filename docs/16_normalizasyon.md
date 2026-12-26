# 16. Renk sırası ve normalizasyon

Bir piksel hem sayısal değeri hem kanal sırasıyla anlam kazanır. BGR biçimindeki (0, 128, 255) değeri RGB biçimine çevrilince (255, 128, 0) olur. Değişen, bellekte hangi kanalın önce geldiğidir. Görüntüyü doğru kanallarla gösterdiğimizde renk aynı kalır.

![Bir sentetik karede BGR, standart RGB, gri görüntü ve ayrı renk kanalları](images/layouts.png)

## uint8 ve float32

`uint8` bir kanal için 1 bayt yer ayırır. 0–255 aralığında tam sayı tutar. `float32` ise 4 bayt kullanır ve kesirli değerleri sınırlı hassasiyetle temsil eder. Ağ girdileri için basit bir ölçekleme yöntemi her kanalı 255'e bölmektir.

**z = float32(p) / 255**

| Başlangıç | Ölçeklenmiş |
|---:|---:|
| 0 | 0,0000 |
| 64 | 0,2510 |
| 128 | 0,5020 |
| 255 | 1,0000 |

```python
import numpy as np
from chessvision.grid.square_processor import process

pixel = np.array([[[0, 128, 255]]], dtype=np.uint8)
rgb = process(pixel, mode="normalized", resize=False)
print(rgb[0, 0], rgb.dtype)
print(pixel[0, 0], pixel.dtype)
```

İlk satır yaklaşık [1, 0,502, 0] değerini verir. Kaynak dizi değişmeden kalır. Tam sayı bölmesi kullansaydık 128 // 255 = 0 olur ve ara tonları kaybederdik.

## PNG dosyası ile tensörün ilişkisi

`normalized/` klasöründeki dosyalar boyutları standartlaştırılmış, renkli 8 bit PNG görüntüleridir. Kayıpsız PNG, standartlaştırmadan sonra elde edilen pikselleri korur. Yeniden boyutlandırmada kaybolan ayrıntıları geri getirmez. Eğitim için kullanılabilecek RGB float32 dizisi, gerek duyulduğunda bellekte üretilir. `Square.normalized` bu sonucu ilk erişimde hesaplar.

[0, 1] ölçeklemesi yalnızca bir seçenektir. Gelecekteki model kanal ortalamaları ve standart sapmalarla farklı bir dönüşüm gerektirebilir. Ön işleme ayarlarının kayıtlarda tutulmasının nedenlerinden biri budur.

[Sonraki ders — Tensör boyutları](17_tensor_boyutlari.md)
