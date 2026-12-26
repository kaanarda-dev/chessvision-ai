# 17. Tensör boyutları ve toplu işleme

Makine öğrenmesinde farklı sayılarda eksene sahip sayısal dizilere tensör denir. Bir hücrenin ortalama gri değeri skalerdir. BGR renk ortalaması üç bileşenli vektördür. Gri görüntü iki eksenli, renkli görüntü üç eksenli bir dizidir. Birden çok görüntüyü birlikte işlerken bir örnek ekseni daha ekleriz.

![Hücrenin renk kanallarının ayrı düzlemlere ayrılması](images/layouts.png)

| Simge | Anlamı | Varsayılan değer |
|---|---|---:|
| N | Birlikte işlenen görüntü sayısı | 64 |
| H | Yükseklik | 64 |
| W | Genişlik | 64 |
| C | Kanal sayısı | 3 |

## HWC ve CHW

HWC düzeninde bir pikselin kırmızı değeri `rgb[y, x, 0]` ile, CHW düzeninde `rgb[0, y, x]` ile okunur. Aynı veriyi farklı eksen sıralarıyla ifade ederiz. `transpose` eksen sırasını değiştirir. Yalnızca `reshape` kullanmak, aynı pikselin kanal değerlerini yanlış konumlara taşıyabilir.

```python
import numpy as np
from chessvision.detection.synthetic import Scene, render_scene
from chessvision.grid import GridConfig, GridExtractor
from chessvision.grid.square_processor import batch

scene = Scene(size=497)
grid = GridExtractor(GridConfig(size=48)).extract(render_scene(scene), scene.box)
nhwc = batch(grid)
nchw = batch(grid, layout="CHW")
print(nhwc.shape, nchw.shape)
print(np.array_equal(nhwc[3, 8, 5, :], nchw[3, :, 8, 5]))
```

Örnekte boyutlar (64, 48, 48, 3) ve (64, 3, 48, 48) olur. Son kontrol `True` döndürür. İlk 64 sayısı kare adedidir. Ayarlarda boyutu 64 seçtiğimizde (64, 64, 64, 3) şeklindeki üç 64 farklı kavramları anlatır.

## Bellek maliyeti

64 × 64 × 64 × 3 = 786.432 kanal değeri bulunur. `uint8` ile 768 KiB, `float32` ile 3 MiB gerekir. Kenarı 128 piksele yükseltmek toplam piksel sayısını dört katına çıkarır. `batch` çıktıyı tek seferde ayırır ve görsel sırayla doldurur. Siyah altta seçildiğinde sıra korunur, cebirsel adlar değişir.

Gri toplu çıktı varsayılan düzende (N, H, W), kanalın önde istendiği düzende (N, 1, H, W) biçimindedir.

[Sonraki ders — Veri ön işleme](18_veri_on_isleme.md)
