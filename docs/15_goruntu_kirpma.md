# 15. NumPy ile görüntü kırpma

Bir satranç karesi, tahta matrisinin ardışık satır ve sütunlarından oluşur. NumPy dizisinde erişim sırası [satır, sütun], kutu gösteriminde ise (x, y, genişlik, yükseklik) biçimindedir. Yatay x değerinin ikinci eksene ait olduğuna dikkat edin.

![Ayrı ayrı elde edilen 64 sentetik hücre](images/squares.png)

## Yarı açık dilimler

```python
import numpy as np

image = np.arange(30).reshape(5, 6)
x, y, width, height = 2, 1, 3, 2
part = image[y : y + height, x : x + width]
print(part)
print(np.shares_memory(image, part))
```

Sonuç [[8, 9, 10], [14, 15, 16]] olur. Satır 1 ve 2, sütun 2, 3 ve 4 alınır. Renkli bir görüntüde üçüncü ekseni belirtmediğimizde üç kanalın tamamı korunur.

## Bellek ve kaynak görüntü

Bir NumPy dilimi normalde belleği paylaşır. Kaynak görüntüyü yeniden kullanan bir uygulama bu belleği değiştirdiğinde daha önce kesilen parçalar da değişebilir. `GridExtractor.extract` bu riski azaltmak için tahtayı bir kez kopyalar. Bu kopyayı salt okunur yapar ve 64 dilimi aynı kopyadan oluşturur.

Bir `Square` nesnesini sakladığınızda altındaki tahta belleği de yaşamaya devam eder. Yalnızca tek hücrenin kalmasını veya üzerine çizim yapmayı istiyorsanız `square.image.copy()` kullanın. Geometri önbelleği fotoğrafları tutmaz. Yeni kare geldiğinde aynı konumdaki hücrenin içeriği yeniden alınır.

## Kırpmanın doğruluğu

800 × 800 bir tahtada her hücre 100 × 100 pikseldir. Yatayda 3 piksellik kayma, her hücreye komşusundan 300 piksel katabilir. Sağ ve alt yönlerde üçer piksel kayma olduğunda doğru bölge 97 × 97 = 9409 pikseldir. Bu hata bütün karelere yayılabilir.

**Alıştırma.** Bir hücreyi hem `board_box` ile tahtadan hem `frame_box` ile tam görüntüden kesin. İki sonucu `np.array_equal` ile karşılaştırın. Ardından x ve y'yi değiştirerek ne olduğunu gözlemleyin.

[Sonraki ders — Normalizasyon](16_normalizasyon.md)
