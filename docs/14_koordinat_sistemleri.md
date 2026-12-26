# 14. Koordinat sistemleri ve tahta yönü

Bir piksel farklı başlangıç noktalarına göre farklı sayılarla ifade edilir. Her dönüşümde iki soruyu yanıtlamak gerekir. Başlangıç noktası nerede? Bir birim hangi görüntüde kaç piksel?

![Soldan üçüncü hücresi seçili sentetik tahta](images/grid.png)

## Bir noktanın yolculuğu

Örnek olarak c8 hücresinin sol üst dış köşesini izleyelim. Tüm çiftler (x, y) sırasındadır.

| Sistem | Hesap | Sonuç |
|---|---|---|
| Tahtaya göre | İki sütun sağa, sıfır satır aşağı | (144, 0) |
| Özgün görüntü | Tahta başlangıcı (152, 22) eklenir | (296, 22) |
| Yakalama bölgesi | Alt görüntünün başlangıcı (20, 10) eklenir | (316, 32) |
| Fiziksel ekran | Bölgenin masaüstü başlangıcı (−1600, 100) eklenir | (−1284, 132) |
| Yarı boyutlu önizleme | Özgün görüntüdeki nokta 0,5 ile çarpılır | (148, 11) |

Vision Monitor'da normalde özgün görüntü yakalama bölgesinin tamamıdır. Bu durumda alt görüntü başlangıcı (0, 0) olur. Soldaki monitörde negatif x değeri geçerli olabilir.

`CoordinateMapper` dönüşümlerin tersini de sağlar. Ters ötelemede eklenen değeri çıkarırız. Ters ölçeklemede ölçek katsayısına böleriz. Kesirli değerler çizime kadar saklanır. Gerçekte küçültülmüş bir önizlemede birden çok kaynak piksel aynı ekran pikseline denk gelebilir. Fare seçimi çizimde kullanılan yuvarlanmış sınırlarla yapılır.

## Satır, sütun ve cebirsel ad

Görsel sıra daima sol üstte sıfırdan başlar. Görsel indis = 8 × satır + sütun. Örneğin satır 3, sütun 4 için indis 28 olur.

| Görsel konum | Beyaz altta | Siyah altta |
|---|---|---|
| Sol üst | a8 | h1 |
| Sağ üst | h8 | a1 |
| Sol alt | a1 | h8 |
| Sağ alt | h1 | a8 |

Beyaz alttayken sütun 0–7 sırasıyla a–h, satır 0–7 ise 8–1 ile eşleşir. Siyah alttayken her iki indise 7 − indis dönüşümü uygulanır. Bu dönüşümün iki kez uygulanması ilk değeri verir.

```python
from chessvision.grid import Orientation
from chessvision.grid.coordinate_mapper import algebraic, indices

for side in Orientation:
    name = algebraic(3, 4, side)
    print(side.name, name, indices(name, side))
```

Sonuçlar beyaz altta e5, siyah altta d4 olur. O tuşu adlandırmayı günceller. Görüntü döndürülmez. Yön seçimini kullanıcı yapar.

[Sonraki ders — Görüntü kırpma](15_goruntu_kirpma.md)
