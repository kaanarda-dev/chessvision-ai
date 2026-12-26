# 13. Tahtadan 64 kare çıkarmak

Tahta tespitinin çıktısı dört sayıdır. Örneğin (152, 22, 577, 577) kutusu görüntüde soldan 152, üstten 22 piksel sonra başlayan 577 × 577 piksellik bir tahtayı gösterir. Tahtayı 64 görüntüye ayırmak için her eksende dokuz sınıra ihtiyacımız var.

![577 piksellik sentetik tahta, ızgara ve seçili c8 karesi](images/grid.png)

## Tam sayı bölmesinin sorunu

803 piksel genişliğinde bir tahtayı düşünelim. 803 // 8 = 100 olur. Her sütunu 100 piksel alırsak yalnızca 800 piksel kullanırız. Son üç sütun pikseli kaybolur. Kalan üç pikseli tek bir hücreye eklersek bu kez 100 ve 103 piksel genişliğinde komşu hücreler oluşur.

`grid/grid_extractor.py` her sınırı doğrudan başlangıç noktasına göre hesaplar.

**xᵢ = round(i × genişlik / 8), yᵢ = round(i × yükseklik / 8), i = 0,…,8**

803 piksel için sınırlar [0, 100, 201, 301, 402, 502, 602, 703, 803] olur. Komşu değerlerin farkları [100, 101, 100, 101, 100, 100, 101, 100] dizisini verir. Toplam tam olarak 803'tür. Yarım piksel durumunda Python en yakın çift tam sayıyı seçer. Örneğin 401,5 değeri 402 olur.

## Neden boşluk kalmaz?

Birinci aralık [0, 100), ikinci aralık [100, 201) biçimindedir. Sağ uç ilk aralığın dışındadır ve ikinci aralığın başlangıcıdır. Böylece 100 numaralı pikseli yalnızca ikinci aralık içerir. Aynı kural dikey eksende de geçerlidir. İki eksendeki sekizer aralığın tüm birleşimleri 8 × 8 = 64 dikdörtgen üretir. En küçük geçerli boyut, iç pay sıfırken 8 × 8 pikseldir.

```python
from chessvision.detection.synthetic import Scene, render_scene
from chessvision.grid import GridExtractor
from chessvision.grid.grid_validator import validate_grid

scene = Scene(size=497)
grid = GridExtractor().extract(render_scene(scene), scene.box)
validate_grid(grid)
print(len(grid.squares), grid.geometry.xs)
```

`validate_grid` kutuları, indisleri ve kare adlarını denetler. Ardından özgün parçaları yeniden birleştirip görüntüyü piksel piksel karşılaştırır. Bütünlüğün doğrulanması, tespit kutusunun gerçek tahtayla hizasını tek başına kanıtlamaz. Yanlış konumdan alınmış bir görüntü de kusursuz biçimde bölünebilir.

**Alıştırma.** 641 × 637 piksel için yatay ve dikey genişlikleri ayrı ayrı hesaplayın. Her iki yönde de en büyük fark neden bir pikseldir?

[Sonraki ders — Koordinat sistemleri](14_koordinat_sistemleri.md)
