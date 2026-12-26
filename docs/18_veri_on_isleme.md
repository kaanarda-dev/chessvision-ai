# 18. Görüntü ön işleme ve veri kalitesi

Bir öğrenme algoritmasına birbirinden bağımsız görüntüler verebiliriz. Bunları tek bir yoğun toplu diziye yerleştirmek istediğimizde örneklerin eksen boyutları uyuşmalıdır. Örneğin 803 piksel genişliğindeki bir tahtadan 100 ve 101 piksel genişlikte hücreler gelir. Her hücreyi 64 × 64 yapmak aynı toplu dizi içinde işlenmelerini sağlar. Bazı CNN mimarileri farklı giriş boyutlarını desteklese de sabit boyut, toplu işlemeyi ve tekrar üretilebilirliği kolaylaştırır.

![Özgün hücre ile 64 piksele ölçeklenmiş renkli ve gri görünümler](images/inspector.png)

## Ara değerleme

Yeni pikselin değeri komşu piksellerin katkısıyla hesaplanır. Doğrusal ara değerlemede 20 ve 100 arasındaki yolun dörtte birindeki değer 0,75 × 20 + 0,25 × 100 = 40 olur. İki boyutlu doğrusal ara değerleme bu fikri iki eksene uygular.

`square_processor.process` iki kenarı da küçültürken OpenCV'nin alan temelli `INTER_AREA` yöntemini seçer. Bu yöntem kaynak piksellerin katkısını alanlarına göre birleştirir. Büyütme ve diğer ölçeklerde `INTER_LINEAR` kullanılır. Büyütme, görüntüde bulunmayan ayrıntıyı geri getiremez. İnceleme penceresindeki büyütmede ise piksel sınırlarını göstermek için en yakın komşu yöntemi kullanılır.

## İç pay ve taş silueti

`inner_margin=2` her kenardan iki kaynak piksel çıkarır. 64 × 64 bir hücrede geriye 60 × 60 piksel kalır. Taşın tabanı kenara yaklaşıyorsa bu kırpma bilgi kaybettirir. Varsayılan pay sıfırdır. İç pay yalnızca işlenmiş kopyaya uygulanır.

```python
from chessvision.detection.synthetic import Scene, render_scene
from chessvision.grid import GridConfig, GridExtractor
from chessvision.grid.square_processor import process

scene = Scene(size=512, pieces=24)
grid = GridExtractor().extract(render_scene(scene), scene.box)
cell = grid.squares[0]
inner = process(cell.image, GridConfig(inner_margin=2), mode="bgr", resize=False)
print(cell.image.shape, inner.shape)
```

## Hizalama hatası nasıl büyür?

Gerçek hücre genişliği s, yatay ve dikey kayma d ise eşit boyutlu iki kutunun kesişimi (s − d)² olur. Birleşim 2s² − (s − d)² olur. Aşağıdaki değerler iki ekseni aynı miktarda kaydıran deneyin ortalama hücre IoU sonuçlarıdır.

| Tahta | 1 px | 2 px | 3 px | 5 px |
|---|---:|---:|---:|---:|
| 100 × 100 | 0,733 | 0,545 | 0,406 | 0,219 |
| 497 × 497 | 0,938 | 0,881 | 0,827 | 0,732 |
| 641 × 641 | 0,952 | 0,906 | 0,863 | 0,784 |
| 800 × 800 | 0,961 | 0,924 | 0,888 | 0,822 |
| 803 × 803 | 0,961 | 0,924 | 0,889 | 0,823 |

Küçük bir tahtada sadece birkaç piksel bile komşu taşı görüntüye katabilir. Yanlış kesilmiş örnekler ileride bir modelin taş yerine çerçeveye, komşu şekillere veya sabit köşe yazılarına duyarlı hâle gelmesine yol açabilir. Görsel denetim ve kaynak bilgisi bu yüzden önemlidir. Kullanıcının seçtiği tahta yönü ve hücre adresleri taş sınıfı belirtmez.

**Alıştırma.** `python -m chessvision --evaluate-grid` komutunu çalıştırıp `offsets.csv` içinde yalnız yatay kaymayla iki eksendeki kaymayı karşılaştırın. Küçük tahtalar için konum hatasını azaltmanın mı yoksa standart görüntüyü büyütmenin mi daha yararlı olacağını tartışın.

[Kullanım kılavuzuna dön](../README.tr.md)
