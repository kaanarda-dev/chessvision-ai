# 8. Kontur analizi ve aday kutular

Bir görüntüyü eşiklediğimizde pikselleri iki sınıfa ayırırız. Örneğin 10'dan büyük kenar değerlerini 255, kalanları 0 yapabiliriz. Bir bölgenin sınırı boyunca ilerlediğimizde elde ettiğimiz nokta dizisine **kontur** denir.

![Tanılama görünümünde adaylar, kenarlar ve doğrulanmış kutu](images/diagnostics.png)

Bu sentetik örnekte kırmızı dikdörtgenler reddedilen adayları, yeşil çizgi kabul edilen tahtayı gösterir. Adaylar hem izdüşüm hem kontur yolundan gelebilir. Sağdaki değerler seçilen adaya aittir. Görsel tek kareden üretildiği için ardışık tespit hızı henüz hesaplanmamıştır.

## Uygulama

`candidate_generator._contours` görüntünün uzun kenarını en fazla 720 piksele indirir. Renk farkı haritasını eşikler. OpenCV'nin `findContours` işleviyle iç ve dış sınırları arar. `boundingRect` konturu çevreleyen, eksenlere paralel en küçük kutuyu verir. Daha sonra kutu özgün ölçeğe geri taşınır.

```python
import cv2
from chessvision.detection.candidate_generator import edge_map
from chessvision.detection.synthetic import Scene, render_scene

image = render_scene(Scene(border=4))
edges = edge_map(image)
mask = cv2.threshold(edges, 10, 255, cv2.THRESH_BINARY)[1]
contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
print(len(contours))
```

Bir konturun kutusu 402 × 396 piksel olsun. Göreli kenar farkı |402 − 396| / 402 ≈ 0,0149'dur. Varsayılan 0,06 toleransına uyar. 402 × 200 piksel bir panel ise yaklaşık 0,50 farkla elenir. Birbirine çok yakın kutuları tekrar puanlamamak için IoU karşılaştırması yapılır.

## Neden iki ayrı yol var?

Çerçevesiz tahtanın dış kenarı pencere arka planıyla birleşebilir. Taş çizimleri tek bir sınırı birçok parçaya bölebilir. Kapalı kontur bulunamadığında iç çizgilerin ritmi hâlâ bilgi taşır. Öte yandan kuvvetli bir dış çerçeve, metinlerin bozduğu izdüşüm grafiğini tamamlayabilir.

Poligon yaklaşımı eğik dörtgen arandığında yararlıdır. Bu sürümde hedef eksenlere paralel olduğu için sınır kutusu yeterlidir. Uyarlamalı eşikleme yerel aydınlatma farkları için değerlidir. Dijital panellerdeki metinleri ve küçük dokuları da öne çıkarabileceğinden varsayılan hatta eklenmedi.

**Alıştırma.** Çerçeve kalınlığını 0 ve 8 yapıp kontur sayısını karşılaştırın. Kontur sayısının neden tahta sayısına eşit olmadığını açıklayın.

[Sonraki ders — Renk analizi](09_renk_analizi.md)
