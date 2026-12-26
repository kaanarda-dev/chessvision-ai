# 7. Kenar tespiti ve izdüşüm profilleri

Kenar, komşu pikseller arasında belirgin değişim görülen konumdur. Bir satırdaki parlaklık değerleri [30, 31, 32, 162, 163] ise ardışık mutlak farklar [1, 1, 130, 1] olur. Büyük geçiş üçüncü ve dördüncü değer arasındadır.

![Sentetik tahtanın güçlendirilmiş renk farkı haritası](images/edges.png)

Beyaz çizgiler güçlü değişimleri gösterir. Örnek görselde farklar okunabilmesi için üçle çarpılıp 255'te sınırlandı. Taşların, metnin ve panellerin de kenar ürettiğine dikkat edin.

## Renk kanallarını neden koruyoruz?

BGR biçiminde (0, 0, 255) ve (0, 130, 0) iki farklı renktir. İkisinin de gri değeri yaklaşık 76'dır. Griye dönüştürme bu sınırı kaybettirebilir. `candidate_generator.difference` her kanaldaki mutlak farkın en büyüğünü alır.

**Dₓ(y,x) = maks₍c₎ |I(y,x,c) − I(y,x−1,c)|**

Örneğimizde Dₓ = 255 olur. Yatay sınırlar için bu kez üst komşu kullanılır. İşaretsiz 8 bitlik dizilerde doğrudan çıkarma taşma yapabildiği için kod OpenCV'nin `absdiff` işlemini kullanır.

## İki boyuttan bir boyuta

Bir sütun boyunca ölçülen yatay farkların ortalaması o konumdaki dikey kenarların gücünü verir. Buna izdüşüm profili denir. Çok belirgin birkaç yazı kenarının sonucu yönetmesini azaltmak için farkları ortalamadan önce 18 ile sınırlarız. Büyük görüntülerde satır ve sütunları aralıklı örnekleriz.

İlk iç çizgi x = 110, yedinci çizgi x = 410 olsun. Arada altı aralık vardır. Kare genişliği (410 − 110) / 6 = 50 piksel, sol sınır 110 − 50 = 60 piksel, tahta genişliği 400 piksel olur. Kod, ara çizgilerin de bu tahminle uyumunu kontrol eder. Yedi tepeye doğru uydurmak tek bir hatalı çizginin etkisini azaltır.

## Yöntem seçimi

İlk 40 pozitif geliştirme sahnesinde en az 0,95 IoU veren bir aday bulunup bulunmadığını karşılaştırdık. Gri görüntü, 3 × 3 Gauss filtresi, 30/90 Canny eşikleri ve kontur kutuları 28 sahnede başarılı oldu. Renk izdüşümleri 40 sahnede aday üretti. Bu deney aday üretimini ölçer. Nihai kabul ve gerçek dünya doğruluğu ayrı sorulardır.

**Alıştırma.** Yalnızca bir satırda görünen yazıyla 300 satır boyunca süren bir çizginin sütun ortalamalarını karşılaştırın. Çok küçük bir tahtanın geniş bir ekranda neden zor fark edildiğini düşünün.

[Sonraki ders — Kontur analizi](08_kontur_analizi.md)
