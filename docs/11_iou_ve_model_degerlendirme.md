# 11. IoU ve nesne tespitinin değerlendirilmesi

Bir tahta bulmakla sınırlarını doğru bulmak farklı ölçümler gerektirir. `detection/evaluation.py` her sentetik görüntünün gerçek kutusunu tahminle karşılaştırır. Aynı ölçüler ileride öğrenilmiş bir model için de kullanılabilir.

## Kesişimin birleşime oranı

**IoU = alan(A ∩ B) / alan(A ∪ B)**

A ve B kutuları 100 × 100 piksel olsun. İkinci kutuyu 10 piksel sağa kaydıralım. Kesişim alanı 90 × 100 = 9000, birleşim alanı 10000 + 10000 − 9000 = 11000 olur. IoU yaklaşık 0,818'dir. Tam örtüşmede 1, ayrık kutularda 0 elde edilir.

![Mavi gerçek sınır ve yeşil tahmin](images/detection.png)

Bu projede tek hedefli eşleştirme eşiği IoU ≥ 0,50'dir. Bu eşik tespit puanından bağımsızdır. Gerçek tahta varken çok uzakta bir kutu bulunursa hem yanlış pozitif hem kaçırılmış hedef sayılır.

- **TP** doğru eşleşen tahmin sayısıdır.
- **FP** eşleşmeyen tahmin sayısıdır.
- **FN** eşleşme bulunamayan gerçek tahta sayısıdır.
- **Kesinlik** = TP / (TP + FP). Kabul edilen tahminlerin ne kadarı doğru?
- **Duyarlılık** = TP / (TP + FN). Var olan tahtaların ne kadarı bulundu?
- **F1** = 2TP / (2TP + FP + FN). İki oranı harmonik ortalamayla birleştirir.

Köşe hatası karşılık gelen dört köşe arasındaki Öklid uzaklıklarının ortalamasıdır. Bir köşe 3 piksel sağa, 4 piksel aşağı kayarsa hata √(3² + 4²) = 5 pikseldir. Kutu hatası ise x, y, genişlik ve yükseklik farklarının mutlak değerlerinin ortalamasıdır. Bu iki hata ve ortalama IoU yalnızca eşleşmelerde hesaplanır.

## Bağımsız değerlendirme

Geliştirme sırasında eşikleri ve yöntemleri karşılaştırmak için bir tohum dizisi, nihai ölçüm için farklı bir dizi kullanılır. Aynı üretici iki kümede de kullanıldığından örnekler benzer varsayımlar taşır. Gerçek dünya başarısı için farklı kaynaklardan izinli görüntüler gerekir.

```powershell
python -m chessvision --benchmark-detection
python -m chessvision --evaluate-detection
```

İlk komut 45 geliştirme sahnesi, ikincisi 450 ayrı sahne kullanır. İkisi de fiziksel ekranı okumaz. `artifacts/heldout` altındaki zaman damgalı dizinde ayarlar, özetler, örnekler ve görüntü başına sonuçlar bulunur. Örnek görüntülerini üretme ve diske yazma süreleri tespit sürelerine dahil edilmez.

### 0.2.0 ölçümü

25 Aralık 2026 tarihli çalıştırmada 300 pozitif, 150 negatif örnek kullanıldı. 299 doğru eşleşme, 0 yanlış pozitif ve 1 yanlış negatif elde edildi.

| Ölçüt | Sonuç |
|---|---:|
| Kesinlik | %100 |
| Duyarlılık | %99,67 |
| F1 | %99,83 |
| Ortalama IoU | 0,99787 |
| Ortalama köşe hatası | 0,303 piksel |
| Ortalama kutu hatası | 0,216 piksel |
| İlk arama ortalama / P95 | 30,78 / 45,26 ms |
| Sabit kutu doğrulaması ortalama / P95 | 0,87 / 1,10 ms |

83 numaralı tohumla üretilen görüntüde 1920 × 1080 tuval üzerinde 143 × 143 piksel bir tahta vardı. Yoğun arayüz ve gürültü içindeki en yüksek puanlı aday yaklaşık bir hücre yukarı kaydı. Sınır denetimi bu kutuyu reddetti. Değerlendirme sonrasında bu örneğe göre eşik ayarlanmadı.

**Önemli sınır.** Doğrulama süreleri 299 doğru eşleşmede aynı görüntünün ikinci kez verilmesiyle ölçüldü. Hareketli sahnede yerel arama, yeniden boyutlandırma ve tam arama ek maliyet getirir. Bu sayılar fiziksel ekran yakalama hızı değildir.

[Sonraki ders — Nesne takibi](12_nesne_takibi.md)
