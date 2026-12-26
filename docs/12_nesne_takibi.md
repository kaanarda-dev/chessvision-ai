# 12. Nesne takibi ve zamanlama

Satranç tahtası bir oyun sırasında çoğu zaman ekranın aynı yerinde kalır. Taşlar yer değiştirse bile hücre sınırları sabit olabilir. Her karede tüm görüntüyü aramak yerine önce bilinen konumu sınayabiliriz. `BoardTracker` bu kararı bir durum makinesiyle verir.

| Durum | Anlamı | Sonraki işlem |
|---|---|---|
| SEARCHING | Geçerli kutu yok | Tüm kareyi tara |
| DETECTED | Yeni konum bulundu | Kutuyu sakla |
| TRACKING | Saklanan kutu yeniden doğrulandı | Konumu koru |
| LOST | Eski konum ve yerel arama başarısız | Eski kutuyu gösterme, gerekirse tam aramaya dön |

## Örnek hareket

Kutu (200, 120, 360, 360) olsun. İç çizgiler artık beklenen konumlarda görünmüyorsa kod kutunun çevresine uzun kenarın üçte biri kadar pay ekler. Burada pay 120 pikseldir. Görüntü sınırlarına sığıyorsa arama alanı (80, 0, 600, 600) olur. Tahta 40 piksel sağa taşındığında yeni konum yerel arama alanında kalır.

Yeni konum bulunamazsa bu gözlemde olumlu sonuç döndürülmez. Varsayılan olarak iki başarısız gözlemden sonra eski kutu silinir ve aynı gözlemde tam görüntü yeniden aranır. Doğrulanan kutu korunur. Bu, tek piksellik ölçüm farklarının kutuyu sürekli titreştirmesini azaltır.

```python
from dataclasses import replace

from chessvision.detection.board_tracker import BoardTracker
from chessvision.detection.synthetic import Scene, render_scene

tracker = BoardTracker()
scene = Scene(size=320)
moved = replace(scene, position=(120, 80), size=360)
blank = replace(scene, kind="blank")
for item in (scene, scene, moved, blank, blank, scene):
    result = tracker.update(render_scene(item))
    print(tracker.state, result.bounding_box)
```

## Yakalama ve tespit hızları

30 FPS yakalama, yaklaşık 33,3 ms aralıkla görüntü alınması demektir. Varsayılan doğrulama beklemesi 120 ms'dir. Sonuçtan sonra bu süre dolunca işçiye o anki kare verilir. Hesaplama ve kare bekleme süreleri nedeniyle saniyede 1000 / 120 ≈ 8,33 doğrulama bir üst sınırdır. Tam aramada varsayılan bekleme 350 ms'dir.

`visualization/board_overlay.py` tek bir arka plan işçisi kullanır. Bir gözlem sürerken yeni görüntüler sıraya girmez. İşçi özgün kareyi okur, pencere ayrı bir kopyaya çizer. Yakalama bölgesi veya monitör değişirse önceki işçinin sonucu geçersiz sayılır. Program kapanırken bekleyen iş sonlandırılır ve çalışan işin tamamlanması beklenir.

![Tanılama modunda seçili kutu ve durum göstergesi](images/diagnostics.png)

T tuşu takip geçmişini temizler. K tuşu o anki karede konumu tekrar sınar. Bu sayede önceki sonuca dayanan yanlış bir görüntünün kaydedilme riski azalır. Ani hareketlerde kısa süreli konum gecikmesi kalabilir.

**Alıştırma.** Örnekte hareketi 450 piksele çıkarın. Yerel arama hangi koşulda yetersiz kalır? Aynı yeni görüntüyü art arda iki kez verdiğinizde durumları karşılaştırın.

[Proje ve kullanım kılavuzu](../README.tr.md)
