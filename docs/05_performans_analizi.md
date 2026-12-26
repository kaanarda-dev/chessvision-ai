# 5. Performans analizi

Bir sistemin saniyede kaç kare ürettiğini ve tek karenin ne kadar sürede işlendiğini ayrı ayrı incelemek gerekir. Bu dersteki sayılar hesap örnekleridir. Donanım ölçümü içermez.

## FPS ve gecikme

**FPS** saniyedeki kare sayısıdır. Ardışık iki karenin başlama anları arasındaki süre Δt saniyeyse anlık FPS = 1 / Δt olur. 30 FPS için kare başına yaklaşık 1000 / 30 = 33,33 ms zaman vardır.

**Gecikme** belirli bir işlemin başlangıcıyla bitişi arasındaki süredir. Yakalama 8 ms, önizleme hazırlığı 4 ms sürerse ölçülen toplam işlem süresi 12 ms olur. Kalan süreye pencere çizimi, olay işleme ve planlı bekleme sığmalıdır. Bu 12 ms, görüntünün kullanıcıya ulaşmasına kadar geçen tüm süreyi kapsamaz.

`core/performance.py` süreleri `time.perf_counter()` değerlerinin farkıyla hesaplar. Birim saniyedir. Milisaniyeye geçiş için 1000 ile çarparız.

```python
from chessvision.core.performance import Performance

p = Performance(window=2)
for t in (0.00, 0.02, 0.06):
    p.record(t, t + 0.008, t + 0.012)
print(round(p.fps, 2))  # 25.0
print(round(p.average_fps, 2))  # 33.33
```

İki aralık 20 ve 40 ms sürer. Anlık değerler 50 ve 25 FPS olsa da toplam hız 2 / 0,06 = 33,33 FPS olur. İki FPS değerinin aritmetik ortalaması olan 37,5 yanlış sonuç verir. Program son N aralığı saklar ve duraklatma süresini hesaba katmaz.

## Yüzdelikler ve kaynaklar

- **P95** gecikme dağılımının yüzde 95'lik dilimidir. Örneğin [2, 4, 6, 8] ms dizisinde NumPy doğrusal ara değer hesabıyla 7,7 ms bulur. Ortalamayla birlikte incelendiğinde seyrek yavaşlamaları görmeye yardımcı olur.
- **CPU** sistem genelindeki işlemci kullanımını, **RAM** bu sürecin fiziksel bellekteki yerleşik sayfalarını (RSS) gösterir. Yaklaşık yarım saniye arayla alınan örneklerin en yükseği çok kısa bellek artışlarını kaçırabilir.
- **Kaçırılan kare** sayacı planlanan zamanın üzerinden geçen tam kare aralıklarını sayar. Ekran kartının ürettiği tüm kareleri doğrudan gözlemleyemeyiz.
- Tek bir 1080p BGR kare yaklaşık 5,93 MiB yer tutar. 30 kareyi biriktirmek yalnızca piksel verisi için yaklaşık 178 MiB gerektirir. Bu yüzden uygulama sınırsız kare kuyruğu oluşturmaz.

## Deney tasarımı

Aşağıdaki komut çalıştırıldığı anda gerçek ekranı belleğe okur. Yalnızca açık izinle ve uygun bir masaüstünde çalıştırın.

```powershell
python -m chessvision --monitor 1 --fps 30 --benchmark 30
```

Bu deneyde pencere açılmaz. Yakalama süresine MSS okuması ve BGR dönüşümü dahildir. Ortalama hız tamamlanan kare sayısının geçen süreye bölümüdür. En düşük ve en yüksek hız ardışık başlangıçlar arasındaki sürelerden hesaplanır. Tek karede bu iki değer için yeterli bilgi yoktur.

**Alıştırma.** Aynı içerikte, aynı güç profiliyle tam ekran ve daha küçük bir bölgeyi karşılaştırın. Her koşulu üç kez tekrarlayın. İki durumda da 30 FPS sınırına ulaşılıyorsa ortalama yakalama süresini, P95'i ve tepe RSS değerini karşılaştırın. Bu deney gelecekteki bir sinir ağının çıkarım hızını ölçmez.
