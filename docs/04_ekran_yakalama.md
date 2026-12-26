# 4. Ekran yakalama

Ekran yakalama, masaüstünde belirlenmiş bir dikdörtgenin o andaki piksel değerlerini belleğe okuma işlemidir. Aynı işlemi zaman içinde tekrarladığımızda bir kare dizisi elde ederiz.

## MSS hangi işi yapar?

1. İşletim sisteminden ekranların konum ve boyut bilgilerini alır. MSS listesindeki 0 numaralı öğe tüm masaüstünü kapsar. `list_monitors()` bu öğeyi atlar.
2. Kullanıcı yakalamayı başlattığında `ScreenCapture.grab()` seçilen dikdörtgeni MSS'ye bildirir. Windows'ta kurulu MSS sürümü GDI üzerinden piksel verisini alır.
3. `np.asarray` tamponu dört kanallı bir dizi olarak okur. `bgra_to_bgr` dördüncü kanalı atıp bağımsız, üç kanallı bir dizi üretir.
4. Önizleme kendi kopyası üzerinde çalışır. Renk değişimi ve performans yazıları özgün kareye işlenmez. S tuşu o özgün kareyi PNG olarak yazar.

Ekran listesini görmek için proje dizininde `python -m chessvision --list-monitors` komutunu çalıştırabilirsiniz. Bu komut piksel okumaz.

## İki farklı koordinat sistemi

Birincil ekranın sol üst köşesi (0, 0) olsun. Sol tarafta 1600 × 900 boyutlu ikinci bir ekran varsa sol kenarının x değeri −1600 olabilir. Bu monitörde x = −1500 konumu sol kenardan 100 piksel içeridedir.

```python
from chessvision.capture.monitor_manager import Region

monitor = Region(-1600, 0, 1600, 900)
part = Region(-1500, 100, 400, 400)
print(monitor.contains(part))  # True
```

`Region` masaüstü koordinatlarıyla çalışır. `crop` ise dizinin kendi sol üst köşesini başlangıç alır. Buradaki bölge monitör görüntüsünden `crop(frame, 100, 100, 400, 400)` ile çıkarılabilir.

## Fareyle bölge seçimi

R tuşu son özgün kareyi dondurur. Gösterilen görüntü 800 × 450, kaynak 1600 × 900 ise her iki eksendeki ölçek 2'dir. Önizlemede (50, 25) konumu kaynakta (100, 50) konumuna, yukarıdaki ikinci ekranda ise (−1500, 50) masaüstü koordinatına karşılık gelir.

`visualization/selection.py` başlangıcı aşağı, son pikselin dış kenarını yukarı yuvarlar. Böylece son satır ve sütun da seçilebilir. Önceden kırpılmış bir bölgede tekrar seçim yaparsanız hesap o bölgenin başlangıcını kullanır.

Windows'ta mantıksal ekran birimleri ve fiziksel pikseller ölçeklendirme nedeniyle farklı olabilir. Uygulama pencere açmadan önce monitör başına DPI farkındalığı ister. Ekran düzeni değişirse seçim değişikliğini kontrol edip uygulamayı yeniden başlatın.

**Uygulama.** Yalnızca izinli bir çalışma alanında boşluk tuşuyla yakalamayı başlatın. Önizleme içinde tekrar tekrar önizleme görürseniz pencereyi tahtadan uzaklaştırıp R ile yalnızca tahtayı seçin. Tekrar R seçimi iptal eder. F tüm monitöre döner. Q uygulamayı kapatır.

[Sonraki ders — Performans analizi](05_performans_analizi.md)
