# 34 · Veri yükleme hattı

Bir **veri yükleyici** kayıtları bulur, dosyayı çözer, gerekli dönüşümleri uygular ve tüketicinin beklediği biçimde sunar. ChessVision'da bellekte manifest kayıtları tutulur. Tüm görüntülerin bellekte hazır bulunması gerekmez.

## Pilotun ilk grubunu okuma

Proje kökündeki sanal ortamla aşağıdaki Python örneğini çalıştırabilirsiniz.

```python
from chessvision.augmentation.loader import Dataset
from chessvision.augmentation.presets import preset
from chessvision.dataset.manifest import default_root

root = default_root() / "chessvision_v1_20261225_142200_pilot_8d25734c"
train = Dataset(root, "train", config=preset("standard"), seed=42)
validation = Dataset(root, "validation")
images, labels = next(train.batches(32, epoch=0))
assert images.shape == (32, 3, 64, 64)
assert labels.shape == (32,)
rgb = train.norm.inverse(images[0])
print(rgb.dtype, labels.dtype)
```

Tek kare için `train.load(i)` doğrulanmış RGB görüntüsü verir. `train.item(i, epoch=2, view=1, layout="HWC")` dönüşüm ve standardizasyonu uygular. `train[i]` varsayılan olarak epoch 0 ve görünüm 0 kullanır. Gelecekteki çok işçili bağdaştırıcı, geçiş numarasını her işçiye açıkça iletmelidir.

## Üç güvenlik sınırı

- Başlangıçta sürüm, manifest özeti ve açık inceleme kayıtları denetlenir. İlk kullanımda dış doğrulama yoksa yeniden çizim zaman alabilir.
- Her okumada RGB özeti kontrol edilir. Çözülmüş pikseller manifestle uyuşmazsa yükleme durur.
- Eğitim dışı bölümler rastgele dönüşüme girmeden kopyalanır. Aynı eğitim istatistikleriyle deterministik biçimde standartlaştırılır.

## Tekrarlanabilirlik

Tohum, sürüm adı, örnek kimliği, epoch ve görünüm numarasından ayrı bir yerel sayı üreteci oluşturulur. İşçi sırası bu anahtara girmez. Aynı deneyi tekrarlamak için yapılandırma, uygulama sürümü, NumPy, OpenCV ve JPEG ortamı da korunmalıdır. Yeni sürüm klasörünün adı değişirse elde edilen tohum dizisi de değişir.

[Alan farkı](35_domain_gap.md)
