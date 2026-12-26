# Mimari

Dosya düzeyindeki tam liste [README](../README.md#mimari) içindedir. Bu belge veri akışını, sınırları ve kararların nedenini anlatır.

## Veri akışı

```text
Ekran ──► capture ──► detection ──► grid ──► 64 RGB kare ─────────────┐
          BGR uint8   kutu          64×64                             │ Faz 9
                                                                      ▼
dataset (yasal konum, çizim, etiket) ──► augmentation.loader ──► ml.models
PNG, manifest, SHA-256                   doğrula, artır,         [B,3,64,64]
                                         standartlaştır           → [B,13] logit
```

Kesin kural: renk dönüşümü yalnızca sınırlarda yapılır. OpenCV BGR, veri kümesi ve model RGB kullanır.

## Paketler

| Paket | Sorumluluk | PyTorch |
|---|---|---|
| core, capture, processing | Ayar, günlük, yakalama, dönüşüm | Hayır |
| detection, grid, visualization | Tahta, kareler, pencere | Hayır |
| dataset | Sınıf sözleşmesi, üretim, denetim | Hayır |
| augmentation | Doğrulanmış okuma, artırma, standardizasyon | Hayır |
| ml.core | `configuration` (PyTorch'suz), `device`, `reproducibility`, `checkpoints` | Evet |
| ml.models | Bloklar, ağ, başlatma, isim kaydı, özet | Evet |
| ml.data | Tensör bağdaştırıcısı, önbellek, DataLoader | Evet |
| ml.diagnostics | Denetim, kıyaslama, görsel, Model Inspector | Evet |

`chessvision model` dışındaki komutlar PyTorch'u içe aktarmaz. Bunu bir test korur.

## Faz 6 kararları

**Tek ön işleme yolu.** `ChessSquares`, Faz 5'in `Dataset.item` metodunu çağırır. Artırma ve standardizasyon ikinci kez yazılmadığından iki kez uygulanamaz. Test, çıktının Faz 5 grubuyla bit düzeyinde aynı olduğunu denetler.

**Epoch, indeksle birlikte taşınır.** `EpochSampler` her örnek için `(epoch, index)` üretir. Kalıcı işçilerde veri kümesi nesnesinin kopyası eski epoch'ta kalabilir. Bu tasarımda işçinin saklaması gereken bir epoch yoktur.

**Önbellek özgün veriyi tutar.** `cache_mib` ile sınırlı paylaşılan bellekte doğrulanmış RGB ve taş maskesi bulunur. Artırılmış görünüm saklanmaz, yani epoch'lar farklılaşmaya devam eder. Kapasite dolunca kalan örnekler diskten okunur.

**Dataset denetimi bir kez.** Manifest imzası veri açılırken denetlenir. İşçiler nesneyi hazır alır ve denetimi tekrarlamaz. Her örneğin SHA-256 özeti diskten ilk okunuşunda sınanır.

**Checkpoint kısıtlı yüklenir.** `weights_only=True` rastgele Python nesnesi çalıştırmaz. Sınıf sırası, mimari sürümü ve istenirse veri imzası uyuşmazsa yükleme durur. `kind` alanı `diagnostic` ile `trained` modeli ayırır.

**CUDA hesapla doğrulanır.** `auto`, küçük bir matris çarpımını CPU ile karşılaştırır. Başarısızsa uyarı verip CPU'ya geçer. `cuda` açıkça istenmişse hata verir.

## Sürüm uyumluluğu

`dataset_builder.COMPATIBLE`, eski uygulama sürümüyle üretilmiş veriyi hangi sürümlerin okuyabileceğini listeler. Çizici, sınıf sözleşmesi veya üretim planı değişmediyse yeni sürüm yükseltilirken buraya çift eklenmelidir. Eklenmezse pilot reddedilir.

## Genişleme noktaları

- Yeni ağ: sınıfı yazın, `ml/models/registry.py` içindeki `MODELS` sözlüğüne ekleyin.
- Faz 9: `grid` çıktısını veri sürümünün ortalama ve standart sapmasıyla standartlaştırıp `predict_probabilities` işlevine verin. İstatistikler checkpoint içindedir.
- Faz 11 ve B aşaması: görüntü tanıma ile motor arasındaki tek sözleşme FEN olmalıdır.
