# 54 · ChessVisionNet V1 mimarisi

ChessVisionNetV1, tek bir satranç karesini 13 sınıftan birine ayırmak için sıfırdan yazılmış küçük bir CNN'dir. Hazır ağırlık veya transfer öğrenmesi kullanılmaz. Faz 6 sonunda ağ **eğitilmemiştir**.

![Mimari şeması](images/cnn_architecture.png)

## Tensörün yolculuğu

| Aşama | İşlem | Çıktı [B, …] | Parametre | MAC |
|---|---|---|---:|---:|
| Girdi | Standartlaştırılmış RGB | 3 × 64 × 64 | 0 | 0 |
| Blok 1 | 2 × (Conv, BN, ReLU), MaxPool | 32 × 32 × 32 | 10.208 | 41.287.680 |
| Blok 2 | aynı | 64 × 16 × 16 | 55.552 | 56.623.104 |
| Blok 3 | aynı | 128 × 8 × 8 | 221.696 | 56.623.104 |
| Blok 4 | havuzlama yok | 256 × 8 × 8 | 885.760 | 56.623.104 |
| Global ortalama, Flatten, Dropout | | 256 | 0 | 0 |
| Linear | | 13 | 3.341 | 3.328 |
| **Toplam** | | | **1.176.557** | **211.160.320** |

Blok 2–4'ün MAC değerleri eşittir. Blok 3'te ve 2'de kanal iki katına çıkarken alan dörtte bire iner, `¼ × 2 × 2 = 1`. Blok 4'ün çalıştığı 8 × 8 alan da blok 3'ün 16 × 16 alanının dörtte biridir.

## Parametreyi elle doğrulama

Blok 1: `9·3·32 + 9·32·32 + 2·(2·32) = 864 + 9.216 + 128 = 10.208`.

Kod aynı toplamı iki bağımsız yoldan bulur: PyTorch tensörlerini sayarak ve `expected_parameters` içindeki kapalı formülle. Uyuşmazlık olursa `model summary` hata verir.

**Sayım kuralı:** MAC yalnızca evrişim ve doğrusal katmandaki çarp-toplaları sayar. FLOP = 2 × MAC kabul edilir, 422,32 milyon. BatchNorm, ReLU ve havuzlama dışarıda bırakılır. Başka araçlar farklı kural kullanabilir.

## Tasarım kararları

| Karar | Neden |
|---|---|
| Küçük 3 × 3 kernel'ler | Az parametreyle geniş alan ve daha çok ReLU |
| Kanal 32 → 256 | Uzamsal ayrıntı azalırken özellik çeşitliliği artar |
| Blok 4'te havuzlama yok | 8 × 8 konum çözünürlüğü korunur |
| Global ortalama | Son katman 213.005 yerine 3.341 parametre |
| Softmax dışarıda | CrossEntropyLoss logit bekler |

Bunlar başlangıç hipotezleridir. Daha küçük bir ağın da yetip yetmediği ancak Faz 7–8 ölçümleriyle anlaşılır.

## Kullanım

```python
import torch
from chessvision.ml.models.chessvision_net import predict_probabilities
from chessvision.ml.models.registry import build_model

model = build_model(seed=42)
x = torch.randn(8, 3, 64, 64)
logits = model(x)  # [8, 13], train modu
p = predict_probabilities(model, x)  # [8, 13], satır toplamı 1
```

```powershell
.\.venv\Scripts\python.exe -m chessvision model summary
```

## train, eval ve inference_mode

| | Dropout | BatchNorm | Gradyan kaydı |
|---|---|---|---|
| `model.train()` | Açık | Grup istatistiği | Var |
| `model.eval()` | Kapalı | Birikmiş istatistik | Var |
| `eval()` + `inference_mode()` | Kapalı | Birikmiş istatistik | Yok |

## Ezberleme ve genelleme

39 eğitim karesinin tamamını doğru sınıflandırmak yazılım zincirinin çalıştığını gösterir. 1,18 milyon parametreli bir ağ için 39 örneği ezberlemek kolaydır. Yeni konumda, yeni temada veya gerçek ekranda ne olacağını bu deney söylemez.

## Sık yapılan hatalar

- RGB yerine BGR vermek. Boyutlar tuttuğu için hata oluşmaz, renkler sessizce yanlış olur.
- Standardizasyonu iki kez uygulamak.
- Sınıf sırasını yeniden üretmek. Tek kaynak `dataset/classes.py` dosyasıdır.

## Kendinizi sınayın

1. Blok 4'ün parametresi neden toplamın yaklaşık dörtte üçüdür?
2. Girdi 128 × 128 olsaydı parametre sayısı değişir miydi, MAC değişir miydi?

<details><summary>Yanıtlar</summary>

1. Evrişim parametresi giriş ve çıkış kanallarının çarpımıyla büyür, en çok kanal oradadır. 2. Parametre değişmezdi. Evrişim MAC'ı dört katına çıkardı. Bu sürüm yine de yalnızca 64 × 64 kabul eder.
</details>

[Model eğitimi](55_model_egitimi.md)
