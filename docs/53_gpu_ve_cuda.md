# 53 · GPU ve CUDA

**GPU**, aynı işlemi çok sayıda veri üzerinde paralel yapan işlemcidir. **CUDA**, NVIDIA GPU'larında genel amaçlı hesap yapmayı sağlayan platformdur. **cuDNN** ise evrişim ve BatchNorm gibi işlemlerin hazır, hızlı sürümlerini sunar.

## Neden sinir ağına uygundur?

Matris çarpımında her çıktı elemanı bağımsız bir iç çarpımdır. Bir görüntünün ağdan geçişi 211.160.320 çarp-topla ister ve bunların büyük kısmı birbirini beklemez. CPU az sayıda güçlü çekirdekle karmaşık karar akışlarında, GPU çok sayıda basit birimle böyle düzenli hesaplarda iyidir.

## Üç ayrı sürüm numarası

| Ne | Bu makinede | Anlamı |
|---|---|---|
| Sürücünün desteklediği CUDA | 13.3 | `nvidia-smi` üst sınırı gösterir |
| PyTorch'un derlendiği CUDA | 13.2 | `torch.version.cuda` |
| CUDA Toolkit | Ayrıca kurulu değil | PyTorch gerekli kitaplıkları pip ile getirir |

Bu üçünü karıştırmak kurulum sorunlarının sık nedenidir. PyPI'daki Windows tekerleği CPU sürümü olabilir. Bu yüzden projede resmî `cu132` adresi kullanılır.

## Cihaz seçimi

```python
import torch
from chessvision.ml.core.device import select_device

chosen = select_device("auto")
x = torch.randn(64, 3, 64, 64)
x = x.to(chosen.device)
print(chosen.device, chosen.reason)
```

`is_available()` tek başına yeterli sayılmaz. Proje 512 × 512 iki matrisi iki cihazda çarpıp karşılaştırır. `auto` başarısızlıkta uyarı verip CPU'ya geçer, `cuda` hata verir.

Model ve veri **aynı cihazda** olmalıdır. `x.to(...)` yeni tensör döndürür. `model.to(...)` ise modeli yerinde taşır.

## Süre nasıl doğru ölçülür?

GPU çağrıları **eşzamansızdır**. Python işi kuyruğa bırakıp hemen devam eder. Yanlış ölçüm yalnızca kuyruğa ekleme süresini bulur.

```python
torch.cuda.synchronize()
start = time.perf_counter()
model(x)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start
```

İlk çağrılar bellek ayırma ve çekirdek seçimi yüzünden yavaştır. Bu nedenle ölçümden önce **ısınma** turları yapılır.

## VRAM'de ne var?

- Ağırlıklar: 1.176.557 × 4 bayt ≈ 4,49 MiB
- Gradyanlar: aynı boyut
- AdamW durumu: iki katı
- **Ara çıktılar:** grup boyutuyla doğru orantılı, eğitimde en büyük pay

`allocated` tensörlerin tuttuğu, `reserved` PyTorch'un yeniden kullanmak için sürücüden aldığı bellektir. İkincisi daha büyük olabilir, bu tek başına sızıntı değildir.

## CPU'dan GPU'ya aktarım

Sabitlenmiş (pinned) bellek işletim sistemi tarafından diske taşınmaz. GPU onu doğrudan okuyabilir ve `non_blocking=True` ile kopyalama sürerken CPU çalışmaya devam eder.

## CPU ile GPU neden bit düzeyinde aynı değil?

Kayan noktalı toplamada sıra sonucu etkiler: `(a + b) + c` ile `a + (b + c)` son basamakta ayrılabilir. İki cihaz farklı sırada toplar.

İkinci ve daha büyük neden **TF32**'dir. Bu GPU'da cuDNN evrişimleri varsayılan olarak çarpanların kesir kısmını 23 bit yerine 10 bitle kullanır. Hız kazanılır, yaklaşık üç ondalık basamak hassasiyet kalır. Küçük ezber modelinde 64 kareyle ölçtüğümüz en büyük logit farkları:

| Karşılaştırma | TF32 açık (varsayılan) | TF32 kapalı |
|---|---:|---:|
| GPU ile CPU | 1,7 × 10⁻³ | 4,7 × 10⁻⁶ |

En büyük logit 7,89 olduğundan TF32 farkı yaklaşık on binde ikidir ve bu 64 karede seçilen sınıfı değiştirmemiştir. Bu bir ders de verir: ilk testimiz mutlak hataya bakıyordu. Rastgele ağın logitleri çok küçük olduğu için sorun görünmüyordu. `forward-test` artık **göreli** hatayı iki ayarda ayrı ölçer: `hata = max|fark| / max|logit|`.

## Sık yapılan hatalar

- Eşzamanlama olmadan süre ölçmek.
- GPU kullanımının düşük olmasını GPU'nun yavaşlığına bağlamak. Çoğu zaman GPU **veri bekler**.
- Her adımda `loss.item()` çağırmak. Bu çağrı GPU'nun bitmesini bekletir.
- Kaybı liste içinde grafiğiyle birlikte biriktirip belleği doldurmak.

## Kendinizi sınayın

1. Grup boyutu iki katına çıkınca ağırlıkların belleği değişir mi?
2. `nvidia-smi` CUDA 13.3 gösterirken PyTorch'un 13.2 göstermesi hata mıdır?

<details><summary>Yanıtlar</summary>

1. Hayır, ara çıktılarınki değişir. 2. Hayır, sürücü kendisinden eski CUDA sürümüyle derlenmiş programları çalıştırabilir.
</details>

[ChessVisionNet mimarisi](54_chessvisionnet_mimarisi.md)
