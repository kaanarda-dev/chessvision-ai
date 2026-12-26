# 52 · AdamW

**AdamW** her ağırlığa kendi adım büyüklüğünü veren bir optimize edicidir. Üç fikri birleştirir: gradyanların hareketli ortalaması (momentum), karelerinin hareketli ortalaması (ölçek) ve ayrıştırılmış ağırlık azaltma (weight decay).

## Formüller

1. `θ ← θ − η λ θ`  (ağırlık azaltma)
2. `m ← β₁ m + (1 − β₁) g`
3. `v ← β₂ v + (1 − β₂) g²`
4. `m̂ = m / (1 − β₁ᵗ)`, `v̂ = v / (1 − β₂ᵗ)`
5. `θ ← θ − η m̂ / (√v̂ + ε)`

Varsayılanlar β₁ = 0,9, β₂ = 0,999, ε = 10⁻⁸.

## Adım adım

θ = 0,5, g = 0,2, η = 0,001, λ = 0,01, t = 1:

1. θ = 0,5 − 0,001 · 0,01 · 0,5 = 0,499995
2. m = 0,02
3. v = 0,001 · 0,04 = 0,00004
4. m̂ = 0,02/0,1 = 0,2 ve v̂ = 0,00004/0,001 = 0,04
5. θ = 0,499995 − 0,001 · 0,2/0,2 = **0,498995**

İlk adımda `m̂/√v̂ = ±1` olur. Gradyan 0,2 de olsa 0,0002 de olsa ilk güncelleme yaklaşık η kadardır. `gradient-check` çıktısında ilk en büyük güncellemenin bütün katmanlarda 0,001 civarında olması bundandır.

```python
import torch

p = torch.nn.Parameter(torch.tensor(0.5))
opt = torch.optim.AdamW([p], lr=1e-3, weight_decay=1e-2)
p.grad = torch.tensor(0.2)
opt.step()
print(f"{p.item():.6f}")  # 0.498995
```

## Sapma düzeltmesi neden var?

m ve v sıfırdan başlar. Düzeltme olmasa ilk m gerçek ortalamanın onda biri olurdu. 4. satır bu küçülmeyi geri alır, t büyüdükçe etkisi kaybolur.

## Adam ile farkı

Klasik Adam'da L2 cezası gradyana eklenir ve √v̂ ile bölünür. Büyük gradyanlı ağırlıklar bu yüzden daha az cezalanır. AdamW azaltmayı bu ölçeklemenin dışında uygular, λ'nın anlamı daha öngörülebilir olur.

## Maliyeti

Her parametre için m ve v saklanır. 1.176.557 × 2 × 4 bayt ≈ 8,98 MiB ek bellek gerekir. Checkpoint'e optimize edici durumu eklenmezse eğitim kaldığı yerden **aynı biçimde** sürmez.

## Sık yapılan hatalar

- "Uyarlanır" diye öğrenme oranını önemsiz sanmak. η hâlâ en önemli ayardır.
- BatchNorm ve bias parametrelerine ağırlık azaltma uygulanıp uygulanmadığını kaydetmemek. Faz 6 denetimlerinde hepsine uygulanır. Faz 7'de bu karar üç deneyde aynı olmalıdır.

## Kendinizi sınayın

1. g = −0,2 olsaydı 5. adım sonucu ne olurdu?
2. Eğitime devam ederken m ve v neden yüklenmelidir?

<details><summary>Yanıtlar</summary>

1. 0,499995 + 0,001 = 0,500995. 2. Sıfırdan başlarlarsa adım yönü ve ölçeği aniden değişir.
</details>

[GPU ve CUDA](53_gpu_ve_cuda.md)
