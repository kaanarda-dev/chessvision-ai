# 58 · Weight decay

**Weight decay** (ağırlık azaltma), her adımda ağırlıkları sıfıra doğru çok az çeker. Amaç, veri açıkça gerektirmedikçe büyük ağırlıklardan kaçınmaktır. Büyük ağırlıklar girdideki küçük bir değişimi büyüterek ağı gürültüye duyarlı kılabilir.

## AdamW'deki biçimi

`θ ← θ − η λ θ = θ (1 − ηλ)`

Faz 7'de η = 0,001 ile başlar ve λ = 0,0001'dir. İlk adımda çarpan `1 − 10⁻⁷` olur.

**Adam ile farkı.** Klasik L2 cezası `λθ` terimini gradyana ekler. Adam bu gradyanı ağırlığa özgü ölçeğe böldüğü için ceza da bozulur. AdamW azaltmayı gradyandan ayrı uygular. "W" bu ayrılığı anlatır.

## Toplam etki ne kadar?

30 epoch × 72 grup = 2.160 adım vardır. Takvimdeki η değerlerinin epoch toplamı 0,015645'tir:

`72 · 0,015645 · 0,0001 ≈ 0,000113`

Gradyan hiç olmasaydı ağırlıklar eğitim boyunca yalnızca yaklaşık **%0,011** küçülürdü. Yani bu ayarda ağırlık azaltma çok zayıftır. Deneylerin başarısını ona bağlamak doğru olmaz.

## Hangi parametreler?

| Grup | Tensör | Parametre | λ |
|---|---:|---:|---:|
| Evrişim ve doğrusal katman ağırlıkları | 9 | 1.174.624 | 0,0001 |
| BatchNorm γ ve β, bias | 17 | 1.933 | 0 |
| **Toplam** | **26** | **1.176.557** | |

BatchNorm'un γ değeri bir kanalın ölçeğini, bias ise kaymasını ayarlar. Bunları sıfıra çekmek karmaşıklığı azaltmaz, yalnızca normalizasyonun ayarını bozar. `optimizer.parameter_groups` her parametrenin tam bir gruba girdiğini denetler. Tanımadığı bir katman görürse sessizce tahmin etmek yerine hata verir.

## Testle doğrulama

Bütün gradyanlar sıfır yapılır, η = 0,1 ve λ = 0,5 ile bir adım atılır. Evrişim ve doğrusal ağırlıklar tam olarak `1 − 0,05 = 0,95` ile çarpılmalı, BatchNorm ve bias değişmemelidir.

## Kendinizi sınayın

1. λ = 0,01 olsaydı yukarıdaki toplam küçülme yaklaşık ne olurdu?
2. Ağırlık azaltma neden doğrulama verisine bakılarak ayarlanmalıdır?

<details><summary>Yanıtlar</summary>

1. 100 kat fazlası, yaklaşık %1,1. 2. Amacı eğitim kaybını düşürmek değil genellemeyi iyileştirmektir, bunu eğitim verisi göstermez.
</details>

[Learning rate scheduler](59_learning_rate_scheduler.md)
