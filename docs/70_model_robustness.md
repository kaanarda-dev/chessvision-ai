# 70. Modelin dayanıklılığı (robustness)

Dayanıklılık, girdinin önemsiz yönleri değişince tahminin değişmemesidir. Satrançta tahta rengi önemsizdir, taşın biçimi önemlidir, çizgi kalınlığı ise önemsiz olmalıdır.

## Nasıl ölçülür?

Dayanıklılık tek bir doğruluk değil, bir **kayıptır**:

$$\Delta_{D} = \text{ölçüt}(D) - \text{ölçüt}(D1)$$

Üç modelin farkı yalnızca eğitimdeki artırma profilidir.

| Model | Artırma | D1 | D2 kaybı | D3 kaybı | D4 kaybı |
|---|---|---:|---:|---:|---:|
| A | yok | %100 | −35,3 | 0,0 | −34,2 |
| B | hafif | %100 | −29,4 | 0,0 | −28,3 |
| C | standart | %100 | −17,8 | 0,0 | −18,4 |

Değerler dolu kare doğruluğunda yüzde puanıdır. Üçü D1'de ayırt edilemiyordu. Fark ancak zor alanda görünür oldu. Bu, Faz 7'deki tavan etkisinin somut karşılığıdır.

## Artırma neden yardım etmiş olabilir?

Artırma eğitimde ölçek, konum, parlaklık ve bulanıklığı değiştirir. Ağ belirli bir pikselin değerine güvenemez olur. **Bu bir açıklamadır, kanıt değildir.** Hangi dönüşümün katkı verdiği ölçülmedi.

## Artırma her sınıfa yaramadı

D4'te recall:

| Sınıf | A | B | C |
|---|---:|---:|---:|
| Beyaz şah | %21,0 | %37,5 | %92,0 |
| Beyaz piyon | %61,2 | %94,4 | %81,7 |
| Siyah kale | %71,7 | %29,8 | %65,3 |
| Siyah piyon | %100,0 | %97,4 | %92,5 |

A'nın siyah piyondaki %100'ü üstünlük değildir. A belirsiz siyah taşları piyon sayma eğilimindedir ve siyah piyon precision değeri 0,589'dur.

## Ne söyleyebiliriz?

- C, bu beş stilde ve bu tek eğitim tohumunda A ve B'den belirgin iyidir.
- "Standart artırma her zaman daha iyidir" diyemeyiz. Her profil bir kez eğitildi. Başka bir başlangıç tohumu farkı büyütebilir veya küçültebilir.

## Sık yapılan hatalar

- Recall'a precision olmadan bakmak.
- Aynı 200 konumu üç modelde bağımsız örneklem saymak. Karşılaştırma eşleştirilmiş yapılmalıdır.

## Kendinizi sınayın

1. Neden D1'e bakarak model seçemezdik?
2. Artırmanın yararını sağlamca göstermek için en az ne gerekir?

<details><summary>Yanıtlar</summary>

1. Üçü de hatasızdı. 2. Her profil için birden çok (en az üç) eğitim tohumu ve mümkünse daha çok görülmemiş stil.
</details>

[Sonraki ders: Softmax güven skoru](71_softmax_guven_skoru.md)
