# 74. Hata analizi

Hata analizi "kaç hata var?" sorusundan "hangi hatalar, nerede ve neden?" sorusuna geçer. En önemli kural, **gördüğümüz** ile **düşündüğümüzü** ayırmaktır.

## Yöntem

1. Hataları gerçek ve tahmin çiftine göre say.
2. Aynı çifti stil ve temaya göre böl.
3. Özgün görüntülere bak.
4. Açıklamayı hipotez olarak yaz ve nasıl sınanacağını belirt.

Örnek tahtalar elle değil sabit kuralla seçildi: en çok hatalı tahta, ortadaki tahta ve C'nin hatasız okuduğu en kalabalık tahta.

## Kanıt (model C, D4, 652 hata)

| Gerçek → tahmin | Kare | Sınıfın payı |
|---|---:|---:|
| Beyaz piyon → siyah piyon | 119 | %14 |
| Beyaz kale → beyaz piyon | 82 | %33 |
| Beyaz at → beyaz fil | 48 | %24 |
| Siyah piyon → siyah at | 47 | %6 |
| Beyaz kale → beyaz vezir | 46 | %18 |

| Hata ailesi | A | B | C |
|---|---:|---:|---:|
| Kale ve piyon | 229 | 266 | 109 |
| At ile başka taş | 191 | 195 | 145 |
| Beyaz ve siyah | 372 | 98 | 166 |
| Fil ve piyon | 111 | 151 | 78 |
| Şah ve vezir | 3 | 8 | 6 |
| Boş sanılan taş | 28 | 3 | 0 |
| Taş sanılan boş | 0 | 0 | 0 |

Bir hata birden çok ailede sayılabilir.

![Model C, D4: hata sayısı ortada olan tahta](images/phase_8_2_board.png)

Stile bölünce tablo değişir:

- Renk hatalarının neredeyse hepsi `contour` stilindedir. C orada beyaz piyonların yalnızca %11'ini bildi. Diğer dört stilde renk doğruluğu en az %99,3'tür.
- `signal` siyah kalelerinin hiçbiri doğru bilinmedi, çoğu siyah vezir sanıldı.
- `cutout` siyah vezirlerinin hiçbiri doğru bilinmedi, çoğu siyah kale sanıldı.
- Boş kare sorunu yoktur. Model taşın **var olduğunu** görür, ne olduğunu karıştırır.

## Hipotezler (sınanmadı)

| Hipotez | Sınama |
|---|---|
| Model rengi kısmen kenar çizgisinden okuyor. `contour` beyaz taşlarında koyu kenar çok kalın | Aynı silüeti farklı kenar kalınlıklarıyla çizmek |
| Kale, taban ve gövde oranından tanınıyor. `monolith` kalesinde ayrı taban yok | Aynı kaleye taban eklemek ve çıkarmak |
| `signal` kalesindeki uzun dişler vezir tacına benziyor | Diş boyunu kademeli kısaltmak |

Bu deneyler tahminlerden sonra tasarlanacağı için ayrı ve keşif amaçlı olmalıdır. Dondurulmuş veri değiştirilemez.

## Sık yapılan hatalar

- En çarpıcı birkaç resmi seçip genellemek.
- Hipotezi bulgu gibi yazmak.
- Az örnekli hücreye kesin sonuç bağlamak. D4'te bütün stillerde toplam 84 siyah vezir vardır.

## Kendinizi sınayın

1. "Model beyaz taşlarda kötü" cümlesi neden eksiktir?
2. Hangi bulgu artırmanın bir yan etkisini araştırmaya değer kılar?

<details><summary>Yanıtlar</summary>

1. Renk hatası neredeyse yalnızca bir stildedir. 2. B'de siyah kale recall'unun A'daki %71,7'den %29,8'e düşmesi.
</details>

[Sonraki ders: İstatistiksel belirsizlik](75_statistical_uncertainty.md)
