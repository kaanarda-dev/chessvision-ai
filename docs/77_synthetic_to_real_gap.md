# 77. Sentetikten gerçeğe fark

**Tanım:** Aynı modelin sentetik ve gerçek veride aldığı puanlar arasındaki kayıp:

$$\Delta = \text{doğruluk}_{\text{sentetik}} - \text{doğruluk}_{\text{gerçek}}$$

![Dolu kare doğruluğu](images/phase_8_3_gap.png)

## Farkı parçalamak

Tek bir $\Delta$ nedeni söylemez. Araya kontrol koşulları koyunca nedenler ayrılır (dolu kare, %):

| Koşul | Taş | Zemin | A | B | C |
|---|---|---|---:|---:|---:|
| 8.2 D1 | bilinen | bilinen, sentetik | 100 | 100 | 100 |
| 8.2 D4 | yeni, sentetik | yeni, sentetik | 65,8 | 71,7 | 81,6 |
| 8.3 kontrol | bilinen | **gerçek** | 100 | 100 | 99,0 |
| 8.3 R-A | **gerçek** | **gerçek** | 45,0 | 50,4 | 76,9 |

Zemini gerçeğe çevirmek taşların okunmasını neredeyse hiç bozmuyor. Taş çizimini değiştirmek bozuyor. Bu, 8.2'nin sentetik veride bulduğu sonucu gerçek görüntüde doğruluyor.

8.2, C'nin gerçek düzeyini kabaca doğru öngördü (81,6'ya karşı 76,9). A ve B'de ise iyimserdi: gerçekte 21 puan daha düşüktüler. İki ölçümün konumları ve sınıf dağılımı farklıdır, bu yüzden fark yalnızca yaklaşık bir karşılaştırmadır.

## 8.2'nin görmediği hata: hayalet taş

8.2'de C'nin boş karelerde sorunu yoktu. Gerçekte koyu ve pürüzlü taş dokulu `b10` temasında C **bütün boş kareleri** at gibi okudu (64 / 64). Aynı hata kontrol tahtalarında da çıktı (160 / 160), yani taşlardan bağımsızdır.

![Boş zeminde uydurulan taşlar](images/phase_8_3_false_occupancy.png)

A bu temada hata yapmadı. Bu, artırmanın yan etkisi olabilir, ama tek tohumla kanıtlanamaz. Ders şudur: beş yeni sentetik temanın hatasız geçmesi "tema sorunu yok" demek değildi. Yalnızca o beş tema için sorun yoktu.

## Taş dokulu tema çıkarılırsa

`b10` dışındaki 13 tahtada C'nin dolu kare doğruluğu %81,3 olur (338 / 416). Bu hesap sonuç görüldükten **sonra** yapıldı. Hatayı anlamaya yarar, başarı puanı olarak kullanılamaz.

## Sık yapılan hatalar

- "Gerçek veri zordur" deyip nedeni aramamak.
- Kötü çıkan temayı aykırı değer sayıp silmek.
- Sentetik ve gerçek puanı tek ortalamada birleştirmek.

## Kendinizi sınayın

1. Kontrol koşulunda C'nin boş kare doğruluğu %85,7 çıktı. 7 tema olduğuna göre bu sayı ne anlatır?
2. 8.2 sonucu ne işe yaradı?

<details><summary>Yanıtlar</summary>

1. 6/7 = 0,857. Hata bütün temalara yayılmamış, tek temada toplanmıştır. 2. Taş çizimi zayıflığını gerçek veri olmadan gösterdi. Hayalet taş sorununu ise gösteremedi.
</details>

[Sonraki: Referans etiketleme](78_ground_truth_annotation.md)
