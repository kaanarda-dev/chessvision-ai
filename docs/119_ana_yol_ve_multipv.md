# 119. Ana yol ve MultiPV

**Amaç:** Motorun "neden?" sorusuna verdiği tek yanıtı doğru okumak.

## Ana yol (PV)

**Principal variation**, iki tarafın da motorun bulduğu en iyi hamleleri oynadığı yoldur. Puan, bu yolun sonundaki konumdan gelir. Bir kehanet değildir. Rakip başka oynarsa yol geçersizdir. Yolun başı güvenilir, sonu daha sığ arandığı için zayıftır.

## MultiPV

`MultiPV 3`, en iyi üç **ilk** hamleyi ayrı ayrı araştırır.

- Birinci ile ikinci arasındaki fark büyükse tek iyi hamle vardır.
- Fark 0,05 ise ikisi de oynanır, zevk meselesidir.

Bedeli vardır. Tek adayda motor ikinci hamlenin yalnızca daha kötü olduğunu kanıtlar, tam puanını aramaz. Üç adayda üç kesin puan gerekir, aynı sürede daha sığ kalır. Yalnızca en iyi hamleyi istiyorsanız `L` ile 1 satıra inin.

Yasal hamle sayısı adaydan azsa (örneğin tek kaçış varken) o kadar satır gösterilir.

## Okunur hale getirme

Motor `g1f3 b8c6 f1b5` gönderir. SAN için hamleyi oynamak gerekir, çünkü `Nf3` yazımı tahtaya bağlıdır (iki at gidebiliyorsa `Ngf3` olur):

```text
kopya ← konum
her hamle için:
    yasal değilse  → dur, devamını at
    SAN üret, kopyada oyna, taş yerleşimini sakla
```

Gerçek oyun **hiç değişmez**, yalnızca kopya ilerler. `X` ve `Z` ile yürüdüğünüz tahta bu saklanan yerleşimlerdir. İlk adımda satır dondurulur, yoksa motor çalışırken yol ayağınızın altından değişirdi.

Yasallık motora güvenilmediği için değil, hatayı görmek için denetlenir. Motor başka bir konumun yanıtını verirse ilk yasa dışı hamlede ortaya çıkar.

## Kendinizi sınayın

1. Üç adayın puanları +2,10, +0,20, +0,10. Ne söylersiniz?
2. PV’nin 14. hamlesi garip görünüyor. Motor yanlış mı?

<details><summary>Yanıtlar</summary>

1. Tek iyi hamle var, büyük olasılıkla bir taktik. 2. Olabilir, ama önemli değildir. Yolun sonu çok sığ aranır, o konuma gelince yeniden analiz edin.
</details>

[Önceki ders](118_puan_ve_mat.md) · [Sonraki ders](120_asenkron_surec_ve_iptal.md)
