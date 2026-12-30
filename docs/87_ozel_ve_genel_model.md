# 87. Özel ve genel model, küçük verinin sınırları

**Amaç:** Tek temada yüksek bir sayının ne söylediğini ve ne söylemediğini ayırmak.

## İki farklı soru

- **Genel model:** Hiç görmediğim taş çizimini tanıyabilir miyim?
- **Özel model:** Bildiğim tek çizimi her konumda ve boyutta şaşmadan okuyabilir miyim?

İkinci soru daha kolaydır. Değişen yalnızca boyut, kenar yumuşatma, kare rengi ve vurgudur. Özel model başka temada kullanılırsa sonucu ölçülmemiştir.

## 1.920 kare neden 93 karedir?

Otuz eğitim tahtasında 1.920 kare vardır, ama birbirinden farklı olan yalnızca 93'tür. Boş karelerin payı %60'tır. Artırma, bu 93 görüntüden yeni görünümler üretir. Yeni bilgi üretmez.

## Sınıf dengesi

Doğal sıklıkla eğitimde ağın gördüğü karelerin %60'ı boş, yalnızca %1,4'ü beyaz vezir olurdu. Bunun yerine her epoch'ta her taş sınıfı 140, boş sınıf 240 kez çekilir:

`12 × 140 + 240 = 1.920`

Boş sınıfın payı taşlardan yüksektir, çünkü tahtada en sık o görülür ve yanlış bir hayalet taş konumu bozar. Aynı sınıfın farklı kareleri eşit sayıda kullanılır. Kayıp ayrıca ağırlıklandırılmaz. İki düzeltme birlikte aynı dengesizliği iki kez düzeltirdi.

## Küçük verinin sonuçları

- Eğitim doğruluğu hızla %100 olur. Bu ezber de olabilir.
- Tek doğrulama tahtası 64 karedir. Bir hata %1,6 eder, bundan küçük farklar görünmez.
- Şah sınıfında tek doğrulama karesi vardır. O sınıfın recall'u ya 0 ya 1 olur.

## Kendinizi sınayın

1. Neden hem örnekleme hem kayıp ağırlığı kullanılmadı?
2. Özel modelin bu temadaki başarısı başka bir temaya taşınır mı?

<details><summary>Yanıtlar</summary>

1. İkisi de az görülen sınıfın etkisini büyütür. Birlikte aşırı düzeltirler. 2. Ölçülmedi. Model yalnızca bu çizimi gördü, düşüş beklenir.
</details>

[Önceki ders](86_sablon_eslestirme.md) · [Sonraki ders](88_tohum_duyarliligi.md)
