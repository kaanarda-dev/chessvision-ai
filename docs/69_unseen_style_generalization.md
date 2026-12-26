# 69. Görülmemiş stile genelleme

Bir modelin "atı tanıması" iki farklı şey olabilir. Ya bütün atlarda ortak olan biçimi öğrenmiştir, ya da eğitimde gördüğü beş at çizimini ezberlemiştir. Bilinen stillerle test etmek ikisini ayıramaz.

## Neden yeni çizim gerekti?

Üç model de eğitimde beş stilin hepsini gördü. Var olan bir stili sonradan ayırmak işe yaramaz, çünkü ağırlıklar onu zaten taşır. Bu yüzden modeller değişmeden beş yeni stil çizildi:

| Stil | Fikir | Kenar kalınlığı |
|---|---|---:|
| `monolith` | Düz kenarlı en yalın geometri | 5 |
| `heritage` | Tornalanmış klasik profil, bilezikler, basamaklı taban | 6 |
| `contour` | Çok kalın çevre çizgisi, bodur gövde | 19 |
| `cutout` | Kıl payı kenar, ayrıntılar saydam boşluk | 4 |
| `signal` | Yuvarlak uçlu çizgiler, gövdeden ayrı taban çubuğu | 8 |

Kenar kalınlığı 400 piksellik çizim alanındadır. Eğitim stillerinde 6 ile 10 arasındadır.

![Bilinen ve yeni taş stilleri](images/phase_8_2_styles.png)

Taş renkleri bilerek eğitimdekiyle aynı bırakıldı. Böylece stil etkisi **şekli** ölçer. Farklı taş renkleri bu fazda sınanmadı.

## Kurallar

1. Çizimler tahmin görülmeden kesinleşti ve özetleri veriye yazıldı.
2. Veri dondurulduktan sonra çizim değişirse doğrulama komutu hata verir.
3. Yeni stiller eğitim üretecinin listesine eklenmedi. Eklenseydi aynı tohum artık aynı pilotu üretmezdi.

## Ölçüm (model C, D4, dolu kare)

| Stil | Dolu kare | Tam tahta |
|---|---:|---:|
| `heritage` | %98,8 | %80,0 |
| `cutout` | %85,5 | %17,5 |
| `monolith` | %83,1 | %2,5 |
| `signal` | %78,2 | %7,5 |
| `contour` | %63,1 | %2,5 |

En iyi ve en kötü stil arasında 35,7 puan var. "Yeni stilde %81,6" cümlesi bu yüzden eksiktir. Başarı, yeni çizimin eskilere ne kadar benzediğine bağlı görünüyor. `heritage` ayrıntı ve taban bakımından eğitim stillerine en yakın olandır. Bu bir gözlemdir, benzerlik ayrıca ölçülmedi.

## Sık yapılan hatalar

- **Renk değiştirip "yeni stil" demek.** Silüet aynı kalır.
- **Kötü sonuçtan sonra çizimi düzeltmek.** O andan sonra ölçüm bağımsız değildir.
- **Yalnızca ortalamayı yazmak.** Ortalama, hiç çalışmayan bir stili gizler.

## Kendinizi sınayın

1. `heritage` sonucu tek başına raporlansaydı okuyucu ne sanırdı?
2. Bu beş stil artık yeni bir model için bağımsız test midir?

<details><summary>Yanıtlar</summary>

1. Modelin yeni stilleri neredeyse çözdüğünü. 2. Eğitim kararları bu sonuçlara bakılarak verilirse hayır. O zaman yeni stiller gerekir.
</details>

[Sonraki ders: Modelin dayanıklılığı](70_model_robustness.md)
