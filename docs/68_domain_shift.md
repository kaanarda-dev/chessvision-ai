# 68. Alan kayması (domain shift)

Alan kayması, modelin kullanıldığı verinin eğitim verisinden farklı bir dağılımdan gelmesidir. Model aynı, soru aynı, ama görüntüler artık eğitimdekilere benzemez.

## Matematik

Eğitimde görüntü ve etiketler $P_{eğitim}(x, y)$ dağılımından gelir, kullanımda $P_{hedef}(x, y)$ dağılımından. Eğitim yalnızca ilk dağılımdaki beklenen kaybı küçültür. İki dağılım farklıysa düşük doğrulama kaybı hedefte düşük kayıp demek değildir.

Bizim durumumuz **ortak değişken kaymasıdır** (covariate shift): $P(x)$ değişir, $P(y \mid x)$ değişmez. Yeni çizimdeki at hâlâ attır, sadece başka görünür.

## Dört alanlı deney

İki etkeni ayrı ayrı değiştirdik:

| | Bilinen tema | Yeni tema |
|---|---|---|
| **Bilinen taş stili** | D1 | D3 |
| **Yeni taş stili** | D2 | D4 |

Aynı 200 konum dört alanda da çizildi. Çözünürlük, yön, ölçek, kenarlık ve kaydırma eşleşen dört tahtada aynıdır. Bu yüzden D1 ile D2 arasındaki fark yalnızca taş çiziminden gelir.

- Stil etkisi: $D2 - D1$
- Tema etkisi: $D3 - D1$
- Etkileşim: $D4 - D2 - D3 + D1$. Sıfırsa iki etki basitçe toplanıyor demektir.

## Ölçüm

Model C için dolu kare doğruluğu:

| Etki | Yüzde puanı | %95 aralık |
|---|---:|---:|
| Stil | −17,8 | −19,9; −15,8 |
| Tema | 0,0 | 0,0; 0,0 |
| Etkileşim | −0,6 | −1,6; 0,5 |

Tema değişince hiç hata çıkmadı. Kaybın tamamı taş çiziminden geliyor.

Tema aralığının sıfır genişlikte olması "kesin sıfır" demek değildir. Hiç hata gözlenmediği için bootstrap'ın çoğaltacağı bir değişkenlik yoktur.

## Sık yapılan hatalar

- **İki şeyi birden değiştirmek.** Yalnızca D4 ölçülseydi düşüşün nedeni bilinmezdi.
- **Doğrulama başarısını genel başarı saymak.** Aynı model D1'de %100, D2'de %82,2 yaptı.
- **Bir kaymaya dayanıklılığı hepsine genellemek.** Yeni temalar sorun olmadı, ama gerçek ekranlardaki sıkıştırma ve hamle vurgusu ölçülmedi.

## Kendinizi sınayın

1. D3 ile D4 karşılaştırması neyi ölçer?
2. Etkileşim −10 puan çıksaydı ne anlama gelirdi?

<details><summary>Yanıtlar</summary>

1. Yeni temalarda taş stilinin etkisini. 2. İki kayma birlikteyken, ayrı ayrı etkilerinin toplamından 10 puan fazla kaybettiriyor demek olurdu.
</details>

[Sonraki ders: Görülmemiş stile genelleme](69_unseen_style_generalization.md)
