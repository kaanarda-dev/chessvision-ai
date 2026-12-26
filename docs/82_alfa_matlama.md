# 82. Alfa matlama ile taşı zeminden ayırma

**Amaç:** İki ekran görüntüsünden bir taşın saydamlık haritasını hesaplamak ve bunu veri artırmada kullanmak.

## Denklem

Ekrandaki her piksel, taş rengi $F$ ile zemin rengi $B$ arasında bir karışımdır:

$$I = \alpha F + (1-\alpha) B$$

Tek görüntüde $\alpha$ ve $F$ birlikte bilinmez. Aynı taş açık ve koyu karede görünürse iki denklem vardır. Farkları alınınca $F$ düşer:

$$I_1 - I_2 = (1-\alpha)(B_1 - B_2)$$

$$1-\alpha = \frac{(I_1-I_2)\cdot(B_1-B_2)}{\lVert B_1-B_2\rVert^2}$$

Üç renk kanalı olduğundan en küçük kareler çözümü kullanılır. $\alpha$ bulununca $F$ yerine koyularak çıkar. Kod: `matte`, `src/chessvision/specialist/squares.py`.

## Referanstaki sonuç

Zeminler düzdür: açık kare RGB (235, 236, 208), koyu kare RGB (115, 149, 82). Piyon, at, fil ve kale iki zeminde de vardır, bu sekiz sınıfın matı çıkarıldı. Başlangıç konumunda her şah ve vezir **tek renkte** durur. Bu dört sınıf için ikinci zemin toplanmalıdır. Program eksik zemini tahmin etmez.

## Güvenlik denetimi

Denklem tutmuyorsa (dokulu zemin, kayma, farklı çizim) hata artar. Karelerin %1'inden çoğunda hata 12 gri düzeyini geçerse sonuç reddedilir.

## Nerede kullanılır?

Mat, taşı ölçülmüş bir vurgu rengine veya öteki kare rengine yerleştirir. Yalnızca eğitim kareleri için ve yalnızca aynı taş çizimiyle yapılır. Vurgu rengi de toplanan görüntülerden ölçülür. Görüntü yoksa vurgu artırması çalışmaz.

## Sık yapılan hatalar

- Farklı boyuttaki iki kareyi eşleştirmek.
- Üretilen kareyi yeni bir gözlem gibi saymak.
- Doğrulama karelerine mat uygulamak.

## Kendinizi sınayın

1. $B_1 = B_2$ olursa ne olur?
2. Şah neden referanstan matlanamadı?

<details><summary>Yanıtlar</summary>

1. Payda sıfırlanır, $\alpha$ belirlenemez. 2. Her şah tek zemin renginde görünür, ikinci denklem yoktur.
</details>

[Önceki ders](81_ozellesmis_model.md) · [Sonraki ders](83_insan_onayli_veri_toplama.md)
