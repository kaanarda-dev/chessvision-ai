# 72. Model kalibrasyonu

Bir model 0,80 güvenle verdiği tahminlerin yaklaşık %80'inde haklıysa **kalibredir**. Kalibrasyon doğruluktan ayrı bir özelliktir. Kötü bir model kalibre olabilir, iyi bir model aşırı güvenli olabilir.

## ECE (Expected Calibration Error)

Tahminler güvene göre $M = 15$ eşit genişlikte kutuya ayrılır:

$$ECE = \sum_{m=1}^{M} \frac{|B_m|}{N}\,\bigl|\text{doğruluk}(B_m) - \text{güven}(B_m)\bigr|$$

Elle örnek: 100 tahminin 60'ı 0,95 ortalama güvenli ve %90 doğru, 40'ı 0,70 güvenli ve %50 doğru olsun. $ECE = 0{,}6 \cdot 0{,}05 + 0{,}4 \cdot 0{,}20 = 0{,}11$.

## Brier skoru

$$Brier = \frac{1}{N}\sum_i \sum_{k=1}^{13} (p_{ik} - y_{ik})^2$$

$y$, doğru sınıfta 1 olan vektördür. Değer 0 (kusursuz) ile 2 arasındadır. Hem doğruluğu hem güveni birlikte cezalandırır.

## Ölçüm (D4)

| | A | B | C |
|---|---:|---:|---:|
| ECE, bütün kareler | 0,0547 | 0,0402 | 0,0123 |
| ECE, dolu kareler | 0,1976 | 0,1454 | 0,0447 |
| Brier, bütün kareler | 0,1424 | 0,1217 | 0,0758 |
| Brier, dolu kareler | 0,5136 | 0,4389 | 0,2734 |

Karelerin %72,3'ü boştur ve model onları neredeyse kusursuz bilir. Bu kolay kareler ECE'yi küçültür. C için dolu karelerde değer 3,6 kat büyüktür. Bu yüzden iki değer de raporlanır.

Güvenilirlik diyagramında C'nin noktaları köşegenin biraz altındadır. Örneğin 0,87 ile 0,93 arasındaki 390 dolu karede ortalama güven 0,902, gerçek doğruluk 0,828'dir. Bu **aşırı güvendir**.

## Düzeltilebilir mi?

Evet, örneğin sıcaklık ölçekleme logitleri tek bir $T$ sayısına böler. Bu fazda **yapılmadı**. $T$'yi D4'te seçip D4'te ölçmek sonucu şişirirdi. Ayrı bir kalibrasyon kümesi gerekir.

## Sık yapılan hatalar

- Küçük ECE'yi yüksek doğruluk sanmak.
- Az örnekli kutulara anlam yüklemek. C'de en düşük dolu kutuda yalnızca 10 kare var.
- Kutu sayısını yazmamak. ECE kutu sayısına bağlıdır.

## Kendinizi sınayın

1. Her tahmine 0,60 güven veren ve %60 doğru olan modelin ECE değeri nedir?
2. Sıcaklık ölçekleme doğruluğu değiştirir mi?

<details><summary>Yanıtlar</summary>

1. Sıfır, ama model yine de zayıftır. 2. Hayır. Bütün logitler aynı pozitif sayıya bölünür ve sıralama korunur.
</details>

[Sonraki ders: Tam tahta doğruluğu](73_exact_board_accuracy.md)
