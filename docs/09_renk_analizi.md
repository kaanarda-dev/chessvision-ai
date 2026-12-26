# 9. Renk analizi ve dayanıklı örnekleme

Taşların bulunduğu bir tahtada hücrenin tam ortası çoğu zaman taşı gösterir. Arka planı tahmin etmek için her hücrede yatay ve dikey kenar uzunluğunun %12, %21, %79 ve %88'ine karşılık gelen konumları eşleştiririz. Böylece hücre başına 4 × 4 = 16 nokta elde ederiz.

![Altı sentetik hücre üzerinde sarı örnekleme noktaları](images/sampling.png)

Sarı noktalar örnekleri gösterir. Bazıları taşlara denk gelse bile geriye kalanlar arka plan bilgisi sağlayabilir. Bu çizim ders için büyütülmüştür. Uygulama bu noktaları özgün kareye çizmez.

## Medyanın avantajı

Tek kanaldan [98, 99, 100, 101, 250] ölçümlerini alalım. Ortalama 129,6, medyan 100 olur. Son ölçüm beyaz bir taşa denk geldiyse medyan arka planı daha iyi temsil eder. `color_analyzer.analyze` her renk kanalında ayrı medyan hesaplar. Örneklerin çoğu örtülürse bu yöntem de yanılabilir.

## İki arka plan rengini bulmak

Satır ve sütun indislerini sıfırdan başlatın. (satır + sütun) mod 2 değeri hücreleri 32'şer elemanlı iki gruba ayırır. Her grubun renk medyanını hesaplamak, açık ve koyu renkleri her görüntüde yeniden tahmin etmemizi sağlar. Açık hücrenin hangi köşede olduğunu önceden bilmemiz gerekmez.

En büyük kanal farkı 5 düzeyin altındaysa iki grubu güvenle ayırmak zordur. Aksi durumda hücre, beklenen renge diğer renkten daha yakın olmalı ve hata en fazla maks(4, 0,32 × kontrast) olmalıdır. 64 hücrenin 60'ı uyuyorsa renk puanı 60/64 = 0,9375 olur.

## Dış sınır kontrolü

12 × 12 bir dama deseninin içinden 8 × 8 bir alan seçersek içerideki renk düzeni kusursuz olabilir. Kod, kutunun dışına çeyrek hücre kadar çıkarak desenin devam edip etmediğini araştırır. Ayrıca en az uyum gösteren dış satır veya sütunu ölçer. Böylece bir hücre kaymış adaylar elenebilir.

**Alıştırma.** Aynı tohumla taş sayısını 0, 16 ve 32 yapın. `diagnostic_scores["alternating"]` değerindeki değişimi inceleyin. Görüntü üreticisinin kullandığı şekiller gerçek satranç yazılımlarındaki bütün taş tasarımlarını temsil etmez.

[Sonraki ders — Güven skoru](10_guven_skoru.md)
