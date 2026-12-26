# 29 · Geometrik dönüşümler

Bir 64 × 64 görüntüde iki piksellik kayma, kenarın %3,125'i kadardır. Hücrelerin küçük konum hatalarına karşı duyarlılığını incelemek için bu tür kaymalar yararlıdır. Dikey yansıtma veya büyük açılı döndürme, masaüstündeki bir satranç karesini temsil etmeyebilir.

## Noktanın yeni konumu

Merkez c = (31,5, 31,5) ve özgün nokta p olsun. Döndürme matrisi R, ölçek s ve kayma t ile yeni nokta p′ = c + sR(p − c) + t olur. Döndürme kapalıyken p = (40, 20), s = 1,04 ve t = (1, 0) için p′ = (41,34, 19,54) bulunur.

Çıktı pikselleri tam sayılı adreslerdedir. **İnterpolasyon**, kesirli bir konuma karşılık gelen renk değerini komşulardan hesaplar. Tek boyutta 80 ve 120 arasındaki yolun dörtte birinde 0,75 × 80 + 0,25 × 120 = 90 elde edilir. İki doğrultudaki doğrusal hesap bilineer interpolasyondur.

## Kenarlar ve silüet

Geometrik işlemler tek bir afin matriste birleştirilir. Bu sayede aynı piksel tekrar tekrar örneklenmez. Yeni açılan alanlar çerçevedeki RGB kanallarının medyanlarıyla doldurulur. Yöntem komşu kareleri tahmin etmez. Dokulu kenarlarda düz bir şerit oluşabilir. Kırpma benzetimi iki komşu kenardan birer piksel eksilmiş gibi 63 × 63 alanı yeniden örnekler.

Taş maskesi de aynı matrisle taşınır. Beklenen alan yaklaşık s² × A olduğundan korunan oran A′ / (s² × A) olarak ölçülür. %99,5 altındaki oranlar veya kenara ulaşan belirgin silüetler denemeyi geçemez. Bu oran taşın tanınacağını kanıtlamaz.

**Pilot örneği.** Beyaz atın LOCALIZATION görünümünde yatay kayma +1 piksel, ölçek 1,04065 ve tahmini korunan alan %99,945 oldu. `gallery/white_knight.png` içinde birinci ve beşinci sütunları karşılaştırın.

[Fotometrik dönüşümler](30_fotometrik_donusumler.md)
