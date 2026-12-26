# 22 · Etiketleme

**Referans gerçeklik** (ground truth), bir örneğin doğruluğunu sınamak için kullandığımız güvenilir bilgidir. Burada iki referans vardır. Satranç konumu taşın kimliğini, çizici ise tahtanın kesin sınırlarını verir. Bu ayrım, konum bulma hatalarını temiz eğitim örneklerinden uzak tutar.

## Tek bir karenin izini sürmek

800 × 800 piksellik tahtanın etrafında 6 piksellik bir kenarlık olsun. Her hücrenin genişliği 100 pikseldir. Beyaz alttayken e2, sıfırdan başlayan satır 6 ve sütun 4'tedir. Görüntüde x aralığı [406, 506), y aralığı [606, 706) olur. Sağ ve alt uçlar sonraki hücreye aittir.

`GridExtractor` bu hücreyi e2 olarak adlandırır. `board.piece_at(chess.parse_square("e2"))` başlangıçta P sembolüne karşılık gelen taşı döndürür. Merkezi kayıt P'yi 1 numaralı beyaz piyona dönüştürür. Siyah alttayken aynı e2, satır 1 ve sütun 3'e geçer. Etiketi değişmez.

| Kimlik | Sınıf | FEN | Türkçe |
|---:|---|---|---|
| 0 | empty | boşluk sayısının parçası | Boş |
| 1 | white_pawn | P | Beyaz piyon |
| 2 | white_knight | N | Beyaz at |
| 3 | white_bishop | B | Beyaz fil |
| 4 | white_rook | R | Beyaz kale |
| 5 | white_queen | Q | Beyaz vezir |
| 6 | white_king | K | Beyaz şah |
| 7 | black_pawn | p | Siyah piyon |
| 8 | black_knight | n | Siyah at |
| 9 | black_bishop | b | Siyah fil |
| 10 | black_rook | r | Siyah kale |
| 11 | black_queen | q | Siyah vezir |
| 12 | black_king | k | Siyah şah |

Bu tablo sözleşme sürümü 1.0'dır. Klasörlerin alfabetik sırasından kimlik üretmeyin.

## İki ayrı kontrol

Çizici sayısal kare indekslerini kullanır. Etiketleyici ızgaranın cebirsel adresinden konumu sorgular. Testler, başlangıçtaki 64 kareyi önceden bilinen bir dizilimle iki yönde de karşılaştırır. Silüetin kesilmediği ve dolu hücrede yeterli ön plan bulunduğu ayrıca denetlenir.

Gerçek bir görüntüde doğru FEN'i kullanıcının sağlaması gerekir. FEN'in kurallara uygun olması tek başına o ekranla eşleştiğini kanıtlamaz. Görsel onay bu yüzden gereklidir.

[Sonraki ders · Eğitim, doğrulama ve test](23_train_validation_test.md)
