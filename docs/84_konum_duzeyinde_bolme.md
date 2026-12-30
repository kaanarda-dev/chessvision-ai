# 84. Konum düzeyinde bölme ve yinelenen kareler

**Amaç:** Tek temalı bir veride sızıntının ne olduğunu ve neyin sızıntı olmadan da kaçınılmaz olduğunu ayırmak.

## Bölme sırası

1. Aynı konumu veya aynı oyunu paylaşan tahtalar tek grupta toplanır.
2. Gruplar, tohum ve konum kimliğinin SHA-256 özetine göre sıralanır.
3. Grupların %20'si doğrulamaya gider. Her kategoride en az bir grup eğitimde kalır.
4. Artırma yalnızca bundan sonra ve yalnızca eğitim karelerinde çalışır.

`final` amaçlı oturumlar test bölümüdür. Aynı konum veya oyun iki amaçta birden kabul edilmez.

## Kaçınılmaz ortaklık

Sabit temada aynı boyuttaki beyaz at, her konumda aynı piksellerdir. Konumlar ayrılsa bile **kareler** ortak olur. Bu yüzden rapor iki sayıyı ayrı verir:

- kaynak yalıtımı: ortak konum, oyun ve görüntü sayısı, sıfır olmalıdır,
- `squares_also_in_train`: eğitimde birebir bulunan doğrulama ve test kareleri, yüksek çıkması beklenir.

İkinci sayı yüksekse başarı "bu boyutta bu görüntüleri tanıyor" demektir. Daha anlamlı ölçüm için son oturumu eğitimde kullanılmamış bir pencere boyutunda toplayın.

## Yinelenenler

Eğitimde aynı kare bir kez saklanır, kaç kez geçtiği `occurrences` alanında durur. Doğrulama ve testte 64 karenin tamamı kalır, çünkü tam tahta ölçümü bütün kareleri ister. Yakın benzerler silinmez, bildirilir.

## Sık yapılan hatalar

- Kareleri rastgele bölmek. Aynı tahta iki bölüme düşer.
- Artırılmış görüntü sayısını veri çeşitliliği olarak bildirmek.
- Test bölümünü ayar seçmek için açmak.

## Kendinizi sınayın

1. Kaynak yalıtımı sıfırken doğrulama karelerinin çoğu neden eğitimde bulunabilir?
2. Doğrulamada tekrarlar neden silinmez?

<details><summary>Yanıtlar</summary>

1. Taş görüntüsü konuma bağlı değildir, sabit temada piksel piksel aynıdır. 2. Tahta başına 64 kare gerekir, yoksa tam tahta doğruluğu hesaplanamaz.
</details>

[Önceki ders](83_insan_onayli_veri_toplama.md) · [Sonraki ders](85_transfer_ogrenme_ve_ince_ayar.md)
