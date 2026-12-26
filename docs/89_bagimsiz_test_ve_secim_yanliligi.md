# 89. Bağımsız test ve seçim yanlılığı

**Amaç:** Son ölçümün neden bir kez yapıldığını ve on tahtanın neyi kanıtlayamayacağını hesaplamak.

## Seçim yanlılığı

Altı modelden test sonucu en yüksek olanı seçersek, bildirilen sayı hem beceriyi hem şansı içerir. Modeller gerçekte eşit olsa bile en büyük sayı ortalamanın üstündedir. Bu yüzden sıra şöyledir:

1. Protokol yazılır ve SHA-256 özetiyle dondurulur.
2. Altı eğitim tamamlanır.
3. Seçim yalnızca doğrulamayla yapılır ve dondurulur.
4. On tahta bir kez açılır, **bütün** yöntemler aynı anda ölçülür.
5. Sonuç ne olursa olsun seçim değişmez.

## Kural nasıl uygulanır?

Program açılıştan önce bütün dondurulmuş dosyaları denetler. Bozuk bir dosya böylece tek hakkı harcamaz. Ardından erişimi veri imzasıyla bir kayıt defterine yazar ve ancak o zaman ilk test pikselini okur. İkinci çağrı saklanan sonucu gösterir. Aynı veriyle yeni bir deney başlatmak da reddedilir.

## On tahta neyi gösterebilir?

Hedef eksiksiz tahta için %95'tir. On tahtanın onu da doğru olsa bile, gerçek oranı `p` olan bir yöntem bu sonucu `p¹⁰` olasılıkla verir:

| Gerçek oran | 10 / 10 görme olasılığı |
|---:|---:|
| %95 | %60 |
| %90 | %35 |
| %75 | %6 |

Yani 10 / 10, %75'lik bir yöntemi ancak güçlükle dışlar. %95 güvenle "en az %95" diyebilmek için hatasız en az 59 tahta gerekir, çünkü `0,95⁵⁹ ≈ 0,049`.

Kare için de durum benzerdir. 640 karede sıfır hata, kareler bağımsız olsaydı hata oranının %95 güvenle yaklaşık `3 / 640 = %0,47`'nin altında olduğunu söylerdi. Kareler bağımsız değildir, aynı taş aynı piksellerdir. Gerçek kanıt bundan zayıftır.

## Sık yapılan hatalar

- Sonucu görüp "bir tohum daha" denemek.
- Test hatalarına bakarak artırma ayarlamak.
- Sıfır hatayı sıfır hata olasılığı saymak.

## Kendinizi sınayın

1. Altı koşunun hepsini aynı ölçümde raporlamak neden seçim yanlılığı yaratmaz?
2. Sonuçları gördükten sonra veri eklenip model yeniden eğitilirse bu on tahta ne olur?

<details><summary>Yanıtlar</summary>

1. Aday önceden belirlidir, diğer sayılar seçim için kullanılmaz. 2. Kararı etkiledikleri için bağımsız sayılmazlar. Yeni son ölçüm tahtaları gerekir.
</details>

[Önceki ders](88_tohum_duyarliligi.md) · [Sonraki ders](90_real_time_inference.md) · [Faz 8.4.2 raporu](faz_8_4_2_raporu.md)
