# 81. Genel model ve özelleşmiş model

**Amaç:** Bir modelin kapsamını bilinçli olarak daraltmanın ne kazandırdığını ve neye mal olduğunu anlamak.

## Neden?

Model C, 15 gerçek tahtada taşların %76,9'unu doğru okudu ve hiçbir tahtayı eksiksiz okuyamadı. Neden yeni taş çizimleriydi. İki yol var:

| Yol | Hedef | Bedel |
|---|---|---|
| Genel model | Her tema ve taş çizimi | Çok çeşitli veri, uzun çalışma |
| Özelleşmiş model | Tek tema ve tek taş çizimi | Başka temada hiçbir güvence yok |

Bu fazda ikinci yolu hazırlıyoruz. Genel model korunur. Yeni ailenin adı `ChessVisionNetSpecialistV1` olacak ve Faz 8.4.2'de eğitilecek.

## Matematik: neden yüksek doğruluk şart?

Kare doğruluğu $p$ ve hatalar bağımsız olsaydı tam tahta olasılığı $p^{64}$ olurdu:

| Kare doğruluğu | $p^{64}$ |
|---:|---:|
| %99 | %52,6 |
| %99,9 | %93,8 |
| %99,99 | %99,4 |

Bağımsızlık gerçekte sağlanmaz: aynı taş her karede aynı hatayı üretir. Tablo ölçüm değil, ölçek duygusu veren bir hesaptır.

## Az görüntü, çok kare

Sabit bir temada bir taşın görüntüsü yalnızca sınıfa, zemin rengine ve kare boyutuna bağlıdır. Vurgusuz bir boyutta en çok $13 \times 2 = 26$ temel görüntü vardır. Tahta kenarındaki küçük piksel farkları sayıyı biraz artırır: referans ekranın 64 karesinden yalnızca 32'si birbirinden farklıdır. Yani 31 tahtanın 1.984 karesi, 1.984 farklı örnek **değildir**. Yeni bir pencere boyutu veya vurgu, aynı boyutta yeni bir konumdan daha çok bilgi ekler.

## Sık yapılan hatalar

- Özelleşmiş modelin sonucunu genel başarı diye sunmak.
- Kare sayısını çeşitlilik sanmak.
- Basit bir yöntemle (şablon eşleştirme) kıyaslamadan CNN eğitmek.

## Kendinizi sınayın

1. Aynı boyutta 100 konum daha toplamak neden az şey katar?
2. Özelleşmiş model başka bir temada iyi sonuç verirse bu beklenen bir özellik midir?

<details><summary>Yanıtlar</summary>

1. Karelerin çoğu daha önce görülen 26 görüntünün piksel piksel aynısıdır. 2. Hayır. Ölçülmüş bir güvence yoktur, rastlantı olabilir.
</details>

[Faz 8.4.1 raporu](faz_8_4_1_raporu.md) · [Sonraki ders](82_alfa_matlama.md)
