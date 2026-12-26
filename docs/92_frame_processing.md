# 92. Kare işleme ve kuyruklar

**Amaç:** Yakalama tanımadan hızlıysa hangi karenin işleneceğine karar vermek.

## Kuyruk neden kötü bir seçimdir?

Yakalama saniyede 60, tanıma 20 kare üretsin. Sınırsız kuyrukta her saniye 40 kare birikir. 10 saniye sonra 400 kare bekler ve ekranda 20 saniye eski tahta görünür. Hiçbir kare kaybolmamıştır ama sonuç işe yaramaz.

Çözüm tek gözlü posta kutusudur (`LatestFrame`): yeni kare, okunmamış eski karenin yerine geçer. Gecikme en çok bir işlem süresi kadar büyür, bellek sabit kalır. Hız ölçümünde GPU ile beş saniyede 185 kare böyle atlandı. Bu bir hata değil, tasarımdır.

## Üç iş parçacığı

| İş parçacığı | Görev |
|---|---|
| Yakalama | Ekran aygıtını açar, kullanır, kapatır |
| Tanıma | Modeli yükler, son kareyi işler |
| Ana | Pencereyi çizer, tuşları okur |

MSS aygıtı açıldığı iş parçacığında kullanılmalıdır, bu yüzden pencere aygıta dokunmaz.

## Değişmeyen kareyi yeniden okumamak

Her karede 64 kare için değişen piksel oranı bulunur:

$$ r_i = \frac{1}{|K_i|}\sum_{p\in K_i} \mathbf{1}\left[\max_c |I_t(p,c)-I_{ref}(p,c)| > 12\right] $$

Bütün $r_i \le 0{,}01$ ise CNN çalışmaz. Referans, bir önceki kare değil **son okunan** karedir. Yoksa yavaş bir değişim her adımda eşiğin altında kalıp hiç fark edilmezdi. 90 karelik durağan dizide CNN yalnızca 1 kez çalıştı.

Karelerin en az yarısı değiştiyse tahtanın yeri de baştan aranır. Eski kutu birkaç piksel kaymış tahtada da kabul görebildiği için yalnızca doğrulamak yetmez.

## Eskimiş sonuçlar

Bölge, yön, model veya durum değişince `epoch` sayacı artar. Eski sayaçla dönen sonuç çöpe gider. Böylece beyaz altta iken hesaplanan bir okuma, siyah altta seçildikten sonra ekrana çıkamaz.

## Kendinizi sınayın

1. Oynatma testleri neden posta kutusu kullanmaz?
2. Posta kutusunu 5 kare yapmak neyi değiştirir?

<details><summary>Yanıtlar</summary>

1. Hangi karenin atlanacağı makine hızına bağlıdır. Test her kareyi sabit zamanla vererek tekrarlanabilir olur. 2. Gecikmeyi beş işlem süresine kadar çıkarır, doğruluğa katkı vermez.
</details>

[Önceki ders](91_temporal_smoothing.md) · [Sonraki ders](93_gpu_inference.md)
