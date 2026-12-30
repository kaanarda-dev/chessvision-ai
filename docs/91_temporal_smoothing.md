# 91. Zamansal kararlılık

**Amaç:** Tek karelik bir okumayı ne zaman "onaylanmış konum" sayacağımıza karar vermek.

## Sorun

Taş sürüklenirken ağ yine bir yanıt verir. Çizilmiş 198 sürükleme görüntüsünde CNN, havadaki taşı 143 kez altındaki karede duruyor gibi okudu ve çoğu zaman yüksek Softmax verdi. Tek kareye bakan bir sistem bu ara konumları gerçek sanırdı.

## Kural

Bir okuma ancak şu koşulların hepsinde `STABLE` olur:

1. Aynı 64 sınıf en az **3 ardışık karede** okunur.
2. Bu okuma en az **150 ms** sürer.
3. Bu sürede tahtanın görüntüsü değişmez.
4. Hiçbir karede şüphe yoktur (düşük skor, kenarı aşan şekil, yerinde olmayan taş).

Hem kare sayısı hem süre gerekir. Yalnızca kare sayısı olsaydı 60 FPS'te 50 ms yeterdi. Yalnızca süre olsaydı donmuş bir akışta tek kare yeterdi.

30 FPS'te beklenen gecikme: 150 ms'den büyük ilk kare zamanı 5 / 30 = 166,7 ms. Çizilmiş dizilerde ortanca gecikme tam olarak bu değerdir.

## Durumlar

| Durum | Anlamı |
|---|---|
| SEARCHING | Tahta aranıyor |
| DETECTED | Tahta yeni bulundu, ilk okuma |
| ANALYZING | Okuma aynı, süre dolmadı |
| UNSTABLE | Görüntü değişiyor veya şüpheli kare var |
| STABLE | Onaylandı |
| LOST | Tahta kayboldu |
| PAUSED | Yakalama kapalı |

## Neden çoğunluk oyu kullanılmadı?

Son beş karenin en sık sınıfını almak gürültüyü azaltır ama iki konumu karıştırabilir. Taş f1'den c4'e giderken f1 eski, c4 yeni kareden gelirse tahtada iki fil belirir. Bu yüzden süzgeç **tahmini değiştirmez**, yalnızca ne zaman güvenileceğini söyler. Satranç kuralıyla sessiz düzeltme de yapılmaz.

## Bedeli

Süre uzarsa yanlış onay azalır, gecikme artar. 150 ms ve 3 kare başlangıç değeridir. `config.yaml` içindeki `live` bölümünden değiştirilebilir.

## Kendinizi sınayın

1. Kare vurgusu değişti ama sınıflar aynı kaldı. Durum neden STABLE kalabilir?
2. Taş bir karenin tam ortasında 1 saniye tutulursa ne olur?

<details><summary>Yanıtlar</summary>

1. Yeni kare yeniden okundu ve aynı sonuç şüphesiz çıktı, yani onay o anki görüntüye aittir. 2. Görüntü bırakılmış taştan ayırt edilemez, yanlış onay oluşur. Bu yöntemin bilinen sınırıdır.
</details>

[Önceki ders](90_real_time_inference.md) · [Sonraki ders](92_frame_processing.md)
