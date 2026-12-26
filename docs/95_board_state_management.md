# 95. Tahta durumunu yönetmek

**Amaç:** Ekranda eski bir konumu güncel gibi göstermemek.

## Dört ayrı tahta

| Alan | İçerik |
|---|---|
| `raw` | Bu karenin ham okuması, yanlış olabilir |
| `candidate` | Onay bekleyen okuma |
| `last_stable` | Son onaylanan konum ve zamanı |
| `previous_stable` | Ondan önceki konum |

`confirmed` ayrı bir alan değil, hesaplanan bir özelliktir: durum `STABLE` ise `last_stable`, değilse `None`. Böylece "onaylı ama eski" bir değer yanlışlıkla okunamaz.

## Tahtayı bulmak ve izlemek

Tam arama bu görüntülerde yaklaşık 16 ms, eski kutuyu doğrulama yaklaşık 0,6 ms sürdü. Bu yüzden önce kutu doğrulanır. Tahtanın büyük bölümü değişmişse veya sekizden çok karenin kenarında yabancı renk varsa kutu kaymış olabilir, tam arama yapılır.

Kaydırma deneyinde CNN 640 pikselde 10 piksellik hatada bile hatasızdı, şablon eşleştirme ise 3 pikselde bozulmaya başladı (960 karede 20 hata). Doğru kutu en çok şablon için önemlidir.

## Kayıp ve bayatlama

Tahta kaybolunca okuma hemen silinir. Son konum 1,5 saniye boyunca gri ve "OLD POSITION, NOT CURRENT" yazısıyla görünür, sonra unutulur. Yeniden bulunan tahta baştan onaylanır.

## Yön

Görüntüden 64 kare **görsel sırayla** okunur. Hangi karenin e4 olduğu, altta hangi rengin durduğuna bağlıdır. Bunu `O` tuşuyla kullanıcı belirler. Yazılım yönü kendisinin anladığını iddia etmez. Yön değişince bütün kare adları ve onaylar geçersiz olur.

## Kendi penceremizi okumamak

Pencerede çizilen tahta da bir satranç tahtasıdır, algılayıcı onu bulabilir. Windows'un `SetWindowDisplayAffinity` işlevi pencereyi yakalamanın dışında tutar. Yalnızca yakalama açıkken etkindir. Bunun gerçek ekranda çalıştığı elle doğrulanmalıdır.

## Kendinizi sınayın

1. Neden `last_stable` silinmek yerine bir süre saklanır?
2. Tahta 1 saniye kaybolup aynı konumla dönerse neden hemen onaylanmaz?

<details><summary>Yanıtlar</summary>

1. Hangi karelerin değiştiğini göstermek ve kısa kesintide kullanıcıya bağlam vermek için. 2. Arada hamle yapılmış ve geri alınmış olabilir, ayrıca kutu yeni bulundu. Onay yalnızca yeni kanıta dayanır.
</details>

[Önceki ders](94_latency_ve_fps.md) · [Sonraki ders](96_real_time_error_analysis.md)
