# 122. Gerçek zamanlı bütünleştirme

**Amaç:** Dört yavaş işi tek pencerede birbirini bozmadan çalıştırmak.

## Bütün hat

```text
yakalama ─► tanıma (GPU) ─► takip ─► doğrulanmış konum ─► motor (CPU) ─► pencere
   30/s        CNN            <1 ms      yalnız kararlıysa     1 s            ~20-30/s
```

Her ok "en yenisini al" kuralıyla çalışır, hiçbir aşama öncekini bekletmez.

## Kaynak paylaşımı

| Kaynak | Kim ister? | Karar |
|---|---|---|
| GPU | CNN | Motor GPU kullanmaz |
| İşlemci | Motor, algılama, çizim | 4 iş parçacığı, **normalin altında** süreç önceliği |
| Bellek | Motor tablosu | 256 MiB, elle değişir |

Öncelik düşürmek motoru boş bir bilgisayarda yavaşlatmaz. Yalnızca işlemci doluyken sıra önce pencereye verilir. Ölçülen etki [Faz 11 raporundadır](faz_11_raporu.md).

i5-12450H işlemcide 4 hızlı (P) ve 4 verimli (E) çekirdek, toplam 12 mantıksal işlemci vardır. İş parçacığını iki katına çıkarmak hızı iki katına çıkarmaz: P çekirdeğin ikinci parçacığı aynı birimleri paylaşır, E çekirdek yavaştır, dizüstünde ısı saat hızını düşürür. Amdahl yasası da eklenir:

$$ S(n) = \frac{1}{(1-p) + p/n} $$

Üstelik daha çok düğüm, aynı oranda daha derin arama demek değildir.

## Ne zaman analiz edilmez?

| Takip durumu | Analiz |
|---|---|
| `TRACKING`, `MOVE_DETECTED` | Evet |
| `WAITING_FOR_STABILITY`, `BOARD_LOST` | Hayır, satırlar gizlenir |
| `AMBIGUOUS`, `DESYNCHRONIZED`, `RECOVERING` | Hayır |
| FEN eksik | Hayır, eksik alan söylenir |
| Yakalama kapalı, oyun uyumlu | Evet |

Taş hareket ederken eski önerinin ekranda kalması en tehlikeli hatadır. Kullanıcı onu yeni konumun önerisi sanır. Bu yüzden "eski ama belki doğru" yerine **boş** gösterilir.

## Bağımsız sınama

Her katman tek başına sınanır: puan dönüşümü motorsuz, servis sahte motorla, motor yerelde gerçek dosyayla, bütün hat çizilmiş görüntülerle. Fiziksel ekranla bütünleşik deneme ise ayrıdır ve elle yapılır. Birinin geçmesi diğerini kanıtlamaz.

## Kendinizi sınayın

1. İşin %90’ı paralel ise 6 parçacıkla en çok kaç kat hız beklenir?
2. Motor penceresi kapalıyken arama neden sürmez?

<details><summary>Yanıtlar</summary>

1. $1/(0{,}1 + 0{,}9/6) = 4$ kat. 2. Görünmeyen bir sonuç için işlemci harcanmaz ve kullanıcı farkında olmadan analiz çalışmaz.
</details>

[Önceki ders](121_analiz_onbellegi.md) · [Faz 11 raporu](faz_11_raporu.md)
