# 107. Gerçek zamanlı takip tasarımı

**Amaç:** Yeni bir işi, mevcut hızı bozmadan sisteme eklemek.

## Dört iş parçacığı

```text
yakalama ► tek gözlü kutu ► tanıma ► sınırlı kuyruk ► takip ► Snapshot ► pencere
          (eski kare atılır)        (konum atlanmaz)
```

İki kutu bilerek farklıdır. Tanıma için yalnızca **en yeni** kare önemlidir, eskisi atılır. Takip için **her onaylı konum** önemlidir, çünkü atlanan konum kaçan hamledir. Bu yüzden 64 yerlik bir kuyruk vardır. Aynı tahta kuyruğa bir kez girer.

## Kural: tanıma beklemez

`feed()` yalnızca kuyruğa ekler. Kuyruk doluysa en eskisi atılır ve sayılır (`dropped`). Kurtarma araması uzun sürse bile kamera tarafı etkilenmez.

## Paylaşılan veri değişmez

Pencere `Tracker` nesnesine dokunmaz. Her değişiklikten sonra yeni ve değişmez bir `Snapshot` yayımlanır. Python'da tek bir referans ataması bölünmez olduğu için pencere ya eskisini ya yenisini görür, yarısını göremez. Kullanıcı komutları da takip iş parçacığında çalışır, iki yerden aynı anda değişiklik olmaz.

## Ölçüm

| | Ortanca | p95 | En kötü |
|---|---:|---:|---:|
| Tek hamle kararı | 0,54 ms | 1,02 ms | 17,5 ms |
| Kurtarma araması | 3,40 ms | 12,2 ms | 27,9 ms |

Hedef ortanca 5 ms'nin altıydı. En kötü değerler işletim sisteminin araya girmesini de içerir. Pencere açıkken tanıma hızı takiple ve takipsiz aynı aralıkta kaldı ([rapor](faz_10_raporu.md)).

**Ölçüm tuzağı.** İlk karşılaştırmada takip uçtan uca süreyi 20 ms artırmış göründü. Koşular dönüşümlü yinelenince model süresinin takipsizken de 11–35 ms arasında oynadığı görüldü. GPU boştayken saat hızını düşürür. Tek bir çift ölçümden sonuç çıkarmamak gerekir.

## Kendinizi sınayın

1. Takip kuyruğu yerine `LatestFrame` kullanılsaydı ne olurdu?
2. Pencere neden `tracker.tree`'yi doğrudan okumamalı?

<details><summary>Yanıtlar</summary>

1. Hızlı gezinmede ara konumlar kaybolur, kurtarma ve belirsizlik artardı. 2. Okuma sırasında takip düğüm ekleyebilir, tutarsız bir durum görülebilirdi.
</details>

[Önceki ders](106_goruntu_isleme_ve_sembolik_yapay_zeka.md) · [Sonraki ders](108_hata_kurtarma_ve_stres_testi.md)
