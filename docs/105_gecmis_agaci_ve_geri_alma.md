# 105. Geçmiş ağacı ve geri alma

**Amaç:** Hamle listesini neden dizi değil ağaç olarak tuttuğumuzu anlamak.

## Dizinin sorunu

Kullanıcı üç hamle geri gelip başka hamle oynarsa dizi eski üç hamleyi siler. Biz hiçbir şeyi silmek istemiyoruz.

```text
başlangıç ── e4 ── e5 ─┬─ Nf3 ── Nc6      (eski dal)
                       └─ Bc4 ── Nf6 ◄    (şimdiki konum)
```

Her düğüm değişmez bir kayıttır: ebeveyn, doğrulanmış konum, hamle ayrıntısı. İşlemler:

| Olay | Ağaçta |
|---|---|
| Yeni hamle | Yeni çocuk düğüm |
| Geri alma | İşaretçi ebeveyne gider, düğüm eklenmez |
| İleri alma | İşaretçi var olan çocuğa gider |
| Atlama | İşaretçi başka düğüme gider |
| Yeni dal | İkinci çocuk |
| Yeni oyun | Yeni kök, eski oyun durur |

Kod: [`GameTree`](../src/chessvision/tracking/game_state.py).

## Hızlı bulma

"Bu yerleşimi daha önce gördük mü?" sorusu her onaylı tahtada sorulur. Ağacı dolaşmak $O(n)$ olurdu. `places` sözlüğü yerleşimden düğümlere gider, arama ortalama $O(1)$'dir. Hızlı gezinme bu yüzden ucuzdur.

## İki imleç

- **Doğrulanmış konum** yalnızca tahtadan gelen kanıtla veya sizin açık komutunuzla değişir.
- **Bakış imleci** (`,` ve `.` tuşları) ekranda eski konumu gösterir, oyuna dokunmaz.

## Oturum dosyası

`A` tuşu ağacı JSON olarak `%LOCALAPPDATA%\ChessVision\sessions` klasörüne yazar. Resim içermez. Açılırken her hamle yeniden oynatılır. Bir FEN bile tutmazsa dosya reddedilir ve açık oyun bozulmaz.

## Kendinizi sınayın

1. Aynı hamle geri alınıp yeniden oynanırsa kaç düğüm eklenir?
2. `places` neden bir düğüm değil, liste tutar?

<details><summary>Yanıtlar</summary>

1. Sıfır, var olan çocuk bulunur. 2. Aynı yerleşim oyunda birden çok kez oluşabilir.
</details>

[Önceki ders](104_arama_agaci_karmasikligi.md) · [Sonraki ders](106_goruntu_isleme_ve_sembolik_yapay_zeka.md)
