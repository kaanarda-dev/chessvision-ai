# 108. Hata kurtarma ve stres testi

**Amaç:** "Çalışıyor" demek yerine nerede bozulduğunu ölçmek.

## Kurtarma basamakları

| Sorun | Program ne yapar? | Siz ne yaparsınız? |
|---|---|---|
| Tek konum kaçtı | Tek açıklama varsa bulur, turuncu işaretler | Kontrol edin |
| Birkaç açıklama var | Listeler | `J`, `ENTER` |
| Çok konum kaçtı | `DESYNCHRONIZED`, son geçerli konumu korur | Bilinen bir konuma dönün, FEN girin veya `Y Y` |
| Uzun oyunda hızlı gezinme | Bilinen konumları tanır | Önce PGN'i `I` ile alın, bütün konumlar bilinir |
| Yön yanlış | "Press O" der | `O` |

## Bilinen gerçekle karşılaştırma

Stres testi rastgele yasal oyunlar üretir ve doğru yanıtı bilir. Takip yalnızca taş yerleşimlerini görür. Araya 13 tür hata sokulur: yinelenen kare, geç kare, yanlış taş, eksik şah, kaçan konum, geri alma, dal ve diğerleri. Kabul edilen **her** geçişin bütün hamle yolu ve altı FEN alanı gerçekle karşılaştırılır.

```powershell
.\.venv\Scripts\python.exe -m chessvision track evaluate stress --games 40
```

200 oyun, 15.775 yarım hamle:

- 24.209 kabul edilen geçişin 24.199'u doğru.
- 10 yanlışın 8'i, bilerek 3–6 yarım hamle atlatılan yerlerde kısa ve yasal ama yanlış bir açıklamadır. Kalan 2'si aynı yerleşimin başka bir tekrarını seçmektir.
- 899 yanlış okumanın hiçbiri oyunu değiştirmedi.

Sıfır hata görmeyi beklemek yanlış olurdu. Bu 10 durumda doğru yanıt resimlerde yoktu.

## Testin bulduğu gerçek hata

İlk koşu birinci saniyede çöktü. python-chess'in süzgeçli hamle üreticisi, geçerken alma hamlesini istenmeyen karelerde de verebiliyordu. Elle yazılmış senaryoların hiçbiri bunu denememişti. Rastgele test, düşünmediğiniz durumu dener.

## Adil bir test için

- Aynı tohum aynı oyunları verir, hata yeniden üretilebilir.
- Nadir hamleler (rok, geçerken alma, terfi) ağırlıklandırılır, yoksa hiç oluşmayabilir.
- Yanlış kabulden sonra takip doğru yola alınır, tek hata yüz hata gibi sayılmaz. Bu düzeltme raporda belirtilir.

## Kendinizi sınayın

1. Neden rastgele oyunlar gerçek oyunların yerini tutmaz?
2. `accepted and correct` tek başına neden yetmez?

<details><summary>Yanıtlar</summary>

1. Rastgele oyunlarda taşlar anlamsız dolaşır, tekrar ve değişim sıklığı farklıdır. Gerçek ekranın görsel hataları da yoktur. 2. Hiç kabul etmeyen bir program da yanlış yapmaz. Açıklanamayan ve sorulan durumları da saymak gerekir.
</details>

[Önceki ders](107_gercek_zamanli_takip_tasarimi.md) · [Faz 10 raporu](faz_10_raporu.md) · [Sonraki ders](109_satranc_motoru_nedir.md)
