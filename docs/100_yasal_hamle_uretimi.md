# 100. Yasal hamle üretimi

**Amaç:** "Bu hamle yasal mı?" sorusunun nasıl yanıtlandığını görmek.

## İki aşama

1. **Sözde yasal hamleler:** taşın hareket kuralına uyanlar. At L çizer, fil taşa çarpana kadar gider.
2. **Yasallık:** hamleden sonra kendi şahı tehdit altında kalmayanlar.

```text
hamleler ← []
her sözde yasal h için:
    tahtanın kopyasında h'yi oyna
    kendi şahın tehdit altında değilse hamleler ← hamleler + h
```

python-chess bunu daha hızlı yapar. Açmazdaki taşları ve şah çeken taşları önceden bitboard ile bulur, böylece çoğu hamleyi oynamadan karar verir.

## Açmaz örneği

```text
4k3/4r3/8/8/8/8/4N3/4K3 w
```

`e2`'deki at oynarsa `e1`'deki şah kaleye açılır. Atın hiçbir hamlesi yasal değildir. Ağ bu atı başka karede "görse" bile takip hamleyi kabul etmez. Testlerde bu konum vardır.

## Özel kurallar

| Kural | Koşul |
|---|---|
| Rok | Haklar sürüyor, ara kareler boş, şah şahtayken, tehdit altındaki kareden geçerek veya oraya varacak biçimde yapılamaz |
| Geçerken alma | Yalnızca rakip piyon az önce iki kare ilerlediyse |
| Terfi | Son sıraya varan piyon dört taştan birine dönüşür, dört ayrı hamledir |

## Neden kendimiz yazmadık?

Hamle üretimi bilinen, çok sınanmış bir problemdir. Hatalı bir kural sessizce yanlış oyun üretir. python-chess projede zaten vardı. Kendi motorumuz B aşamasının konusudur.

## Kendinizi sınayın

1. Başlangıçta kaç yasal hamle vardır?
2. Şah çekilmişken rok yapılabilir mi? Kale tehdit altındayken?

<details><summary>Yanıtlar</summary>

1. 16 piyon ve 4 at hamlesi, toplam 20. 2. Şahtayken yapılamaz. Yalnızca kalenin tehdit altında olması engel değildir.
</details>

[Önceki ders](99_uci_san_pgn.md) · [Sonraki ders](101_hamle_tanima.md)
