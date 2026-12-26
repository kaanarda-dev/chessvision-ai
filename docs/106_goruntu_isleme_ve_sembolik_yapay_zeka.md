# 106. Görüntü işleme ile sembolik yapay zekâyı birleştirmek

**Amaç:** Öğrenen ağ ile yazılmış kuralların iş bölümünü görmek.

| | CNN | Satranç kuralları |
|---|---|---|
| Bilginin kaynağı | Örnekler | İnsan yazdı |
| Girdi | Pikseller | Semboller |
| Hata biçimi | Yanılabilir, emin görünebilir | Girdi doğruysa yanılmaz |
| Yapamadığı | Sırayı, geçmişi bilmek | Resmi okumak |

## Kural bir süzgeçtir

Ağ bir kareyi $\varepsilon$ olasılıkla yanlış okusa ve hatalar bağımsız olsa 64 karenin hepsinin doğru olma olasılığı

$$ P = (1-\varepsilon)^{64} $$

olurdu. $\varepsilon = 0{,}001$ için bile $P \approx 0{,}938$'dir. Kurallar yanlış okumaların çoğunu durdurur, çünkü rastgele bir hata nadiren yasal bir hamleye denk gelir. Stres ölçümünde gösterilen 899 yanlış okumanın hiçbiri oyuna girmedi. Bunlar yapay hatalardır: yanlış taş, eksik taş, eksik şah. Gerçek ağın hataları farklı dağılabilir.

## Süzgecin geçirdiği hata

Sürüklenen taş yanlış karede uzun süre tutulursa ve o hamle yasalsa, kural onu yakalayamaz. Hem ağ hem kural "olabilir" der. Taş başka kareye bırakılınca eski konumdan yeni dal bulunur, yanlış hamle dal olarak kalır.

## Tek yönlü akış

```text
pikseller ► CNN ► onaylı 64 sınıf ► kurallar ► doğrulanmış oyun
                        │                          │
                        └──── fark gösterilir ◄────┘
```

Kurallar ağın çıktısını **değiştirmez**. İki sebebi vardır: hatayı görünür tutmak ve iki parçayı ayrı ayrı sınayabilmek. Takip testleri hiç resim kullanmaz, ağ testleri hiç kural kullanmaz.

## Kendinizi sınayın

1. $\varepsilon = 0{,}01$ olsaydı $P$ kaç olurdu?
2. Kuralları eğitim kaybına katmak ne kazandırır, ne kaybettirir?

<details><summary>Yanıtlar</summary>

1. $0{,}99^{64} \approx 0{,}526$. 2. Ağ yasal konumlara yönelir, ama yasa dışı kurulmuş eğitim konumlarını da yasal görmeye başlar ve hatası gizlenir.
</details>

[Önceki ders](105_gecmis_agaci_ve_geri_alma.md) · [Sonraki ders](107_gercek_zamanli_takip_tasarimi.md)
