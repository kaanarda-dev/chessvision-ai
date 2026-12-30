# 83. İnsan onaylı veri toplama

**Amaç:** Etiketin nereden geldiğini ve yanlış etiketin nasıl yakalandığını görmek.

## Etiketin kaynağı

Etiket modelden gelmez. FEN yasal mı diye `python-chess` ile denetlenir, 64 sınıf adı FEN ve yön bilgisinden türetilir. Model tahmini etiket olsaydı model kendi hatasını öğrenirdi.

```text
görüntü ─► sınır ─► 64 kare ─┐
                             ├─► karşılaştır ─► insan onayı ─► kabul
FEN + yön ─► 64 etiket ──────┘
```

## Üç savunma

1. **Uyarı.** Program karede taş görünüp görünmediğine ve parlaklığına bakar. FEN ile çelişen kare kırmızı olur. Uyarı etiketi değiştirmez.
2. **İki basamaklı onay.** İlk V etiketleri gösterir, ikincisi onaylar. Uyarı varsa bir V daha gerekir. Görüntü, sınır, yön veya FEN değişirse onay sıfırlanır.
3. **Çelişki denetimi.** Piksel piksel aynı iki kare farklı etiket taşıyorsa `validate` bunu bildirir. Şah ile vezirin yeri karışmış bir FEN yasaldır ve uyarıdan geçer, bu denetimde yakalanır.

## Değişmez kayıt

Kabul edilen dosyaların üzerine yazılmaz. Düzeltme yeni bir revizyon üretir. Geri alma yalnızca günlüğe "geri çekildi" kaydı ekler. Güncel durum, günlüğün baştan oynatılmasıyla bulunur. Böylece hangi etiketin ne zaman değiştiği her zaman görülebilir.

## Sık yapılan hatalar

- Uyarı çıkmadığı için etiketi doğru saymak. Uyarı taş türünü bilmez.
- Tahtayı çevirip yön bilgisini değiştirmemek.
- İmleç, ok veya sürüklenen taş varken görüntü almak.

## Kendinizi sınayın

1. Beyaz at ile beyaz filin yeri karışırsa ilk savunma bunu yakalar mı?
2. Geri alma dosyayı neden silmez?

<details><summary>Yanıtlar</summary>

1. Hayır. İkisi de dolu ve açık renklidir. İnsan bakışı veya çelişki denetimi gerekir. 2. Kaydın geçmişi korunur ve numara yeniden kullanılmaz.
</details>

[Önceki ders](82_alfa_matlama.md) · [Sonraki ders](84_konum_duzeyinde_bolme.md)
