# Faz 11.1 · Rozetler, oyun sonu ve yardımlı kurtarma

27 Aralık 2026 · Sürüm 0.11.1

**Sonuç.** Bildirilen hata (`4. Qxf7#` sonrasında tahtanın onaylanmaması) çizilmiş görüntüyle üretildi, nedeni bulundu ve giderildi. **Gerçek ekranda doğrulanmadı.** Hatanın asıl ekran görüntüsü yoktu. Kesinleştirmek için bir deneme veya `S` ile alınmış bir teşhis kaydı gerekir.

| Kanıt türü | Kapsam |
|---|---|
| Gerçek ekrandan kayıt | Oturum dosyaları (hamle ve zaman, resim yok) |
| Üretildi | Özgün rozet şekilleri ve gerçek özel ağ ile aynı belirtiler |
| Otomatik sınandı | Aşağıdaki bütün davranışlar |
| Doğrulanmadı | Gerçek rozetin biçimi ve boyutu, düzeltmenin fiziksel ekrandaki sonucu |

![Rozetli mat, proje çizimleriyle](images/checkmate.png)

## Kök neden

Ağ her karede doğruydu. Reddeden, `crossing` denetimidir: durağan taş karesinin kenarına değmez, bu yüzden kenara değen her şey "havada tutulan taş" şüphesi doğurur. Rozet karenin köşesinde durur ve kenarı geçer. Tek şüpheli kare bütün tahtayı `UNSTABLE` yapar. Tutulan taş bırakılınca şüphe geçer, rozet ise mat ekranda durduğu sürece kalır.

| Aşama | Çizilmiş mat ekranında |
|---|---|
| Tahta ve ızgara bulma | Doğru |
| CNN | 64 karenin 64'ü doğru, şüpheli karelerde en düşük skor 1,000 |
| Skor eşiği | Ret yok |
| Kenar denetimi (`crossing`) | **Ret:** e8, e1 ve rozetin taştığı komşu kareler |
| Yer denetimi (`displaced`) | Yarıçapı 0,3 kare olan rozetlerde ek ret |
| Zamansal süzgeç | Şüphe bitmediği için hiç onay vermez |
| Yasal hamle ve takip | Hiç çağrılmadı |

Kırmızı şah vurgusu ve sarı son hamle vurgusu tek başına ret üretmedi.

**Gerçek ekrandan gelen kanıt.** Bildirilen maçın oturumunda `Nf6` 23:08:55'te onaylandı, sonraki onaylı tahta 23:09:13'te geri dönülünce geldi. Arada "açıklanamayan tahta" kaydı yoktur. Takip bir tahta alsaydı bunu yazardı, demek ki red görme katmanındadır. Başka maçlarda altı mat onaylanmıştı. Olası açıklama, tahtanın rozet çizilmeden önce onaylanmasıdır. Bu bir çıkarımdır, ölçülmedi.

## Çözüm

Eşikler değişmedi, ağ eğitilmedi. Zincire ayrı bir yol eklendi:

```text
şüpheli okuma ► rozet araması ► kare notları ► 500 ms durağanlık ► yasal hamlelerle karşılaştırma
                (live/overlay)   CLEAR / PARTLY / HIDDEN            (tracking/tracker.assist)
```

Bu yoldan gelen okuma hiçbir zaman `STABLE` veya `confirmed` olmaz. Ham okuma değiştirilmez.

### Rozet ayırma

Şüphe 200 ms sürerse çalışır. Karenin zemininden farklı pikseller bulunur, bilinen taş biçimi çıkarılır. Kalan parça küçük (en çok 0,62 kare) ve doluysa yabancı şekil sayılır. Renge ve ekran koordinatına bakılmaz. Sonra **aynı denetimler aynı eşiklerle**, şekli çıkarılmış bir kopyada yinelenir.

Tutulan taş bu yoldan geçemez: kaymış taşın bir yanında fazlalık, öbür yanında **boşluk** vardır. Taşın biçiminin %6'sından fazlası eksikse kare açıklanmamış (`HIDDEN`) kalır.

### Yasal hamleyle kurtarma

Bir hamle ancak şu koşulların hepsinde kabul edilir:

- Hamlenin değiştirdiği bütün kareler görünür ve sonuçla uyuşur.
- Yüksek skorla okunan hiçbir kare karşı çıkmaz.
- Bu sınavdan geçen tek sonuç odur.
- Açıklanamayan kare sayısı en çok 8'dir.
- Okuma en az 500 ms aynı kalmıştır.

İki hamlelik atlamalar bu yoldan kurtarılmaz. Stockfish'in önerisi hiçbir yerde kullanılmaz, rozetin rengi de matı göstermez. Hamle `assisted` diye etiketlenir (listede mor), PGN'e not düşülür. Geçmeyen adayın nedeni denetleyicide görünür.

## Oyun sonu

Mat, pat, yetersiz taş, 75 hamle ve beş tekrar yalnızca doğrulanmış hamlelerden hesaplanır. Sonuç paneli kazananı, sonucu ve son hamleyi gösterir. Öneriler silinir, motora soru gitmez. Bitmiş oyunda rozetin çıkması `GAME_OVER` durumunu bozmaz. Geri dönülünce analiz yeniden başlar.

## Arayüz

- Onaysız tahta "RAW READING, NOT CONFIRMED" başlığıyla, doğrulanmış tahtadan ayrı çizilir.
- Neden yazılır: `Suspected overlay on e8 e1`, `Low confidence on …`, `Moving piece detected near …`, `Board partially obstructed`, `Waiting for stable observations`.
- Kare denetimi ilk üç tahmini, entropiyi, skoru ve takılan denetimi gösterir.

## Teşhis kaydı

`S` tuşu, basıldığı anda `%LOCALAPPDATA%\ChessVision\live_snapshots` altına bir klasör yazar: ekran karesi, tahta, 64 kare, ilk üç tahmin, entropi, ret nedenleri, önceki doğrulanmış konum, değişen kareler ve aday hamlelerin elenme nedenleri. Kendiliğinden kayıt yapılmaz. `frame.png`, seçili alan yoksa **bütün ekranı** içerir. Paylaşmadan önce bakın.

```powershell
& $py -m chessvision live --diagnose "<klasör>"   # aynı hatayı ekransız yineler
```

## Ölçümler

Çizilmiş tahtalar ve `fine_tune_seed123`. Taşlar eğitim tahtalarından kesildiği için **bağımsız doğrulama değildir**.

| `track evaluate overlays --games 60`, tohum 2026 | Sonuç |
|---|---:|
| Rozetli rastgele mat, doğru hamle | 60 / 60 |
| Yanlış hamle | 0 |
| Hedefin 0,1–0,7 kare yanında tutulan taş, kabul edilen | 0 / 56 |

Geliştirme sırasında ayrı bir koşuda 105 / 105 ve 0 / 81 bulundu. Rozetler beş tahta boyutunda, iki yönde, 0,16–0,25 kare yarıçapla ve dört köşe yerleşimiyle çizildi. Resimsiz stres testinde (60 oyun) 278 yanlış okumanın 0'ı oyuna girdi.

| Kare başına tanıma süresi (ms, ortalama / p95) | Önce | Sonra |
|---|---:|---:|
| Durağan tahta | 3,9 / 4,0 | 4,1 / 4,1 |
| Normal hamleler | 10,8 / 57,6 | 11,0 / 54,9 |
| Sürükleme | 29,4 / 77,0 | 32,0 / 81,2 |
| Rozetli durağan tahta | 3,8 / 3,6 | 4,5 / 4,2 |

Aynı bilgisayarda art arda birer koşudur. Bir inceleme yaklaşık 18 ms sürer, durağan resimde bir kez yapılır. Yardımlı onay, normal onaydan yaklaşık yarım saniye geç gelir.

## Testler

697 test geçti, 1 test atlandı (fiziksel ekran testi, bilerek kapalı). Kapsam %98. 25 yeni test vardır, biri düzeltme kapalıyken hatanın geri geldiğini sabitler. Bir eski testin beklentisi genişletildi, çünkü `S` artık daha çok dosya yazar. `ruff` ve `pip check` temiz. Gerçek Stockfish testleri geçti.

## Bilinen sınırlar

- Gerçek rozetin görünüşü bilinmiyor. Hamlenin geldiği veya gittiği kareyi örten bir rozet, hamlenin kabulünü bilerek engeller.
- Hedef karenin tam ortasında yarım saniyeden uzun tutulan taş kabul edilebilir. Bu sınır eskiden de vardı.
- Uzun oklar ve büyük pencereler küçük şekil sayılmaz. Hamlenin kareleri açıksa ve en çok 8 kare belirsizse yine de çözülebilir.
- Yardım, başlamış bir oyun ister. Rozetli tahtadan yeni oyun başlatılamaz.

## Elle deneme

1. `start_engine.cmd` dosyasını açın. Yakalama kapalıdır.
2. Analiz tahtasında başlangıç konumunu kurun. `1`, `SPACE`, `STABLE` görününce `W`.
3. `e4 e5 Bc4 Nc6 Qh5 Nf6 Qxf7#` oynayın ve bir saniye bekleyin.
4. Beklenen: `GAME_OVER`, `CHECKMATE`, `White wins`, `Result: 1-0`. Son FEN `r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4`.
5. Bir hamle geri gidin. Tahta `Nf6` konumuna dönmeli, `6` sayfasında analiz yeniden çalışabilmelidir.
6. Olmazsa mat ekranı açıkken `S`'ye basın. Kayıt, hangi denetimin neden takıldığını gösterir.
