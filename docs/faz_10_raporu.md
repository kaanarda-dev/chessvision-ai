# Faz 10 · Oyun takibi, yasal hamle tanıma ve FEN

26 Aralık 2026 · Sürüm 0.10.0

**Sonuç.** Canlı pencere artık onaylı tahtaları satranç kurallarıyla birbirine bağlar: hamleyi bulur, tam FEN üretir, geçmişi ve dalları tutar, PGN verir. Yapay olarak bozulmuş 200 rastgele oyunda kabul edilen 24.209 geçişin 24.199'u bilinen gerçekle aynıydı.

**Sonradan eklenen gözlem.** Proje sahibi takibi gerçek bir analiz tahtasında gösterdi: ardışık 20 yarım hamle, iki tarafın roku, doğru son FEN, dallar, geri gitme, yön değişimi ve yeniden eşitleme. İlk dizide kurtarılan hamle, reddedilen tahta ve eşitleme kaybı 0, takip gecikmesi yaklaşık 1,17 ms. Tek gösterimdir, genel doğruluk garantisi değildir.

**Ölçülmeyen.** Fiziksel ekranda sistematik doğruluk ölçümü yapılmadı. Rastgele oyun ölçümü resim kullanmaz. Resimli ölçüm, eğitim tahtalarının taşlarıyla çizilmiş görüntülere aittir.

| Kanıt türü | Kapsam |
|---|---|
| Uygulandı ve otomatik sınandı | Aşağıdaki bütün işlevler |
| Çevrimdışı ölçüldü | Doğruluk, süre, pencere yükü |
| Proje sahibi elle gözledi (yalnızca Faz 9) | Tanıma, ardışık hamleler, hızlı gezinme, rok, sekme değişimi, kaybolma ve geri gelme. Ön gözlemdir, sayım yoktur |
| Proje sahibi elle gösterdi (Faz 10) | Yukarıdaki tek gösterim |
| Doğrulanmadı | Farklı oyun, tema ve ekranlarda takip, panoya kopyalama ve dosya pencerelerinin elle kullanımı |

![Takip sayfası, proje çizimleriyle](images/tracking.png)

## Mimari

```text
yakalama ► tanıma ► BoardState.confirmed ► sınırlı kuyruk ► Tracker ► Snapshot ► pencere
 (Faz 9, değişmedi)                          (yeni iş parçacığı)
```

| Dosya (`src/chessvision/tracking/`) | Görev |
|---|---|
| `board_converter.py` | 64 sınıf ile taş yerleşimi arasında dönüşüm, yön burada biter |
| `fen_manager.py` | Altı alan, bilinmeyenler, doğrulama |
| `move_detector.py`, `recovery.py` | Tek hamle, sınırlı iki hamle ve dal araması |
| `game_state.py` | Yalnızca büyüyen oyun ağacı |
| `tracker.py` | Durum makinesi, saat ve ekrandan bağımsız |
| `service.py` | İş parçacığı ve sınırlı kuyruk |
| `session.py`, `pgn_exporter.py` | Yerel oturum, PGN alma ve verme |
| `view.py`, `panel.py`, `inspector.py` | Sayfalar, tuşlar, adım adım oynatma |
| `stress.py`, `evaluation.py`, `cli.py` | Ölçümler ve `chessvision track` |

Ağ eğitilmedi, ağırlık dosyaları değişmedi. Motor analizi, hamle önerisi ve fare denetimi yoktur.

## Durum makinesi

On iki durum iki bağımsız bilgiden hesaplanır: görsel durum (Faz 9) ve oyun ile tahtanın uyumu.

| Durum | Anlamı |
|---|---|
| UNINITIALIZED, WAITING_FOR_BOARD, WAITING_FOR_STABILITY | Tahta veya kararlı okuma yok |
| POSITION_RECOGNIZED | Tahta okundu, oyun başlatılmadı |
| TRACKING, MOVE_DETECTED | Oyun tahtaya uyuyor, az önce hamle bulundu |
| RECOVERING, DESYNCHRONIZED | Açıklanamayan tahta, 800 ms'den kısa ve uzun |
| AMBIGUOUS | Birden çok yasal açıklama, kullanıcı seçer |
| BOARD_LOST, PAUSED | Tahta görünmüyor veya yakalama kapalı, oyun korunur |
| GAME_OVER | Mat, pat veya yetersiz taş |

## Hamle bulma

Son doğrulanmış konumun yasal hamleleri kopya tahtada oynanır, sonuç 64 kareyle karşılaştırılır. Değişen kareler yalnızca aday eler. Rok, geçerken alma ve dört terfi için ayrı kod yoktur, hepsi aynı yoldan bulunur.

Öncelik: aynı konum, tek yasal hamle, bir adım geri, bilinen konum, kaçan tek konum veya yeni dal, soru, bekleme. Daha zayıf açıklamalar gizlenmez, denetleyicide görünür.

## FEN

- Resimden yalnızca taş yerleşimi okunur ve ayrı satırda gösterilir.
- Standart başlangıçtan veya tam FEN'den başlayan oyunda altı alan da hamlelerden hesaplanır.
- Oyun ortasında başlanırsa bilinmeyen alanlar `?` kalır ve "NOT COMPLETE" yazar. Tıklayarak tamamlanır.
- Geçerken alma karesi yalnızca yasal bir alma varsa yazılır.
- Eksik FEN kopyalanmak istenirse yalnızca taş yerleşimi verilir ve bu söylenir.

## Geçmiş, oturum ve PGN

Her hamle numara, renk, kalkış, varış, taş, alınan taş, terfi, UCI, SAN, önceki ve sonraki FEN, zaman, kare numarası, kaynak (görüldü, kurtarıldı, içe aktarıldı) ve doğrulama bilgisini tutar. Geri dönüp başka hamle oynamak yeni dal açar, eski dal silinmez.

Oturumlar `%LOCALAPPDATA%\ChessVision\sessions` klasöründedir, resim içermez, açılırken her hamle yeniden doğrulanır. Kaydedilmemiş hamle varsa pencere kapanırken oturum aynı klasöre kaydedilir. PGN dosyaları `exports` alt klasörüne yazılır. Oyuncu adı ve tarih uydurulmaz.

## Doğruluk

### Rastgele oyunlar, resimsiz

`track evaluate stress`, tohum 2026, 200 oyun, 15.775 yarım hamle, hamle başına %25 hata olasılığı, 13 hata türü. 75 kısa rok, 32 uzun rok, 30 geçerken alma ve dört türde 172 terfi içerir.

| Sonuç | Sayı |
|---|---:|
| Gösterilen gerçek konum | 27.091 |
| Kabul edilen geçiş | 24.209 |
| Bunlardan tam yolu ve FEN'i doğru | 24.199 |
| Kısa ama yanlış açıklama kabulü | 8 |
| Aynı yerleşimin başka tekrarını seçme | 2 |
| Kullanıcıya sorulan | 4 |
| Açıklanamayan gerçek konum | 264 |
| Gösterilen yanlış okuma | 899 |
| Oyuna giren yanlış okuma | 0 |

10 yanlış kabulün hepsi birden çok konumun atlandığı veya oyunda tekrarlanan bir yerleşime dönüldüğü yerlerdedir. Ölçüm aracı bunlardan sonra takibi doğru yola alır, yoksa tek hata sonrakilerde de sayılırdı. Açıklanamayanlar, bilerek 3–6 yarım hamle atlatıldığında beklenen davranıştır.

Hatasız 20 oyunluk otomatik testte bütün hamleler doğru bulunur.

### Resimden FEN'e bütün zincir

`track evaluate drawn --games 8`: çizilmiş tahta, algılayıcı, `fine_tune_seed123`, zamansal süzgeç ve takip. 488 konumun 488'i onaylandı ve altı FEN alanı da doğruydu. Oyunların yarısı siyah alttan çizildi. Taşlar eğitim tahtalarından kesildiği için **bağımsız doğrulama değildir**. Animasyon ve imleç yoktur.

## Hız

| | Ortanca | p95 | En kötü |
|---|---:|---:|---:|
| Tek hamle kararı (25.588) | 0,54 ms | 1,02 ms | 17,5 ms |
| Kurtarma araması (1.151) | 3,40 ms | 12,2 ms | 27,9 ms |
| Kurtarmada uygulanan hamle | 28 | 45 | 58 |

Ortanca 5 ms hedefi karşılandı. Kurtarma 20.000 hamle ve 50 ms ile sınırlıdır.

**Pencerede yük.** Bellekten 60 kare/s, 0,4 saniyede bir hamle, RTX 4050. Altışar saniyelik 12 koşu dönüşümlü yapıldı. Değerler dört koşunun ortancası ve aralığıdır.

| | Takip yok | Takip, tanıma sayfası | Takip, takip sayfası |
|---|---:|---:|---:|
| Tanıma (1/s) | 53,1 (52,5–57,5) | 52,3 (49,9–53,3) | 53,4 (50,9–57,4) |
| Pencere (kare/s) | 21,5 | 21,5 | 21,4 |
| Değişen kareden sonuca (ms) | 54,3 (36,5–60,9) | 56,0 (53,7–60,9) | 70,0 (40,0–84,3) |
| Bunun model bölümü (ms) | 25,8 (11,4–35,1) | 27,5 (24,4–29,8) | 44,2 (14,3–58,7) |
| İşlemci çekirdeği | 1,7 | 1,8 | 1,6 |

Tanıma ve pencere hızında ölçülebilir kayıp yoktur. Takip sayfasındaki uzun süre model bölümünden gelir ve koşular arasında çok oynar. GPU saat hızından geldiği düşünülüyor, kanıtlanmadı. Bütün koşularda bellek 1,06–1,11 GB'dı ve takipten bağımsız biçimde koşu başına birkaç MB arttı. Takip kuyruğunda kayıp olmadı.

Bu tanıma hızı Faz 9'daki 23,2 ile karşılaştırılamaz. Orada her kare farklı konumdu.

## Arayüz

| Sayfa | İçerik |
|---|---|
| `1` Tanıma | Faz 9 ekranı, üstte kısa takip durumu |
| `2` Takip | Canlı giriş, görülen tahta, doğrulanmış tahta, hamleler, FEN, durum |
| `3` Denetleyici | Önceki ve görülen tahta, değişen kareler, her adayın elenme nedeni |
| `4` Tuşlar | Bütün kısayollar |
| `5` Oturumlar | Kayıtlı oturumlar ve uyumsuzluklar |

Yeni tuşlar: `W` yeni oyun, `I` FEN veya PGN alma, `U` FEN kopyalama, `E` PGN verme, `Y Y` görülen tahtayı kabul, `J` ve `ENTER` seçim, `,` ve `.` geriye bakma, `A` kaydetme, `0 0` sıfırlama. Eski tuşların görevi değişmedi.

![Denetleyici, proje çizimleriyle](images/tracking_inspector.png)

## Testler

605 test geçti, 1 test atlandı (fiziksel ekran testi, bilerek kapalı). Kapsam %98. 74 yeni test vardır, eski testler değiştirilmedi. `ruff check`, `ruff format --check` ve `pip check` temiz. Stres testi, yazım sırasında gerçek bir çökmeyi buldu ve düzeltildi ([108. ders](108_hata_kurtarma_ve_stres_testi.md)).

## Bilinen sınırlar

- Üç veya daha çok yarım hamle kaçarsa çoğu zaman `DESYNCHRONIZED` olur. Nadiren kısa ve yanlış bir açıklama bulunur ve turuncu görünür.
- Aynı görünen iki konum arasındaki atlama görülemez.
- Yanlış karede uzun süre tutulan taş yasal bir hamleye denk gelirse kabul edilir. Taş bırakılınca doğru hamle yeni dal olarak eklenir, yanlış dal silinmez.
- 75 hamle ve beş tekrar kuralı bildirilmez (0.11.1'de eklendi).
- Başlangıç alanları ilk hamleden sonra tıklanarak doldurulamaz, tam FEN `I` ile girilir.
- Takip, tanımanın tek yeşil-krem temasına bağlıdır.

## Elle deneme

1. `start_live.cmd` dosyasını açın. Yakalama kapalı açılır.
2. Analiz tahtasında başlangıç konumunu kurun. Canlı maçta kullanmayın.
3. `SPACE`, ardından `STABLE` görünce `W`. Takip sayfası açılır.
4. 20 hamle oynayın. Hamle listesini karşılaştırın, yanlış ve kaçanları sayın.
5. Üç hamle geri gidin, ileri gelin. Sonra geri dönüp başka hamle oynayın.
6. Sekme değiştirip geri dönün. Oyun durmalı.
7. Uzun bir oyunun ortasına atlayın. `DESYNCHRONIZED` beklenir. PGN'i `I` ile alıp yeniden deneyin.
8. Rok, geçerken alma ve terfi yapın. `3` ile kararları inceleyin.
9. `E` ile PGN alın, analiz tahtasında açıp karşılaştırın.

## Faz 11 için hazır olan

Motorun ihtiyacı olan tek girdi vardır: `Snapshot.position.full_fen`. Alan eksikse `None` döner, motor çağrılmamalıdır. Bu giriş Faz 11'de kullanıldı ([rapor](faz_11_raporu.md)). Motor FEN'in yanında hamleleri de alır.

## Yeniden üretme

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m chessvision track inspect                     # hazır hikâyeler
& $py -m chessvision track evaluate stress
& $py -m chessvision track evaluate drawn --games 8    # yerel tema verisi gerekir
& $py -m chessvision track evaluate overhead           # kısa süre pencere açar, ekranı okumaz
```

Raporlar `%LOCALAPPDATA%\ChessVision\specialist\tracking_reports` klasörüne yazılır.

Dersler: [97](97_tahta_gosterimi_ve_koordinatlar.md) · [98](98_fen.md) · [99](99_uci_san_pgn.md) · [100](100_yasal_hamle_uretimi.md) · [101](101_hamle_tanima.md) · [102](102_durum_makineleri_ve_zaman.md) · [103](103_belirsizlik_ve_esitleme.md) · [104](104_arama_agaci_karmasikligi.md) · [105](105_gecmis_agaci_ve_geri_alma.md) · [106](106_goruntu_isleme_ve_sembolik_yapay_zeka.md) · [107](107_gercek_zamanli_takip_tasarimi.md) · [108](108_hata_kurtarma_ve_stres_testi.md)
