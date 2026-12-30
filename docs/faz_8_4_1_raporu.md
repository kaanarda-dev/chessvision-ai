# Faz 8.4.1 · Özelleşmiş veri kümesi hazırlığı

26 Aralık 2026 · Sürüm 0.8.0 (yayımlanmamış ek)

**Sonuç.** Tek tema ve tek taş çizimi için veri toplama aracı, konum planı, denetimli depo ve eğitim hazırlığı tamamlandı. **Durum:** veri toplandı ve `specialist_v1_7341191cc44c` sürümü üretildi (`training_ready: true`). 16 gerçek tahta var: 5 eğitim, 1 doğrulama, 10 son ölçüm. 25 eğitim konumu çizildi. Yeni model eğitilmedi, ChessVisionNetV1 ve önceki veriler değişmedi.

## Kapsam

Özelleşmiş model çevrimdışı eğitim, kullanıcının verdiği görüntüler, bitmiş oyunların incelenmesi ve izinli ortamlar içindir. Araç satranç sitesiyle etkileşmez, fare veya klavye yönetmez, hamle önermez.

## Referans çözümlemesi

Dosya `reference.png`, 752×752 PNG.

| Ölçüm | Değer |
|---|---|
| Tahta kutusu | x 0, y 1, 744×744 piksel |
| Kenar boşluğu | sol 0, üst 1, sağ 8, alt 7 piksel |
| Kare | 93×93 piksel, 64 karenin hepsinde |
| Algılayıcı | Aynı kutu, IoU 1,0, puan 0,996 |
| Açık kare RGB | 235, 236, 208 |
| Koyu kare RGB | 115, 149, 82 |
| Boş karede kanal standart sapması | 0,0 |
| Sınıf | 13 / 13, etiket uyarısı 0 |
| Farklı kare | 64 karenin 32'si |

| Sınıf | Kaplama | Kutu (piksel) | Merkez kayması | Kontrast açık / koyu |
|---|---:|---|---|---|
| Beyaz piyon | %25,7 | 52,5×69 | −0,25, 3 | −62 / 35 |
| Beyaz at | %45,3 | 76,5×74 | −0,25, 0,5 | −49 / 49 |
| Beyaz fil | %27,5 | 75×75 | 0, 0 | −76 / 19 |
| Beyaz kale | %33,6 | 59×69 | 0, 3 | −70 / 27 |
| Beyaz vezir | %41,4 | 81×75 | 0, 0 | −89 / yok |
| Beyaz şah | %42,9 | 77×75 | 0, 0 | yok / 30 |
| Siyah piyon | %25,7 | 52,5×69 | −0,25, 3 | −172 / −76 |
| Siyah at | %45,3 | 76,5×74 | −0,25, 0,5 | −179 / −82 |
| Siyah fil | %27,5 | 75×75 | 0, 0 | −167 / −72 |
| Siyah kale | %33,8 | 59×69 | 0, 3 | −168 / −72 |
| Siyah vezir | %40,8 | 81×75 | 0, 0 | yok / −78 |
| Siyah şah | %43,3 | 77×75 | 0, 0 | −171 / yok |

Kontrast, siluetin ortalama parlaklığı ile zemin arasındaki farktır. Beyaz taşlar açık karede siyah dış çizgi yüzünden zeminden koyu çıkar. Şah ve vezirler yalnızca tek kare renginde görünür. Diğer sekiz taş sınıfının saydamlık haritası [iki zeminden](82_alfa_matlama.md) hesaplandı.

**Bağımsızlık.** Bu görüntünün kareleri Faz 8.3'teki `boards_13` ile neredeyse aynıdır (ortalama fark 0,0005 gri düzeyi). Yani yeni bir gözlem değildir. Referans eğitime girerse `boards_13` özelleşmiş model için bağımsız sayılamaz. Tek ekran görüntüsü genelleme hakkında bir şey göstermez.

## Tanılama: Model C referansta

| | Doğru |
|---|---:|
| Dolu kare | 27 / 32 |
| Boş kare | 32 / 32 |
| Tüm kareler | 59 / 64 (%92,2) |
| Tam tahta | Hayır |

| Kare | Gerçek | Tahmin | Güven | Gerçeğin olasılığı |
|---|---|---|---:|---:|
| d8 | siyah vezir | siyah at | 0,612 | 0,383 |
| e8 | siyah şah | siyah piyon | 0,568 | 0,069 |
| b1 | beyaz at | beyaz vezir | 0,593 | 0,165 |
| e1 | beyaz şah | beyaz piyon | 0,924 | 0,002 |
| g1 | beyaz at | beyaz fil | 0,247 | 0,189 |

Ortalama güven doğrularda 0,983, yanlışlarda 0,589. Bu bir tanılamadır, başarı ölçümü değildir. Model değişmedi.

## Specialist Dataset Studio

`python -m chessvision specialist collect` hazır durumda açılır, yakalama kapalıdır.

| Tuş | İşlev | Tuş | İşlev |
|---|---|---|---|
| SPACE | Seçili alanın bir görüntüsünü al | V | Etiketleri incele, onayla |
| R | Alanı seç | ENTER | Onaylanan tahtayı kabul et |
| L | Dosya aç | DELETE | Önizlemeyi reddet |
| F | FEN gir | U | Bu oturumun son kabulünü geri al |
| P | PGN aç, `,` ve `.` ile hamle seç | TAB | Kare etiketini FEN harfiyle düzelt |
| T | Sıradaki planlı konum | B, M | Sınır kaynağı, elle sınır |
| S | Başlangıç konumu | oklar, + − | Sınırı 1 piksel oynat |
| O | Yönü çevir | C | Kategori |
| G | Izgara | I, K | Kabul edilenlere bak, düzelt |
| E | Veri kümesi üret | Q, Q | Çık (iki kez basılır) |

Pencere tahtayı, sınırı, 8×8 ızgarayı, koordinatları, beklenen etiketleri, seçili kareyi, FEN'i, yönü, boyutu, kontrol listesini, sınıf kapsamını ve ilk eksiği gösterir. Kırpılmış tahta, yasa dışı FEN, birebir yinelenen tahta, onaysız kabul ve Studio penceresinin altında kalan alan reddedilir.

## Konum planı

31 eğitim, 10 son ölçüm konumu. Hepsi `python-chess` ile doğrulandı ve üretilen PGN dosyasından aynı FEN'e ulaşıldı.

| Kategori | Hedef |
|---|---:|
| Başlangıç | 1 |
| Açılış | 5 |
| Oyun ortası | 10 |
| Oyun sonu | 5 |
| Siyah altta | 5 |
| Son hamle işaretli | 5 |
| Son ölçüm (ayrı oturum) | 10 |

Eğitim planında 13 sınıfın her biri iki kare renginde de vardır, yani 26 birleşimin tamamı kapsanır. Beyaz vezir koyu karede 5, siyah vezir açık karede 2, beyaz şah açık karede 5, siyah şah koyu karede 4 kez geçer.

`specialist positions` komutu `positions.json`, `positions.pgn` ve `toplama_kilavuzu.md` dosyalarını yerel klasöre yazar.

## Çizilmiş tahtalar

Proje sahibi, kalan eğitim konumlarının bilgisayarda çizilmesini onayladı. Üç ek görüntüyle bütün taşlar iki kare renginde görüldü ve 12 taş sınıfının matı çıkarıldı. `specialist render`, eksik eğitim konumlarını bu matlarla çizer.

| Denetim | Sonuç |
|---|---|
| Beş gerçek tahtanın yeniden çizimi, ortalama fark | 0,068–0,072 gri düzeyi |
| 10 düzeyden çok sapan piksel | %0,02 |
| Çizilen konum | 25, 3'ü vurgulu |
| Ölçülen vurgu rengi | açık (245, 246, 130), koyu (185, 202, 67) |
| Eğitimde farklı kare | 93, bunun 31'i çizimden |

Karşılaştırma, matların kesildiği tahtalarla yapıldı. Çizimin sadakatini gösterir, modelin başarısını göstermez.

- Çizimler `rendered_boards/` klasöründedir, `rendered` durumu taşır ve gerçek sayılara katılmaz.
- Yalnızca eğitime girerler. Taşların kesildiği tahtalar da eğitimde kalır.
- Doğrulama veya son ölçümle konum ya da oyun paylaşan çizim dışarıda bırakılır.
- Aynı konumun gerçek görüntüsü kabul edilirse çizimin yerini alır.
- Sınır: çizim yeni konum ekler, yeni taş görüntüsü eklemez. Çeşitlilik için farklı boyutta gerçek görüntü gerekir.

## Depo

`%LOCALAPPDATA%\ChessVision\specialist`:

```text
reference/        özgün kopya, çözümleme, galeri, 64 kare
sessions/         oturumlar ve seçili alan
raw_boards/       özgün görüntü baytları
verified_boards/  özgün çözünürlükte tahta
square_samples/   özgün çözünürlükte 64 kare
rendered_boards/  çizilmiş eğitim tahtaları
manifests/        olay günlüğü, tahta kayıtları, konum planı
reports/          tanılama ve kıyaslama
previews/         yerel görseller
exports/          64×64 eğitim sürümleri
```

Kabul edilen dosyanın üzerine yazılmaz. Düzeltme yeni revizyondur. Geri alma dosya silmez.

## Eğitim hazırlığı

- Bölme, artırmadan önce konum ve oyun gruplarıyla yapılır. `final` oturumları test bölümüdür.
- Eğitimde farklı kareler bir kez saklanır, tekrar sayısı ayrı tutulur. Doğrulama ve testte 64 karenin tamamı kalır.
- Ortalama ve standart sapma yalnızca farklı eğitim karelerinden hesaplanır.
- Artırma: parlaklık, kontrast, 2 piksele kadar kayma, %4'e kadar ölçek, JPEG, çözünürlük, hafif bulanıklık, öteki kare rengi ve ölçülmüş vurgu rengi. Doğrulama ve testte yoktur.
- `training_ready` alanı eksikleri tek tek listeler.

## Kıyaslama hazırlığı

`specialist baseline`, şablon eşleştirmeyi ve Model C'yi aynı karelerde ölçer. Şablonlar yalnızca eğitim tahtalarından gelir. Yöntem FEN'i veya satranç kurallarını görmez. Ayrılmış tahtalar için `--final` gerekir. **Değerlendirme tahtası olmadığından sonuç yoktur.** Şablon eşleştirme bu temada güçlü bir rakip olabilir. Bu bir beklentidir, ölçülmedi.

## Üretilen sürüm

| Bölüm | Gerçek tahta | Çizilmiş tahta | Kare | Boyut |
|---|---:|---:|---:|---|
| Eğitim | 5 | 25 | 93 farklı (1.920 kullanım) | 744×744 |
| Doğrulama | 1 | 0 | 64 | 520×520 |
| Son ölçüm | 10 | 0 | 640 | 640×640 |

Bölümler arasında ortak konum, oyun veya görüntü yok. Doğrulama ve son ölçüm karelerinin hiçbiri eğitimde birebir bulunmuyor, çünkü boyutlar farklı. Yakın benzerler ise beklendiği gibi çok (bölümler arası 8.659 çift).

## Toplama adımları

Veri toplandı. Adımlar yeni bir sürüm için saklanır.

1. Studio'da **L** ile `reference.png` dosyasını açın, **S**, **V**, **V**, **ENTER**.
2. İzinli bir analiz tahtasında aynı tema ve taşları seçin. **R** ile alanı, dört yanda birkaç piksel boşlukla çizin.
3. **T** ile konumu alın (FEN panodadır), tahtaya yapıştırın, **SPACE**, **V**, **V**, **ENTER**.
4. İşaretli 5 konum için `positions.pgn` dosyasında son hamleyi oynatın.
5. Pencere boyutunu değiştirip başka bir zamanda ikinci bir oturum toplayın.
6. `specialist collect --purpose final` ile 10 ayrılmış konumu, tercihen yeni bir boyutta toplayın.
7. `specialist stats`, ardından `specialist validate --export`.

## Doğrulama

- 469 test geçti, 1 test atlandı (fiziksel ekran izni ister). Toplam kapsam %98, `specialist` dosyaları %94–100. Ruff ve `pip check` temiz.
- Testler yalnızca projenin kendi çizimlerini kullanır. Gerçek görüntü, pencere veya yakalama gerekmez.
- Studio'yu proje sahibi kendi ekranında kullandı. Yanlış konum etiketli bir kayıt denetimde bulunup yeni revizyonla düzeltildi, kenarı kesik bir kayıt geri çekildi. İki durum artık program tarafından reddedilir.

## Sınırlar

- Özelleşmiş model eğitilmediğinden doğruluk hakkında hiçbir sayı yoktur.
- Uyarı denetimi doluluğa ve parlaklığa bakar. Aynı renkteki iki taş türünün yer değiştirmesini tek tahtada yakalamaz.
- Silüet ve mat düz zemin varsayar. Dokulu temada çalışmaz.
- Vurgu bulma, zemin renginin genel renkten 18 gri düzeyi sapmasına dayanır. Tahtanın yarısından çoğu vurgulu olamaz.
- Sabit temada kareler konumlar arasında ortaktır. Aynı boyutta toplanan son ölçüm genellemeyi göstermez.
- Referans dosyasının kaynağı ve kullanım hakkı belgelenmedi, bu yüzden dosya ve ondan üretilenler yerel kalır.

## Faz 8.4.2 için durum

Yazılım ve veri hazır. Eğitim ayarları ve seçim kuralı, eğitimden önce yazılmalıdır. Doğrulama tek tahtadır, bu yüzden model seçimi için zayıftır. Son ölçüm bölümü henüz hiçbir modelle açılmadı.
