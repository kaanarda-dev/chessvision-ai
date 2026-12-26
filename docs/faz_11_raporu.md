# Faz 11 · Stockfish ve etkileşimli analiz

26 Aralık 2026 · Sürüm 0.11.0

**Sonuç.** Uygulama, takip edilen veya elle alınan bir konumu yerel Stockfish 19 ile inceler. En iyi hamleleri, puanı, matı ve devam yollarını gösterir. Analiz ancak kullanıcı başlatınca çalışır, konum değişince eski arama bırakılır.

**Ölçülmeyen.** Analiz sayfası, fiziksel ekran takibiyle birlikte denenmedi. Yük ölçümü bellekten beslenen görüntülerle yapıldı.

| Kanıt türü | Kapsam |
|---|---|
| Uygulandı | Aşağıdaki bütün işlevler |
| Otomatik sınandı, sahte motorla | İptal, çökme, takılma, eski sonuç, önbellek, sayfa ve tuşlar |
| Otomatik sınandı, gerçek Stockfish ile | Mat, bakış açısı, WDL, çoklu hamle, tekrar, çökmeden dönüş |
| Bu dizüstünde ölçüldü | Hız, bellek, gecikme, canlı pencere yükü |
| Elle gözlendi | Yalnızca Faz 10 takibi (aşağıda). Analiz sayfası için elle gözlem yok |
| Doğrulanmadı | Fiziksel ekranla birlikte analiz, panoya kopyalama ve girdi pencerelerinin elle kullanımı, başka işlemciler |

![Analiz sayfası, proje çizimleriyle](images/engine.png)

## Motor ve kurulum

| | |
|---|---|
| Sürüm | Stockfish 19, resmî GitHub sürümü `sf_19` |
| Dosya | Windows x64 evrensel derleme, uygun kod yolunu açılışta kendisi seçer |
| Lisans | GPL-3.0. Lisans metni programın yanına kurulur |
| Sinir ağı | Dosyanın içinde gömülü (`nn-1a298aa575a0.nnue`) |
| İşlemci | Intel i5-12450H, 8 çekirdek (4 performans, 4 verimlilik), 12 iş parçacığı. AVX2 var, AVX-512 yok |
| Seçilen kod yolu | `x86-64-avxvnni` |
| Yer | `%LOCALAPPDATA%\ChessVision\engines\stockfish\sf_19` |

`chessvision engine --install`, sabitlenmiş adresten indirir ve arşivin SHA-256 özetini karşılaştırır. Özet uymazsa dosya açılmaz. Kurulumdan sonra UCI el sıkışması ve kısa bir arama denenir. PATH değişmez, yönetici izni gerekmez. Motor ve ağ Git'e girmez.

Motor ayrı bir programdır, kodu projeye katılmadı. Projenin lisansı değiştirilmedi.

## Mimari

```text
takip ► Snapshot ─┐
                  ├► AnalysisPosition ► AnalysisService ► Stockfish süreci
FEN / PGN ────────┘   (doğrulanmış)      tek bekleyen istek      │ UCI
                                              ▲                  ▼
pencere ◄──────── yayımlanmış sonuç ◄── kimlik denetimi ◄── satırlar
```

| Dosya (`src/chessvision/engine/`) | Görev |
|---|---|
| `engine_config.py` | Ayarlar, sınırlar, hazır ayarlar |
| `installation.py` | Bulma, indirme, özet denetimi |
| `position.py` | Konum doğrulama, bitmiş oyun, takip ve PGN'den konum |
| `stockfish_engine.py` | UCI süreci |
| `analysis_service.py`, `engine_events.py`, `engine_health.py` | İş parçacığı, durumlar, ölçümler |
| `evaluation.py`, `principal_variation.py`, `analysis_result.py` | Puan, mat, WDL, devam yolu |
| `analysis_cache.py` | Sınırlı önbellek |
| `view.py`, `panel.py` | Sayfalar ve tuşlar |
| `benchmark.py`, `cli.py` | Ölçümler ve `chessvision engine` |

**Ağ çıktısı motora gitmez.** Motor yalnızca yasal hamlelerle doğrulanmış oyunu okur. FEN eksikse, tahta kararsızsa veya takip eşitlemeyi kaybettiyse durum `WAITING_FOR_POSITION` olur ve öneriler gizlenir.

## UCI ve süreç

`position` komutu başlangıç konumunu ve bütün hamleleri gönderir, böylece motor tekrarları bilir. Yalnız FEN verilirse geçmiş yoktur, tekrar görülemez.

Durumlar: UNINITIALIZED, STARTING, READY, ANALYZING, STOPPING, COMPLETED, CANCELLED, WAITING_FOR_POSITION, POSITION_CHANGED, ERROR, SHUTDOWN.

- Motor, analiz sayfası ilk açıldığında başlar. Pencere kapanınca süreç de kapanır.
- Süreç normalin altında öncelikle ve konsolsuz çalışır.
- Yanıt vermeyen süreç bekçi iş parçacığı tarafından kapatılır.
- Çökme bir dakikada en çok üç kez kendiliğinden onarılır, sonra `ERROR` görünür. `9` elle yeniden başlatır.

## Arama ayarları

| Hazır ayar | Sınır |
|---|---|
| QUICK | 250 ms |
| BALANCED (varsayılan) | 1 s |
| DEEP | 5 s |
| DEPTH 10, 15, 20, 25 | Derinlik, en çok 60 s |
| CUSTOM | Derinlik, süre ve düğümden ilk dolan |

Varsayılan 4 iş parçacığı, 256 MiB bellek tablosu ve 3 aday hamledir.

## Değerlendirme

- Puan her yerde **beyazın bakışından** gösterilir. Motorun verdiği sıra bakışı dönüştürülür.
- Mat ayrı bir türdür, büyük bir puan sayısı değildir.
- Alt ve üst sınır bildiren ara satırlar kesin puan sayılmaz.
- Kazanma, beraberlik, kayıp oranları Stockfish'in kendi modelidir, insan oyununda kazanma olasılığı değildir. Stockfish'te +1,00, kendi kendine oyunda yaklaşık %50 kazanma demektir.
- Çubuk `0,5 + 0,46 · tanh(puan / 400)` ile çizilir (puan santipiyon). Yalnızca bir görselleştirmedir. Mat çubuğu tamamen doldurur.

## Aday hamleler ve devam yolu

Bir ile beş aday istenebilir. Her yol kopya tahtada oynanır, yasal olmayan bölümü atılır. `V` ile yol seçilir, `Z` ve `X` ile yalnızca uygulamanın kendi tahtasında ilerlenir. Başka pencerelerin üzerine çizim yapılmaz, fareye dokunulmaz.

## İptal ve eski sonuçlar

Tek bekleyen istek vardır, yenisi eskisinin yerini alır. Her isteğin numarası ve konum sürümü vardır. Sonuç yalnızca hâlâ istenen istekse yayımlanır. Pencere ayrıca konum anahtarını karşılaştırır. Bu yüzden önceki konumun hamlesi yeni tahtada görünmez.

## Önbellek

En çok 256 sonuç tutulur, en uzun süredir kullanılmayan atılır. Anahtar konumu, tekrar geçmişini, motor sürümünü ve arama ayarlarını içerir. Yarıda kesilen arama saklanmaz. Kopya diske yazılmaz.

## Arayüz

| Tuş (6 ve 7. sayfada) | İş |
|---|---|
| G | Analizi başlat, durdur |
| P, `-`, `+` | Hazır ayar, derinlik |
| L, V, Z, X | Aday sayısı, yol seçimi, yolda geri ve ileri |
| `,` `.` | Oyunda geri ve ileri |
| B, I | Kaynak (takip veya alınan), FEN ya da PGN alma |
| U, K, C | FEN, en iyi hamle, bütün analizi kopyala |
| H, 8, 9 | Kısa görünüm, önbelleği sil, motoru yeniden başlat |

Bu tuşlar yalnızca bu iki sayfada bu anlamdadır. Diğer sayfalarda eski görevleri sürer. Takip edilen oyunda `G` ilk kez ikinci bir onay ister: analiz yalnızca analiz tahtası, çalışma ve bitmiş oyunlar içindir, süren maçta kullanılmaz. Sayfadan çıkınca analiz durur.

![Motor tanılama sayfası](images/engine_diagnostics.png)

## Ölçümler

Aynı dizüstünde, dengeli güç planında, üç aday hamleyle yapıldı. Değerler ortancadır, parantez aralıktır.

| Gecikme | Sonuç |
|---|---:|
| Motorun açılması (5) | 414 ms (394–454) |
| Diskten ilk açılış (1) | 1.061 ms |
| Analiz isteğinin pencereyi bekletmesi | 0,16 ms, en çok 0,55 |
| Konum değişiminden ilk satırlara (40) | 24 ms (18–29) |
| İptal (20) | 1,8 ms (1,4–2,8) |

| Derinliğe ulaşma, 4 iş parçacığı (ms) | 10 | 15 | 20 |
|---|---:|---:|---:|
| Açılış | 27 | 357 | 2.707 |
| Oyun ortası | 41 | 365 | 1.479 |
| Taktik | 108 | 1.042 | 5.697 |
| Oyun sonu | 108 | 360 | 567 |
| Zorunlu mat | 7 | 642 | 509 |
| Az taşlı | 3 | 20 | 40 |

Zorunlu matta derinlik 20, 15'ten kısa çıktı. Çok iş parçacıklı arama her koşuda farklı yol izler, bu satır bunun örneğidir.

**İş parçacığı** (6 konum, üçer kez 1 s, 256 MiB):

| İş parçacığı | Milyon düğüm/s | Kullanılan çekirdek | Bellek (MiB) | Oyun ortası derinliği |
|---:|---:|---:|---:|---:|
| 1 | 0,84 | 0,96 | 498 | 16 |
| 2 | 1,55 | 1,91 | 520 | 18 |
| 4 | 2,67 | 3,90 | 563 | 18 |
| 6 | 3,54 | 5,87 | 640 | 19 |

Bir saniyede daha çok iş parçacığı derinliği her konumda artırmadı. Taktik konumda 17'den 14'e indi. Düğüm hızı güç ölçüsü değildir, oyun gücü ölçülmedi.

**Bellek tablosu** (oyun ortası, 4 iş parçacığı, üçer kez 5 s):

| MiB | Milyon düğüm/s | Doluluk | Motor belleği (MiB) | Derinlik |
|---:|---:|---:|---:|---:|
| 64 | 2,36 | %76 | 371 | 23 |
| 128 | 2,37 | %43,5 | 435 | 23 |
| 256 | 2,46 | %24 | 563 | 25 |
| 512 | 2,39 | %11 | 819 | 23 |

Beş saniyede hız farkı görülmedi.

**Canlı pencereyle birlikte.** Bellekten 60 görüntü/s, aralıksız arama, altı saniyelik iki koşu. İki değer iki koşudur.

| | Tanıma (1/s) | Pencere (kare/s) | Çizim (ms) | Hamle kararı (ms) | Bütün işlemci |
|---|---:|---:|---:|---:|---:|
| Takip sayfası | 60,8 / 45,6 | 21–22 | 13 / 10 | 0,65 / 0,58 | %14–26 |
| Motor boşta | 52,5 / 44,9 | 21–22 | 9 / 8,5 | 0,54 / 0,56 | %14–26 |
| 1 iş parçacığı | 45,6 / 48,1 | 21–22 | 10 / 11 | 0,58 / 0,63 | |
| 2 iş parçacığı | 48,1 / 48,7 | 21–22 | 11,5 / 12 | 0,59 / 0,62 | |
| 4 iş parçacığı | 43,0 / 43,5 | 21–22 | 14 / 16 | 0,64 / 0,71 | %50–58 |
| 6 iş parçacığı | 47,2 / 44,2 | 21–22 | 17 / 18 | 1,16 / 1,07 | %66–72 |

Bütün koşularda 14 hamlenin 14'ü bulundu. Motorsuz iki koşu arasındaki fark (60,8 ve 45,6) motorun etkisinden büyüktür, bu yüzden tanıma hızı için kesin sonuç çıkarılamaz. Çizim ve hamle kararı ise 6 iş parçacığında belirgin yavaşlar.

**Öneri.** 4 iş parçacığı, 256 MiB, BALANCED. 6 iş parçacığı yaklaşık %32 daha çok düğüm verir, buna karşılık yaklaşık %50 daha çok işlemci kullanır. Kısa aramalarda 64 MiB yeterlidir. Pilde 2 iş parçacığı makul bir başlangıçtır, pil tüketimi ölçülmedi.

## Testler

672 test geçti, 1 test atlandı (fiziksel ekran testi, bilerek kapalı). Kapsam %98. 67 yeni test vardır: 58'i sahte motorla her makinede, 9'u kurulu gerçek Stockfish ile çalışır. Eski testler değiştirilmedi. `ruff check`, `ruff format --check` ve `pip check` temiz.

Gerçek motor testleri: kimlik, kanıtlanmış matlar (boğma matı ve Philidor dahil), iki tarafın bakışı, WDL toplamı, sıralı ve farklı adaylar, tek yasal hamle, tekrarın hamlelerle bilinip yalnız FEN'de bilinmemesi, hızlı konum değişimi ve çökmeden dönüş.

## Faz 10'un elle gösterimi

Proje sahibi takibi gerçek bir masaüstü analiz tahtasında denedi ve şunları bildirdi: ardışık 20 yarım hamle, iki tarafın roku, doğru son FEN ve sıra, dallar, geri gitme, tahtanın çevrilmesi ve yeniden eşitleme. İlk dizide 20 hamle görüldü. Kurtarılan hamle, reddedilen tahta ve eşitleme kaybı yoktu. Takip gecikmesi yaklaşık 1,17 ms okundu. **Bu tek bir gösterimdir, genel doğruluk garantisi değildir.**

## Bilinen sınırlar

- Takip üç veya daha çok kaçan yarım hamlede eşitlemeyi kaybeder. O sırada analiz de durur.
- Tanıma tek yeşil-krem temaya bağlıdır. FEN ve PGN ile analiz temadan bağımsızdır.
- Süreyle sınırlı ve çok iş parçacıklı arama aynı sonucu yinelemez.
- Yalnız FEN'den gelen konumda tekrar geçmişi yoktur.
- Yalnızca standart satranç. Oyun sonu tabloları yoktur. PGN'den ilk oyun ve ana yol alınır.
- Arama sürerken aday satırların derinlikleri farklı olabilir.
- Motorun önerisi açıklama içermez, bu Faz 12'nin konusudur.

## Elle deneme

1. `start_engine.cmd` dosyasını açın. Analiz sayfası açılır, yakalama ve analiz kapalıdır.
2. `I` ile bir FEN veya PGN alın. `G` ile analizi başlatın.
3. `V` ile yol seçin, `X` ve `Z` ile ilerleyip geri gelin.
4. PGN'de `.` tuşuna art arda hızlı basın. Eski konumun hamlesi görünmemelidir.
5. `C` ile analizi kopyalayıp bir metin dosyasına yapıştırın.
6. Takiple denemek için `1`, `SPACE`, `STABLE` görününce `W`, ardından `6` ve `G`, istenirse onay için yeniden `G`.
7. Analiz tahtasında hamle yapın. Öneri önce gizlenmeli, sonra yeni konum için gelmelidir.
8. `7` ile gecikmeleri okuyun. Pencereyi kapatınca Görev Yöneticisi'nde `stockfish` kalmamalıdır.

## Faz 12 için hazır olan

Yayımlanan sonuç, yasal olduğu denetlenmiş hamleleri, yolları ve puanı konum anahtarıyla birlikte taşır. Görsel açıklamalar bunu okuyabilir. Önce 6 ve 7. adımların gerçek ekranda denenmesi önerilir. Faz 12 başlamadı.

## Yeniden üretme

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m chessvision engine --install
& $py -m chessvision engine --status
& $py -m chessvision engine --analyze --fen "<FEN>" --depth 15 --multipv 3
& $py -m chessvision engine --benchmark threads   # hash, latency, live
& $py -m pytest -m stockfish -q                   # gerçek motor testleri
```

`live` ölçümü kısa süre pencere açar, ekranı okumaz. Raporlar `%LOCALAPPDATA%\ChessVision\engines\reports` klasörüne yazılır.

Dersler: [109](109_satranc_motoru_nedir.md) · [110](110_uci_protokolu.md) · [111](111_oyun_agaci_ve_derinlik.md) · [112](112_minimax_ve_negamax.md) · [113](113_alfa_beta_budama.md) · [114](114_yinelemeli_derinlesme_ve_siralama.md) · [115](115_sakinlik_aramasi.md) · [116](116_bellek_tablosu_ve_zobrist.md) · [117](117_nnue.md) · [118](118_puan_ve_mat.md) · [119](119_ana_yol_ve_multipv.md) · [120](120_asenkron_surec_ve_iptal.md) · [121](121_analiz_onbellegi.md) · [122](122_gercek_zamanli_butunlestirme.md)
