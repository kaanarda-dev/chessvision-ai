# Değişiklik günlüğü

## Yayımlanmamış

## 0.11.1 — 2026-12-27

### Faz 11.1

- Düzeltildi: mat ve kazanan rozetleri tahtayı sürekli `UNSTABLE` yapıyor, son hamle oyuna girmiyordu. Çizilmiş görüntüyle üretildi, gerçek ekranda henüz doğrulanmadı. [Rapor](docs/faz_11_1_raporu.md).
- Küçük yabancı şekiller tutulan taştan ayrılır. Eşikler ve ağ değişmedi, ham okuma düzeltilmez.
- Şüpheli tahta yalnızca görünen karelerle uyuşan tek yasal hamle varsa kabul edilir ve `assisted` diye etiketlenir. `tracking.assist` kapatır.
- 75 hamle ve beş tekrar beraberliği, sonuç paneli, ham ve doğrulanmış tahtanın ayrı gösterimi, gerçek ret nedenleri eklendi.
- `S` tam teşhis kaydı yazar, `live --diagnose` bunu ekransız yineler. `track evaluate overlays` ölçümü eklendi.
- Yeni ayarlar: `live.assist_ms`, `tracking.assist`, `tracking.max_hidden`.
- Yayın öncesi (31 Aralık 2026): proje OneDrive dışındayken başarısız olan bir test düzeltildi. Motorun kurulum yeri belgelerde düzeltildi, README yenilendi. Uygulama kodu değişmedi.

## 0.11.0 — 2026-12-26

### Faz 11

- `chessvision.engine` eklendi: yerel Stockfish 19 ile eşzamansız analiz, 1–5 aday hamle, devam yolları, mat, WDL, sınırlı önbellek, çökmeden dönüş.
- Canlı pencereye analiz ve motor tanılama sayfaları (6 ve 7) ve `start_engine.cmd` eklendi. Analiz yalnızca `G` ile başlar. Takip edilen oyunda ilk kez ikinci onay ister.
- `chessvision engine` komutu: `--install`, `--status`, `--analyze`, `--benchmark`, `--inspect`. Kurulum resmî dosyayı SHA-256 ile denetler. Motor depoya girmez.
- Motor yalnızca kurallarla doğrulanmış konumu alır. Tahta kararsızken veya eşitleme kaybolunca öneriler gizlenir.
- `config.yaml` isteğe bağlı `engine` bölümü, `live` komutu 6 ve 7. sayfaları kazandı. Ağlar değişmedi.
- Hız, bellek ve canlı pencere yükü ölçüldü. Fiziksel ekranla birlikte denenmedi. [Rapor](docs/faz_11_raporu.md).
- Faz 10 takibinin elle gösterimi tek gözlem olarak kaydedildi.
- 109–122. dersler eklendi.

## 0.10.0 — 2026-12-26

### Faz 10

- `chessvision.tracking` eklendi: onaylı tahtalardan yasal hamle bulma, altı alanlı FEN, bilinmeyen alanların açık tutulması, dallı geçmiş, sınırlı kurtarma araması.
- Canlı pencereye takip, denetleyici, tuşlar ve oturumlar sayfaları eklendi. Eski tuşların görevi değişmedi.
- Yerel oturum kaydı, PGN alma ve verme, FEN alma ve kopyalama eklendi. Resim kaydedilmez.
- `chessvision track` komutu: `inspect`, `evaluate`, `sessions`. `live --no-tracking` takibi kapatır.
- 200 rastgele oyunda 24.209 geçişin 24.199'u doğru, 899 yanlış okumanın hiçbiri oyuna girmedi. Fiziksel ekranda ölçülmedi. [Rapor](docs/faz_10_raporu.md).
- `config.yaml` isteğe bağlı `tracking` bölümü kazandı. Ağlar değişmedi.
- 97–108. dersler eklendi.

## 0.9.0 — 2026-12-26

### Faz 9

- `chessvision live` ve `start_live.cmd` eklendi: canlı giriş, yeniden çizilen tahta ve tanılama. Yakalama yalnızca `SPACE` ile başlar.
- Dondurulmuş özel model ve şablon eşleştirme tek arayüzle bağlandı. GPU yoksa CPU'ya geçilir ve söylenir.
- Zamansal kararlılık, değişen kare denetimi, havadaki taş denetimi, eskimiş sonuç reddi ve düzeltme yapmayan notlar eklendi.
- `live --replay` ve `live --evaluate` ile ekransız oynatma ve ölçüm eklendi. Fiziksel ekran ölçümü yapılmadı. [Rapor](docs/faz_9_raporu.md).
- `config.yaml` isteğe bağlı `live` bölümü kazandı. Mevcut önizleme ve tuşları değişmedi.
- 90–96. dersler eklendi.

### Faz 8.4.2

- `specialist train`, `evaluate`, `benchmark`, `report` ve `results` komutları eklendi. Protokol ve seçim özetle dondurulur, ayrılmış tahtalar bir kez açılır.
- Tek tema için altı ağ eğitildi (sıfırdan ve Model C'den ince ayar, üçer tohum). Sınıf dengeli örnekleme ve üç ölçülü şablon eşleştirme eklendi.
- On ayrılmış gerçek tahtada altı ağ ve şablon 640 / 640 kare ve 10 / 10 tahta, Model C 607 / 640 kare ve 0 / 10 tahta. Tek tema ve tek boyut için geçerlidir. [Rapor](docs/faz_8_4_2_raporu.md).
- Specialist Evaluation Inspector eklendi. Model C dosyası değişmedi.
- 85–89. dersler eklendi.

### Faz 8.4.1

- `chessvision specialist` komutları eklendi: `reference`, `collect`, `positions`, `inspect`, `validate`, `stats`, `baseline`.
- Specialist Dataset Studio: elle başlatılan yakalama, FEN ve PGN girişi, sınır ve etiket denetimi, onay, geri alma, kapsam takibi.
- 31 eğitim ve 10 ayrılmış konumdan oluşan doğrulanmış plan, PGN ve Türkçe toplama kılavuzu.
- `specialist render`: onaylı gerçek tahtalardan kesilen taşlarla kalan eğitim konumlarını çizer. Çizimler ayrı işaretlidir, yalnızca eğitime girer.
- Üzerine yazılmayan depo, konum düzeyinde bölme, 64×64 dışa aktarma ve tema koruyan artırma.
- Model C referans ekranda tanılandı: 27 / 32 dolu, 32 / 32 boş kare. 16 gerçek ve 25 çizilmiş tahtayla ilk yerel sürüm üretildi. Yeni model eğitilmedi. [Rapor](docs/faz_8_4_1_raporu.md).
- 81–84. dersler eklendi.

## 0.8.0 — 2026-12-26

### Faz 8.3

- `chessvision evaluate real` komutları eklendi: arşiv açma, etiketleme, dondurma, ölçme, süre kıyaslaması, karşılaştırma, rapor ve Real World Evaluation penceresi.
- 15 gerçek tahta ekran görüntüsü, 39 taş önizlemesi ve 37 boş zemin ölçüldü. Hiçbir tahta eksiksiz okunamadı. C taşların %76,9'unu, uçtan uca %60,4'ünü doğru bildi. [Rapor](docs/faz_8_3_raporu.md).
- Bilinen taşları gerçek zemine yerleştiren kontrol koşulu, asıl sınırın taş çizimi olduğunu gösterdi.
- Dış görüntüler depoya ve CI'a girmez. 76–80. dersler eklendi.
- `generalization.predict` tahta dışındaki kare kümelerini de kabul ediyor. Mevcut davranış değişmedi.

### Faz 8.2

- `chessvision evaluate styles` komutları eklendi: üretme, doğrulama, ölçme, karşılaştırma, rapor ve Generalization Inspector.
- Eğitim listelerinden ayrı duran beş özgün taş stili ve beş özgün tema eklendi.
- 200 yeni konumdan 800 eşleşmiş tahta üretildi, ölçümden önce donduruldu.
- Üç model dört alanda ölçüldü. Yeni temalar hata üretmedi, yeni taş çizimleri belirgin kayıp yarattı. [Rapor](docs/faz_8_2_raporu.md).
- `render` ve `labeled` isteğe bağlı `artwork` parametresi aldı. Eğitim verisinin üretimi değişmedi.
- 68–75. dersler eklendi.

## 0.7.0 — 2026-12-26

### Faz 7

- `chessvision train` komutları, eğitim döngüsü, ölçütler, atomik checkpoint, devam etme ve süreç kilidi eklendi.
- NONE, LIGHT ve STANDARD deneyleri 30'ar epoch çalıştırıldı. Üçü de 975 sentetik doğrulama karesini doğru bildi, profiller ayrıştırılamadı. Test bölümü açılmadı.
- Ağırlık azaltma yalnızca evrişim ve doğrusal ağırlıklara uygulanıyor. TF32 eğitimde kapalı.
- `ml.yaml` onaylanan ayarlara geçti: 4 worker, 128 MiB toplam önbellek ve yeni `training` bölümü.
- Checkpoint biçimi 2 oldu, `training` alanı eklendi. Biçim 1 dosyaları okunmaya devam eder.
- `ml` ekine Matplotlib eklendi. Git, model ağırlıklarını ve deney klasörlerini yok sayar.
- 55–67. dersler eklendi. [Ölçümler ve sınırlamalar](docs/faz_7_raporu.md).

### Faz 8.1

- Seçilen modeli test bölümünde çalışma başına bir kez ölçen `train --final-test` komutu eklendi.
- Deney C, 975 sentetik test karesinde 0 hata yaptı. [Rapor](docs/faz_8_1_raporu.md).
- Faz 8, yol haritasında 8.1, 8.2 ve 8.3 olarak ayrıldı.

### GitHub yayını

- İngilizce README eklendi, Türkçe kılavuz `README.tr.md` dosyasına taşındı.
- Üçüncü taraf bildirimleri, GitHub Actions denetimi ve genişletilmiş `.gitignore` eklendi.

## 0.6.0 — 2026-12-25

### Faz 6

- 1.176.557 parametreli ChessVisionNetV1, Kaiming başlatması, katman özeti ve bağımsız parametre doğrulaması eklendi. Model eğitilmedi.
- PyTorch 2.16.0+cu132 isteğe bağlı `ml` eki olarak eklendi. Diğer komutlar PyTorch olmadan çalışır.
- CUDA'yı gerçek hesapla sınayan cihaz seçimi, tohum yönetimi ve `ml.yaml` ayarları eklendi.
- Faz 5 hattını kullanan tensör bağdaştırıcısı, epoch bilgisini indeksle taşıyan DataLoader ve sınırlı paylaşılan önbellek eklendi. Test bölümü varsayılan olarak kapalıdır.
- Forward, gradyan ve küçük küme denetimleri, kıyaslamalar, atomik checkpoint ve Model Inspector eklendi.
- 0.4.0 pilotunun 0.6.0 ile okunabilmesi için sürüm uyumluluğu açık bir listeye taşındı.
- `Dataset` sınıfına `signature` alanı ve `mask` metodu eklendi. Davranış değişmedi.
- CLAUDE.md, dört durum belgesi ve 37–54. dersler eklendi. [Ölçümler ve sınırlamalar](docs/faz_6_raporu.md).

## 0.5.0 — 2026-12-25

### Faz 5

- Altı profil, yapılandırılabilir RGB dönüşümleri, silüet koruması ve güvenli geri dönüş eklendi.
- Sürüme göre eğitim istatistiklerini kullanan NumPy yükleyicisi, belirlenebilir sıralama ve HWC/CHW grupları eklendi.
- 0.4.0 pilotu için kaynak dosyalarına dokunmadan yeniden doğrulama ve 148 yakın çiftin karşılaştırması sağlandı.
- Eğitim görünümlerini karşılaştıran inceleyici, 13 sınıf için galeriler, JSON ve CSV ölçümleri eklendi.
- 45.500 görünümle dönüşüm deneyi yapıldı. [Ölçümler ve sınırlamalar](docs/faz_5_raporu.md) ile 28–36. dersler eklendi.

## 0.4.0 — 2026-12-25

### Faz 4

- Yasal hamle geçmişi, 13 sınıflı sabit sözleşme, on tema ve beş özgün taş tasarımı eklendi.
- Faz 3 ızgarası kesin çizim sınırlarıyla birleştirildi. Tahta bulma başarımı ayrı ölçülüyor.
- Sürümlü üretim, sınıf kotaları, SQLite ile devam, kaynak izolasyonu ve görülmemiş stil protokolü eklendi.
- Çift denetimi, piksel karşılaştırması, eğitim RGB istatistikleri, görsel raporlar ve inceleyici eklendi.
- Seçilen gerçek dışa aktarımlar için FEN, yön ve kullanıcı onayı gerektiren ayrı iş akışı sağlandı.
- 260 örneklik smoke ve 6.500 örneklik pilot doğrulandı. [Ölçümler ve sınırlamalar](docs/faz_4_raporu.md) belgelendi.

## 0.3.0 — 2026-12-25

### Faz 3

- Dokuz oransal sınırla 8×8 ızgara, 64 salt okunur kare ve piksel düzeyinde bütünlük doğrulaması eklendi.
- Elle yön seçimi, kare inceleme, toplu görünüm ve açık kullanıcı eylemiyle etiketsiz PNG dışa aktarımı eklendi.
- RGB, BGR, gri ton, RGB float32 ve HWC/CHW toplu NumPy çıktıları destekleniyor.
- Yerel görüntü komutları, sentetik ızgara değerlendirmesi, konum hatası deneyleri ve altı Türkçe ders eklendi.
- Tespit kutuları kare işlemeden önce güncel görüntüyle doğrulanıyor. Fiziksel yakalama kullanıcı tarafından başlatılır.

## 0.2.0 — 2026-12-25

### Faz 2

- Piksel tabanlı tahta tespiti, bölgesel doğrulama ve takip eklendi.
- D, V, B, T ve K ile tespit, tanılama, ayrı tahta görünümü, sıfırlama ve temiz PNG kaydı kullanılabilir.
- Yerel dosya tespiti, sentetik örnek üretimi, kıyaslama ve bağımsız değerlendirme komutları eklendi.
- Yapılandırma ve komut satırı genişletildi. Tespit ve ekran yakalama başlangıçta kapalı kalır.
- Yedi Türkçe ders, görsel örnekler ve otomatik testler eklendi. Yeni bağımlılık kurulmadı.

## 0.1.0 — 2026-12-25

### Faz 0

- Python 3.12 için düzenlenebilir paket, sanal ortam ve Git çalışma düzeni kuruldu.
- YAML doğrulaması, dönen JSON günlükleri, testler ve Türkçe dersler eklendi.

### Faz 1

- MSS tabanlı monitör ve bölge yakalama, hız sınırı ve kaynak yönetimi eklendi.
- BGR dizileri için renk dönüşümleri, boyutlandırma, kırpma ve görüntü bilgileri eklendi.
- Kullanıcının başlattığı OpenCV önizlemesi, dondurulmuş karede seçim ve özgün PNG kaydı eklendi.
- Anlık ve ortalama hız, gecikme, CPU ve bellek ölçümleri ile penceresiz kıyaslama eklendi.
