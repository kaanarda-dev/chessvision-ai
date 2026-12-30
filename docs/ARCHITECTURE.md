# Mimari

Dosya düzeyindeki tam liste [README](../README.tr.md#mimari) içindedir. Bu belge veri akışını, sınırları ve kararların nedenini anlatır.

## Veri akışı

```text
Ekran ──► capture ──► detection ──► grid ──► 64 RGB kare ─────────────┐
          BGR uint8   kutu          64×64                             │ live
                                                                      ▼
dataset (yasal konum, çizim, etiket) ──► augmentation.loader ──► ml.models
PNG, manifest, SHA-256                   doğrula, artır,         [B,3,64,64]
                                         standartlaştır           → [B,13] logit
```

Kesin kural: renk dönüşümü yalnızca sınırlarda yapılır. OpenCV BGR, veri kümesi ve model RGB kullanır.

## Paketler

| Paket | Sorumluluk | PyTorch |
|---|---|---|
| core, capture, processing | Ayar, günlük, yakalama, dönüşüm | Hayır |
| detection, grid, visualization | Tahta, kareler, pencere | Hayır |
| dataset | Sınıf sözleşmesi, üretim, denetim | Hayır |
| augmentation | Doğrulanmış okuma, artırma, standardizasyon | Hayır |
| ml.core | `configuration` (PyTorch'suz), `device`, `reproducibility`, `checkpoints` | Evet |
| ml.models | Bloklar, ağ, başlatma, isim kaydı, özet | Evet |
| ml.data | Tensör bağdaştırıcısı, önbellek, DataLoader | Evet |
| ml.diagnostics | Denetim, kıyaslama, görsel, Model Inspector | Evet |
| tracking | Yasal hamle arama, FEN, geçmiş, oturum, takip sayfaları | Hayır |
| engine | Stockfish süreci, eşzamansız analiz, önbellek, analiz sayfaları | Hayır |
| evaluation | Yeni çizimler, dondurulmuş dört alanlı veri, ölçütler, bootstrap, rapor, denetleyici | Hayır (çıkarımı `ml.generalization` yapar) |
| evaluation.real | Güvenli arşiv açma, etiketleme, dondurma, R-A, R-B, kontrol, rapor, denetleyici | Hayır (çıkarım ve kıyaslama `ml` üzerinden) |
| specialist | Tek temalı referans çözümlemesi, konum planı, Studio, değişmez depo, bölme, dışa aktarma, kıyaslama | Hayır (Model C yalnızca `reference --diagnose` ve `baseline` içinde) |
| live | Canlı tanıma: motorlar, kararlılık, iş parçacıkları, pencere, çevrimdışı oynatma ve ölçüm | Hayır (CNN motoru yüklenirken içe aktarılır) |
| ml.training | Eğitim, seçim, devam etme, analiz, rapor | Evet (`cli` ve `metrics` içe aktarımda PyTorch'suz) |

`chessvision model`, `chessvision train` ve `chessvision evaluate` dışındaki komutlar PyTorch'u içe aktarmaz. `evaluate styles --generate` ve `--validate` da PyTorch'suz çalışır. Bunu bir test korur.

## Faz 6 kararları

**Tek ön işleme yolu.** `ChessSquares`, Faz 5'in `Dataset.item` metodunu çağırır. Artırma ve standardizasyon ikinci kez yazılmadığından iki kez uygulanamaz. Test, çıktının Faz 5 grubuyla bit düzeyinde aynı olduğunu denetler.

**Epoch, indeksle birlikte taşınır.** `EpochSampler` her örnek için `(epoch, index)` üretir. Kalıcı işçilerde veri kümesi nesnesinin kopyası eski epoch'ta kalabilir. Bu tasarımda işçinin saklaması gereken bir epoch yoktur.

**Önbellek özgün veriyi tutar.** `cache_mib` ile sınırlı paylaşılan bellekte doğrulanmış RGB ve taş maskesi bulunur. Artırılmış görünüm saklanmaz, yani epoch'lar farklılaşmaya devam eder. Kapasite dolunca kalan örnekler diskten okunur.

**Dataset denetimi bir kez.** Manifest imzası veri açılırken denetlenir. İşçiler nesneyi hazır alır ve denetimi tekrarlamaz. Her örneğin SHA-256 özeti diskten ilk okunuşunda sınanır.

**Checkpoint kısıtlı yüklenir.** `weights_only=True` rastgele Python nesnesi çalıştırmaz. Sınıf sırası, mimari sürümü ve istenirse veri imzası uyuşmazsa yükleme durur. `kind` alanı `diagnostic` ile `trained` modeli ayırır.

**CUDA hesapla doğrulanır.** `auto`, küçük bir matris çarpımını CPU ile karşılaştırır. Başarısızsa uyarı verip CPU'ya geçer. `cuda` açıkça istenmişse hata verir.

## Faz 7 kararları

**Tek paylaşılan başlangıç.** Ağırlıklar çalışma başına bir kez üretilip dosyaya yazılır. Her deney bu dosyayı yükler ve özetini denetler.

**Ayrı rastgelelik akışları.** Sıra ve artırma örnek anahtarından, dropout `(tohum, epoch)` anahtarından türetilir. Bir akış diğerini ilerletemez. Devam eden koşunun kesintisiz koşuyla aynı olması da buna dayanır.

**Son checkpoint esastır.** `history.csv` ve `history.json`, `last.pt` içindeki geçmişten yeniden yazılabilir. Süreç kayıtlar arasında ölürse tutarsızlık kalmaz.

**Sonuç yeniden ölçülür.** Eğitim bitince iki checkpoint diskten yüklenir. Kayıtlı makro F1 ve kaybı üretmezse deney tamamlanmış sayılmaz.

**Karşılaştırma koşulludur.** `collect`, sıra özetleri veya öğrenme oranları farklı deneyleri reddeder.

## Faz 8.2 kararları

**Yeni çizimler ayrı kayıtta.** `evaluation.artwork`, eğitim üretecinin `STYLES` ve `THEMES` listelerine dokunmaz. Listeler uzasaydı aynı tohum başka bir pilot üretirdi. `render` ve `labeled`, isteğe bağlı `artwork` parametresi alır. Verilmezse davranış aynıdır.

**Önce dondur, sonra ölç.** `frozen.json` bütün manifest ve görüntülerin tek imzasını taşır. Ölçüm, imza veya kontrol noktası özeti uyuşmazsa başlamaz.

**Ham çıktı saklanır.** Logitler `.npz` olarak yazılır. Karşılaştırma, grafik ve denetleyici modeli yeniden çalıştırmaz.

**Küme bootstrap yeterli toplamlarla.** Her konumun karışıklık sayıları bir satırdır. Bir tekrar, satırların ağırlıklı toplamıdır. Aynı ağırlıklar bütün model ve alanlarda kullanıldığı için eşleştirme korunur.

## Faz 8.3 kararları

**Referans üretimden bağımsız.** Sınır tahmini `BoardDetector` veya CNN kullanmaz. Tahminden önce `frozen.json` ile dondurulur.

**Aynı bileşenler.** R-A ve R-B, uygulamadaki `GridExtractor` ve `square_processor` ile çalışır. 3×3 önizlemeler aynı kesim kuralını kullanan ayrı bir işlevden geçer, 8×8 algılayıcıya verilmez.

**Kontrol koşulu.** Bilinen taşlar gerçek boş karelere yapıştırılır. Taş çizimi ile zemin ve ön işleme etkisi böyle ayrılır.

**Dış görüntü depoya girmez.** Görüntüler, galeriler ve denetleyici çıktısı yerel klasördedir. Testler kendi arşivlerini proje çizimlerinden üretir. `docs/images` içindeki 8.3 grafikleri yalnızca sayı içerir.

## Faz 8.4.1 kararları

**Etiket FEN'den gelir.** Kare düzeltmesi bile konumu değiştirir ve FEN yeniden doğrulanır. Etiket ile konum ayrışamaz.

**Olay günlüğü.** `manifests/events.jsonl` yalnızca uzar. Kabul, düzeltme ve geri alma kayıttır, güncel durum oynatılarak bulunur. Olay en son yazılır, yarım kalan kabul görünmez.

**Yakalama tek kare.** `specialist.desktop` aygıtı tuşla açar, bir görüntü alır ve kapatır. Döngü yoktur.

**Studio penceresiz sınanır.** Bütün kararlar `Studio` sınıfındadır. Ekran ve iletişim kutuları dışarıdan verilir.

**Artırma yeniden yazılmadı.** `training_data`, Faz 5'in `augment` işlevini daha yumuşak ayarla çağırır. Yalnızca zemin değiştirme yenidir.

## Faz 8.4.2 kararları

**Faz 7 döngüsü yeniden kullanıldı.** `ml/specialist`, eğitim adımı, optimizer grupları, checkpoint ve metrikleri `ml/training`'den alır. Yeni olan yalnızca protokol, sınıf dengeli sıra, seçim ve tek seferlik ölçümdür.

**Protokol ve seçim özetle dondurulur.** Her okuma SHA-256 özetini denetler. Değişen dosya reddedilir.

**Son ölçümün tek kapısı.** `campaign.measure`, dondurulmuş dosyaları denetler, `final_access.json` defterine yazar, sonra tahtaları açar. Aynı veri imzasıyla ikinci bir deney veya `baseline --final` reddedilir.

**Normalizasyon stratejiye bağlıdır.** İnce ayar Model C'nin, sıfırdan eğitim özelleşmiş verinin istatistiklerini kullanır. Doğru değer checkpoint içindedir.

**Çalışan süreç yok.** 93 kare bellekte tutulur, Windows'ta worker açılış maliyeti oluşmaz.

## Faz 9 kararları

**Tek çekirdek.** `live.Recognizer.process` bir kare ve zaman alır, `BoardState` döndürür. Canlı pencere, oynatma ve testler aynı işlevi çağırır.

**Kuyruk yok.** `LatestFrame` tek kare tutar. Geciken tanıma kare atlar, gecikme biriktirmez.

**Epoch sayacı.** Bölge, yön, motor, duraklatma ve sıfırlama sayacı artırır. Eski sayaçlı sonuç yayımlanmaz.

**Onay hesaplanır.** `BoardState.confirmed`, yalnızca durum STABLE iken dolu olan bir özelliktir. Eski konum ayrı alandadır ve süresi dolar.

**Şüphe, düzeltme değildir.** Skor, kenar ve yer denetimleri tahmini değiştirmez, yalnızca onayı engeller. Yer denetimi temaya özeldir ve eğitim karelerinden kurulur.

**Aygıt tek iş parçacığında.** Yakalama iş parçacığı MSS aygıtını kendisi açar ve kapatır. Pencere yalnızca yayımlanmış sonucu okur.

## Faz 10 kararları

**Tek girdi.** Takip yalnızca `BoardState.confirmed` okur. `Controller` her yayımlanan durumu `listener` ile verir, takip olmadan da çalışır.

**İki ayrı durum.** Görsel durum ile oyun uyumu ayrı tutulur, ekrandaki durum ikisinden hesaplanır.

**Üret ve karşılaştır.** Hamle, bütün yasal hamlelerin sonucu 64 kareyle karşılaştırılarak bulunur. Özel hamleler için ayrı kural yazılmadı.

**Bilinmeyen saklanır.** `Position.unknown` boş değilse `full_fen` `None` döner. Tahmin tam FEN olarak sunulamaz.

**Ağaç yalnızca büyür.** Geri alma ve atlama işaretçiyi taşır. Yeni oyun yeni köktür.

**Konum kuyruğu.** Kareler atılabilir, onaylı konumlar atılmamalıdır. Kuyruk 64 yerlidir, taşma sayılır.

**Kurallar düzeltmez.** Uyuşmazlık gösterilir, ağın çıktısı değişmez.

## Faz 11 kararları

**Ayrı süreç.** Motor ayrı bir programdır, UCI ile konuşulur. Çökerse pencere etkilenmez.

**Doğrulanmış girdi.** `AnalysisPosition` yalnızca kurallardan geçmiş konumdan kurulur. Eksik FEN, kararsız tahta ve eşitleme kaybı motoru bekletir.

**Oyun gönderilir.** Başlangıç ve bütün hamleler gönderilir, yalnız FEN tekrarı göstermez.

**Tek bekleyen istek.** Yeni konum eskisinin yerini alır, istek birikmez. Sonuç, istek numarası ve konum anahtarı hâlâ geçerliyse gösterilir.

**Beyazın bakışı.** Dönüşüm tek yerde, `Score` oluşturulurken yapılır. Mat ayrı türdür.

**Kullanıcı başlatır.** Hiçbir ayar analizi kendiliğinden başlatmaz. Sayfadan çıkmak durdurur.

**Motor depoya girmez.** İkili dosya ve ağ, Git'in yok saydığı `engines` klasöründedir, sürüm ve özet kodda sabittir.

## Faz 11.1 kararları

**Şüpheli okuma onaylanmaz, kanıt olur.** `BoardState.evidence` ayrı bir alandır, `confirmed` anlamını korur. Eşikler gevşetilmedi.

**Boşluk ayırır.** Rozet taşa eklenir, tutulan taş yerinde boşluk bırakır. Ayrım renge veya koordinata dayanmaz.

**Kurallar yalnızca seçer.** `Tracker.assist` görünen karelerle uyuşan tek yasal sonucu kabul eder. Hamlenin kareleri görünmüyorsa reddeder. Motor bu karara katılmaz.

**Bitmiş oyun bitmiş kalır.** Sonuç doğrulanmış hamlelerden gelir, sonradan çıkan rozet onu değiştirmez.

## Sürüm uyumluluğu

`dataset_builder.COMPATIBLE`, eski uygulama sürümüyle üretilmiş veriyi hangi sürümlerin okuyabileceğini listeler. Çizici, sınıf sözleşmesi veya üretim planı değişmediyse yeni sürüm yükseltilirken buraya çift eklenmelidir. Eklenmezse pilot reddedilir.

## Genişleme noktaları

- Yeni ağ: sınıfı yazın, `ml/models/registry.py` içindeki `MODELS` sözlüğüne ekleyin.
- Yeni tanıma motoru: `live.inference_engine.Engine` arayüzünü uygulayın (`classify`, `placement`, `close`).
- Yeni satranç motoru (B aşaması): `engine.stockfish_engine.Engine` arayüzünü uygulayın. Girdi `AnalysisPosition`'dır, tam FEN yoksa oluşturulmaz.
- Faz 12: `AnalysisResult` okunur, konum anahtarı ekrandaki konumla karşılaştırılır.
