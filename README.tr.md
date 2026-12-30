# ChessVision AI · 0.11.1

[English README](README.md)

ChessVision AI, çevrimdışı satranç eğitimi ve izinli araştırmalar için görüntü yakalar, dijital satranç tahtasını bulur ve 64 kareye ayırır. Hedef, bütünüyle görünen ve kenarları görüntü eksenlerine paralel tahtalardır. CNN sentetik karelerle eğitildi. 15 gerçek ekran görüntüsünde en iyi model taşların %77'sini doğru bildi, uçtan uca bu oran %60'tır ve **hiçbir tahta eksiksiz okunamadı**. Tek yeşil-krem tema için özelleşmiş model canlı pencerede çalışır ve oyunu satranç kurallarıyla takip eder. Doğrulanan konum yerel Stockfish ile incelenebilir. Takip gerçek ekranda bir kez elle gösterildi, sistematik ölçülmedi.

[Güncel durum](docs/PROJECT_STATUS.md) · [Mimari](docs/ARCHITECTURE.md) · [Deneyler](docs/EXPERIMENTS.md) · [Yol haritası](docs/ROADMAP.md) · [Faz 8.3 raporu](docs/faz_8_3_raporu.md)

**Başlangıçta ekran yakalama, otomatik tespit ve ızgara kapalıdır.** D tespiti, I ızgarayı etkinleştirir. Boşluk tuşu yakalamayı başlatır. `--benchmark` gerçek yakalamayı hemen başlatır. `--benchmark-detection` ve `--benchmark-grid` yapay veriler kullanır. Uygulama ekran içeriğini ağ üzerinden göndermez. S özgün kareyi, K doğrulanmış tahtayı, E tahta ve hücre kümesini diske yazar. OneDrive gibi eşitleme yazılımları bu dosyaları yükleyebilir. Hassas kayıtlar için `screenshots.directory` ve `grid.directory` ayarlarını eşitlenmeyen klasörlere yönlendirin.

## Adil oyun

ChessVision AI eğitim, çevrimdışı analiz ve bitmiş oyunların incelenmesi içindir. **İnsanlara karşı süren oyunlarda kullanmayın.** Çevrimiçi platformlar ve turnuvalar oyun sırasında motor yardımını yasaklar. Uygulama hamle yapmaz, fareyi veya klavyeyi denetlemez. Yakalama ve analiz kapalı başlar. Yazılım oyunun sürüp sürmediğini bilemez, kurallara uymak kullanıcının sorumluluğudur.

## Windows 11 ve PowerShell

Proje kökünde çalışın. Kurulu ortam varsa doğrudan başlatma bölümüne geçin. Yeni kurulum için Python 3.12, pip ve Git yeterlidir.

```powershell
py -0p
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml]" --extra-index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip check
```

Çalışma zamanı için NumPy, OpenCV, MSS, psutil, PyYAML ve python-chess gerekir. Geliştirici ekleri pytest, pytest-cov ve Ruff'tır. `ml` eki PyTorch'u kurar ve yalnızca `chessvision model` ve `chessvision train` komutları için gerekir. Eğitim grafikleri için Matplotlib de bu ekle gelir. CUDA sürümü CUDA kitaplıklarıyla birlikte yaklaşık 2,3 GB indirilir. NVIDIA GPU yoksa `--extra-index-url` bölümünü çıkarın. Yalnızca uygulama için kurulum komutunda `-e "."` kullanabilirsiniz. Sürüm veya bağımlılık değişiminden sonra mevcut sanal ortamda kurulum komutunu tekrarlayın. VS Code'da **Python: Select Interpreter** ile `.venv\Scripts\python.exe` dosyasını seçin.

## Başlatma

```powershell
.\.venv\Scripts\python.exe -m chessvision
```

Alternatif olarak `start.cmd` dosyasına çift tıklayın. Sanal ortamı etkileşimli kullanmak için aşağıdaki komutları çalıştırın. Etkinleştirme betiği PowerShell tarafından engellenirse yukarıdaki doğrudan çalıştırma yöntemi kullanılabilir.

```powershell
.\.venv\Scripts\Activate.ps1
python -m chessvision --help
python -m chessvision --version
python -m chessvision --list-monitors
```

Aşağıdaki örneklerin her biri ayrı bir hazır pencere açar. Birini kapattıktan sonra diğerini çalıştırın.

```powershell
python -m chessvision --monitor 1
python -m chessvision --fps 30
python -m chessvision --grayscale
python -m chessvision --no-hud
python -m chessvision --config .\config.yaml --monitor 1 --fps 30 --grayscale --no-hud
```

## Faz 11 · Motor analizi

[Rapor](docs/faz_11_raporu.md) · [İlk ders](docs/109_satranc_motoru_nedir.md)

![Analiz sayfası](docs/images/engine.png)

Yerel Stockfish 19, takip edilen oyunu veya elle alınan FEN ya da PGN'i inceler. `start_engine.cmd` analiz sayfasını açar. Yakalama ve analiz kapalı başlar. Analiz yalnızca analiz tahtası, çalışma ve bitmiş oyunlar içindir, süren maçta kullanılmaz.

| Tuş (6 ve 7. sayfada) | İş | Tuş | İş |
|---|---|---|---|
| G | Analizi başlat, durdur | `,` ve `.` | Oyunda geri, ileri |
| P, `-`, `+` | Hazır ayar, derinlik | B | Takip edilen veya alınan oyun |
| L | Aday hamle sayısı (1–5) | I | FEN veya PGN al |
| V, Z, X | Yol seç, yolda geri, ileri | U, K, C | FEN, en iyi hamle, bütün analizi kopyala |
| H | Kısa veya geniş görünüm | 8, 9 | Önbelleği sil, motoru yeniden başlat |

```powershell
python -m chessvision engine --install                      # resmî sürüm, özet denetimiyle
python -m chessvision engine --status
python -m chessvision engine --analyze --fen "<FEN>" --depth 15 --multipv 3
python -m chessvision engine --analyze --pgn .\oyun.pgn --ply 20
python -m chessvision engine --benchmark threads            # threads, hash, latency, live
python -m chessvision live --page 6
```

Motor `data/engines` klasörüne, proje OneDrive altındayken `%LOCALAPPDATA%\ChessVision\engines` klasörüne kurulur. Git ikisini de yok sayar, motor depoya girmez. Puanlar beyazın bakışındandır.

### Rozetler ve oyun sonu (0.11.1)

[Rapor](docs/faz_11_1_raporu.md). Mat ve kazanan rozetleri artık tahtayı süresiz kararsız bırakmaz. Şüpheli tahta, görünen karelerle uyuşan tek yasal hamle varsa kabul edilir ve hamle mor `assisted` etiketi alır. Gerçek ekranda henüz doğrulanmadı.

Tahta onaylanmazsa neden ekranda yazar. O anda `S` tuşu yerel bir teşhis kaydı yazar. Kayıt, alan seçilmediyse bütün ekranı içerir.

```powershell
python -m chessvision live --diagnose "<klasör>"            # kaydedilen hatayı ekransız yinele
python -m chessvision track evaluate overlays --games 60    # yerel tema verisi gerekir
```

## Faz 10 · Oyun takibi

[Rapor](docs/faz_10_raporu.md) · [İlk ders](docs/97_tahta_gosterimi_ve_koordinatlar.md)

![Takip sayfası](docs/images/tracking.png)

Takip, canlı pencerenin içindedir. `SPACE` ile yakalamayı başlatın, `STABLE` görünce `W` ile oyunu başlatın.

| Tuş | İş | Tuş | İş |
|---|---|---|---|
| 1–5, TAB | Tanıma, takip, denetleyici, tuşlar, oturumlar | Y Y | Görülen tahtayı yeni başlangıç say |
| W | Tahtadan yeni oyun | J, ENTER | Birden çok açıklamadan seç |
| I | FEN veya PGN al (boş bırakılırsa dosya) | `,` ve `.` | Geçmişe bak |
| U | FEN kopyala | A | Oturumu kaydet |
| E | PGN dışa aktar | 0 0 | Takibi sıfırla (önce kaydeder) |

```powershell
python -m chessvision live --page 2                         # doğrudan takip sayfası
python -m chessvision live --no-tracking                    # yalnızca tanıma
python -m chessvision track inspect                         # hazır hikâyeler, ekransız
python -m chessvision track inspect --pgn .\oyun.pgn --json
python -m chessvision track sessions
python -m chessvision track evaluate stress                 # stress, drawn, overhead
```

Oyun ortasında başlanırsa sıra, rok hakkı ve sayaçlar bilinmez, `?` görünür. Sağ panelden tıklayarak tamamlanır. Oturumlar `%LOCALAPPDATA%\ChessVision\sessions` klasöründedir ve resim içermez.

## Faz 9 · Canlı tanıma

[Rapor](docs/faz_9_raporu.md) · [Ders](docs/90_real_time_inference.md)

`start_live.cmd` dosyasına çift tıklayın veya:

```powershell
python -m chessvision live                               # hazır açılır, ekran okunmaz
python -m chessvision live --backend template            # CPU'da şablon eşleştirme
python -m chessvision live --device cpu --orientation black
python -m chessvision live --replay .\kayit_klasoru       # ekransız, JSON yazar
python -m chessvision live --replay .\video.mp4 --window  # kaydı pencerede oynatır
python -m chessvision live --evaluate robustness         # robustness, transitions, benchmark
```

| Tuş | İş | Tuş | İş |
|---|---|---|---|
| SPACE | Başlat, duraklat | G, K | Izgara, koordinatlar |
| R | Bölge seç | L, C | Taş adları, skorlar |
| F, N | Tam ekran, sonraki ekran | X, V | Değişen kareler, sade görünüm |
| O | Tahtayı çevir | B, H | Çizilen tahta, tanılama |
| D | Otomatik tespit | Z | Tahtaya yakınlaş |
| T | Tahtayı yeniden oku | P, tıklama | Kare inceleme |
| M | GPU, CPU, şablon | S | Yerel kayıt |
| Q Q, ESC ESC | Çıkış (iki kez) | | |

Yalnızca özelleşmiş yeşil-krem temada ve yerel modelle çalışır. Yalnızca `STABLE` onaylı konumdur. Analiz tahtası ve bitmiş oyunlar içindir. Fiziksel ekranla doğruluk henüz ölçülmedi.

## Faz 8.4.1 · Özelleşmiş veri kümesi

[Rapor](docs/faz_8_4_1_raporu.md) · [Ders](docs/81_ozellesmis_model.md) · [Ayarlar](specialist.yaml)

Tek tahta teması ve tek taş çizimi için veri toplar. Özelleşmiş model henüz yoktur. Studio yakalama kapalı açılır, görüntüyü yalnızca tuşa basınca alır. Devam eden maçlarda kullanmayın.

```powershell
& $py -m chessvision specialist reference --diagnose   # referansı çözümler, Model C'yi tanılar
& $py -m chessvision specialist positions              # konum planı, PGN ve toplama kılavuzu
& $py -m chessvision specialist collect --monitor 1    # Dataset Studio
& $py -m chessvision specialist collect --purpose final  # ayrılmış 10 konum
& $py -m chessvision specialist render                 # kalan eğitim konumlarını çizer
& $py -m chessvision specialist inspect                # kabul edilen tahtalar
& $py -m chessvision specialist stats                  # ilerleme ve eksikler
& $py -m chessvision specialist validate --export      # denetler, 64×64 sürüm üretir
& $py -m chessvision specialist baseline               # şablon eşleştirme ve Model C
```

Veri `%LOCALAPPDATA%\ChessVision\specialist` klasöründe kalır.

## Faz 8.4.2 · Özelleşmiş model

[Rapor](docs/faz_8_4_2_raporu.md) · [Ders](docs/85_transfer_ogrenme_ve_ince_ayar.md)

```powershell
& $py -m chessvision specialist train             # protokolü dondurur, altı ağı eğitir, seçer
& $py -m chessvision specialist train --resume    # yarım kalan deneyi sürdürür
& $py -m chessvision specialist evaluate --final  # ayrılmış tahtaları bir kez açar
& $py -m chessvision specialist evaluate          # saklanan sonucu gösterir
& $py -m chessvision specialist benchmark         # test dışı görüntülerde süre
& $py -m chessvision specialist report            # yerel grafikler ve tablolar
& $py -m chessvision specialist results           # Specialist Evaluation Inspector
```

On ayrılmış gerçek tahtada altı özel ağ ve şablon eşleştirme 640 / 640 kare ve 10 / 10 tahta, Model C 607 / 640 kare ve 0 / 10 tahta doğru okudu. Sonuç tek tema ve tek boyut içindir, genelleme garantisi değildir.

## Faz 8.3 · Gerçek görüntü değerlendirmesi

[Faz 8.3 raporu](docs/faz_8_3_raporu.md) · [Ders](docs/76_real_world_evaluation.md)

Arşivler depoda yoktur. `gptistek.zip`, `taşlar.zip` ve `Backgrounds.zip` dosyalarını `%LOCALAPPDATA%\ChessVision\external_data` klasörüne koyun veya `--archives` ile klasör verin. Komutlar ekran yakalamaz, görüntüleri hiçbir yere göndermez.

```powershell
& $py -m chessvision evaluate real --import      # güvenli açma ve ilk kutu tahmini
& $py -m chessvision evaluate real --annotate    # düzenleyici, kabul için dört köşe denetlenir
& $py -m chessvision evaluate real --validate    # denetler ve dondurur
& $py -m chessvision evaluate real --run         # referans kutu, uçtan uca ve kontrol
& $py -m chessvision evaluate real --benchmark   # aşama süreleri
& $py -m chessvision evaluate real --compare     # tablolar
& $py -m chessvision evaluate real --report      # grafikler ve galeriler (yerel)
& $py -m chessvision evaluate real --inspect     # Real World Evaluation penceresi
```

Denetleyici tuşları: N/A görüntü, 1–3 model, V görünüm, B referans veya otomatik kutu, G ızgara, F yalnız hatalılar, P işaretler, C güven, M üst veri, X sonraki hata, Q çıkış. `--dataset`, `--checkpoint`, `--device` ve `--output` seçenekleri de vardır.

## Faz 8.2 · Görülmemiş stil değerlendirmesi

[Faz 8.2 raporu](docs/faz_8_2_raporu.md) · [Alan kayması dersi](docs/68_domain_shift.md)

Bu komutlar ekran yakalamaz ve modeli değiştirmez. Çıktılar proje OneDrive altındayken `%LOCALAPPDATA%\ChessVision\evaluations` klasöründedir.

```powershell
& $py -m chessvision evaluate styles --generate   # 800 tahta üretir ve dondurur
& $py -m chessvision evaluate styles --validate   # etiket, eşleşme ve imzayı denetler
& $py -m chessvision evaluate styles --run        # 3 model × 4 alan
& $py -m chessvision evaluate styles --compare    # CSV ve JSON tablolar
& $py -m chessvision evaluate styles --report     # grafikler, galeriler, rapor
& $py -m chessvision evaluate styles --inspect    # Generalization Inspector
```

| Seçenek | Anlamı |
|---|---|
| --dataset | Veri adı veya klasörü. Verilmezse sonuncusu |
| --checkpoint | Faz 7 çalışma adı, klasörü veya tek bir `best.pt` |
| --device, --batch-size | Çıkarım aygıtı ve grup boyutu |
| --seed, --positions | Üretim tohumu ve konum sayısı (4'ün katı) |
| --output | Veri ve sonuçların üst klasörü |

Tamamlanmış ölçüm yinelenmez, kayıtlı sonuç gösterilir. Denetleyicide `1`–`3` model, `D` alan, `S` stil, `T` tema, `F` kare süzgeci, `N`/`A` tahta, `X` sonraki işaretli kare, `C` güven haritası, `E` işaretler, `R` sıfırlama, `Q` çıkıştır. Bir kareye tıklayınca ayrıntısı açılır.

**Ölçüm (sentetik, dolu kare / tam tahta):** yeni temalarda üç model de %100. Yeni taş ve yeni temada A %65,8 / %1,0, B %71,7 / %4,0, C %81,6 / %22,0. Bunlar gerçek ekran başarısı değildir.

## Faz 7 · Eğitim ve kontrollü deneyler

[Faz 7 mühendislik raporu](docs/faz_7_raporu.md) · [Eğitim dersi](docs/55_model_egitimi.md) · [Ayarlar](ml.yaml)

A, B ve C deneyleri aynı başlangıç ağırlıkları, örnek sırası ve öğrenme oranlarıyla eğitilir. Yalnızca artırma profili değişir: NONE, LIGHT, STANDARD.

```powershell
$py = '.\.venv\Scripts\python.exe'
$ver = 'chessvision_v1_20261225_142200_pilot_8d25734c'
& $py -m chessvision train --all --device cuda --dataset $ver
& $py -m chessvision train --experiment A --dataset $ver
& $py -m chessvision train --status
& $py -m chessvision train --resume CALISMA_KIMLIGI
& $py -m chessvision train --compare
& $py -m chessvision train --report
& $py -m chessvision train --final-test C --run CALISMA_KIMLIGI
```

| Seçenek | Anlamı |
|---|---|
| --experiment A, B, C | Yalnızca bir deneyi içeren yeni bir çalışma başlatır |
| --all | Üç deneyi sırayla çalıştırır, sonunda raporu üretir |
| --resume | Yarım kalan çalışmayı kayıtlı ayarlarıyla sürdürür. Ayar değişikliği kabul etmez, tamamlanan deneyi yinelemez |
| --compare, --report | Tabloları veya bütün grafikleri yeniler. `--run` verilmezse son çalışma seçilir |
| --final-test | Kuralın seçtiği modeli test bölümünde çalışma başına bir kez ölçer. Tekrarında kayıtlı sonucu gösterir |
| --epochs | Kosinüs takviminin süresini de değiştirir |
| --batch-size, --workers, --seed, --device, --config | `ml.yaml` değerini bu çalışma için değiştirir |
| --output | Çalışmaların üst klasörü |

`--all` ve `--experiment` her seferinde **yeni** bir çalışma oluşturur. Ctrl+C son tamamlanan epoch'u korur. Çıktılar proje OneDrive altındayken `%LOCALAPPDATA%\ChessVision\experiments` klasöründedir.

**Ölçüm (26 Aralık 2026, tek tohum, sentetik doğrulama):** üç model de 975 karenin tamamını doğru bildi. Doğrulama kümesi profilleri ayıramadı. Kayba göre ön aday C'dir (STANDARD, epoch 28). C daha sonra ayrılmış 975 sentetik test karesinde de hata yapmadı ([Faz 8.1 raporu](docs/faz_8_1_raporu.md)). Bunlar gerçek ekran başarısı değildir.

## Faz 6 · CNN ve PyTorch

[Faz 6 mühendislik raporu](docs/faz_6_raporu.md) · [Mimari dersi](docs/54_chessvisionnet_mimarisi.md) · [ML ayarları](ml.yaml)

Bu komutlar ekran yakalamaz. Raporlar proje OneDrive altındayken `%LOCALAPPDATA%\ChessVision\model_runs` klasörüne yazılır. Aynı komut aynı adlı raporu yeniler, ayrı tutmak için `--output` verin.

```powershell
$py = '.\.venv\Scripts\python.exe'
$ver = 'chessvision_v1_20261225_142200_pilot_8d25734c'
& $py -m chessvision model info
& $py -m chessvision model summary
& $py -m chessvision model check-device
& $py -m chessvision model forward-test --dataset $ver
& $py -m chessvision model gradient-check --dataset $ver
& $py -m chessvision model sanity-check --dataset $ver
& $py -m chessvision model benchmark --device cuda
& $py -m chessvision model benchmark-loader --dataset $ver --batch-size 32,64 --workers 0,4
& $py -m chessvision model benchmark --end-to-end --dataset $ver --workers 4 --cache-mib 128
& $py -m chessvision model visualize --dataset $ver
& $py -m chessvision model inspect --dataset $ver
```

| Seçenek | Anlamı |
|---|---|
| --device auto, cuda, cpu | `auto` CUDA hesabı başarısızsa uyarıyla CPU'ya geçer, `cuda` hata verir |
| --batch-size, --workers | Kıyaslamalarda virgüllü liste kabul eder |
| --seed, --config | Tohum ve başka bir ML YAML dosyası |
| --dataset | Sürüm adı veya klasör yolu, verilmezse en son tamamlanan sürüm |
| --json | Terminale özet yerine tam raporu yazar |

`sanity-check` 39 eğitim karesini geçici bir modele ezberletir. Sonuç genelleme başarısı değildir ve ağırlıklar kaydedilmez. Test bölümü bu komutlarla açılmaz.

### Model Inspector

| Tuş | İşlem |
|---|---|
| A / N, C | Önceki veya sonraki kare, sonraki sınıf |
| 1–4 | Blok çıktıları |
| 5 / 6 / 7 / 8 | Kernel'ler, havuzlama, logit ve softmax, katmanlar |
| W | Rastgele ağırlıklar ile geçici ezber ağırlıkları arasında geçiş |
| S / Q | Görünümü kaydet, pencereyi kapat |

Mint renkli satır ağırlıkların kaynağını yazar. İki durumda da çıktılar tanıma başarısının kanıtı değildir.

### Python ile kullanım

```python
from chessvision.dataset.manifest import default_root
from chessvision.ml.data.dataloader import make_loader
from chessvision.ml.data.torch_dataset import open_split
from chessvision.ml.models.registry import build_model

if __name__ == "__main__":  # Windows'ta işçi süreçleri için zorunlu
    root = default_root() / "chessvision_v1_20261225_142200_pilot_8d25734c"
    data = open_split(root, "train", augmentation="standard", cache_mib=128)
    loader = make_loader(data, batch_size=64, workers=4, device="cuda")
    loader.sampler.set_epoch(0)  # her epoch'tan önce
    images, labels = next(iter(loader))
    print(images.shape, labels.shape, build_model()(images).shape)
```

## Faz 5 · Veri artırma ve eğitim verisi

[Faz 5 mühendislik raporu](docs/faz_5_raporu.md) · [Python veri yükleyici örneği](docs/34_veri_yukleme_pipeline.md) · [Profil ayarları](augmentation.yaml)

Bu komutlar ekran yakalamadan çalışır. Yeni bağımlılık gerekmez. 0.4.0'dan geçerken mevcut sanal ortamda `& .\.venv\Scripts\python.exe -m pip install --no-deps -e .` komutuyla kurulu uygulama sürümünü yenileyin. Pilot klasörünün ve dosyalarının adlarını koruyun.

### Mevcut pilotu inceleme

```powershell
$py = '.\.venv\Scripts\python.exe'
$ver = 'chessvision_v1_20261225_142200_pilot_8d25734c'
& $py -m chessvision augment preview --version $ver --preset standard
```

`--version` kullanılmazsa en son tamamlanmış veri sürümü seçilir. Özel bir veri kökünde `--dataset-root` ile `--version` birlikte kullanılabilir. Bir sürüm klasörünün tam yolunu vermek için `--path` kullanın. Varsayılan çalışma dizini OneDrive altında olduğunda Faz 5 çıktıları aşağıdaki yerel klasördedir.

```powershell
$out = Join-Path $env:LOCALAPPDATA "ChessVision\augmentation_runs\$ver"
Invoke-Item (Join-Path $out 'gallery\overview.png')
```

| Tuş | İşlem |
|---|---|
| A / N | Önceki veya sonraki eğitim örneği |
| Boşluk | Aynı örneğin yeni görünümü |
| 1 / 2 / 3 | NONE, LIGHT, STANDARD |
| 4 / 5 / 6 | STRONG, LOCALIZATION, DEGRADATION |
| C / R | Sınıfı değiştir veya başlangıç durumuna dön |
| M / S | Üst veriyi göster veya önizlemeyi açıkça kaydet |
| Q / Esc | Pencereyi kapat |

İnceleyicide solda özgün görüntü, ortada dönüşüm, sağda mutlak kanal farkının dört katı gösterilir. S tuşu yalnızca önizleme kartını `saved` klasörüne yazar. Orijinal veri kümesine yazılmaz.

### Doğrulama, aday çiftler ve deneyler

```powershell
& $py -m chessvision augment validate --version $ver
& $py -m chessvision augment compare --version $ver
& $py -m chessvision augment gallery --version $ver --config .\augmentation.yaml
& $py -m chessvision augment evaluate --version $ver --seed 42 --epoch 0 --views 2
& $py -m chessvision augment benchmark --version $ver --samples 2048
& $py -m chessvision augment preview --version $ver --preset strong
```

- `augment validate` hamleleri tekrar oynatır, pikselleri ve eğitim kanal istatistiklerini doğrular. Sonuçlar dışarıdaki `audit` klasörüne yazılır. Kaynak raporunda yeniden denetim bekleniyorsa açık işaret bulunmaması ve yeni kontrolün geçmesi gerekir. Kaynakta açık bir hata veya işaret varsa yükleme durur.
- İlk kullanımda doğrulama kaydı yoksa denetim otomatik çalışır ve birkaç dakika sürebilir. Manifest veya raporlar sonradan değişirse tekrar `augment validate` çalıştırın. Her yüklemede piksel özeti ayrıca sınanır.
- `compare` yalnızca kaynak incelemesinde farklı bölümlerdeki yakın çiftleri açar. `audit/pairs.csv`, `comparison.json` ve karşılaştırma sayfaları üretir. Test görselleri eğitim galerisine veya rastgele artırmaya girmez.
- `gallery` tüm sınıflarda özgün görüntü ve beş profili gösterir. Örneklerin izleri `gallery/views.json` içindedir. Örnek galerisi değişimi göstermek için sekize kadar görünüm deneyebilir. Ölçümler tüm görünümleri sayar.
- `evaluate` profil verilmezse beş etkin profili eğitim bölümünde çalıştırır. `--preset light --samples 100 --views 3` gibi seçeneklerle sınırlandırabilirsiniz. `benchmark` için varsayılan grup boyutları 1, 16, 32, 64 ve 128'dir. Tek boyut için `--batch-size 32` kullanın.
- `--output` doğrudan çalışma klasörünü seçer. Ayrı deneyleri korumak için farklı klasörler verin. Aynı klasörde aynı adlı ölçüm raporları yenilenir. Veri kümesi içine çıktı vermek engellenir.

### Python arabirimi

```python
from chessvision.augmentation.loader import Dataset
from chessvision.augmentation.presets import preset
from chessvision.dataset.manifest import default_root

root = default_root() / "chessvision_v1_20261225_142200_pilot_8d25734c"
train = Dataset(root, "train", seed=42, config=preset("standard"))
images, labels = next(train.batches(32, epoch=0, layout="CHW"))
assert images.shape == (32, 3, 64, 64)
assert labels.shape == (32,)
result = train.transform(0, train.load(0), epoch=1, view=0)
print(result.operations, result.status, result.rejected)
```

Bağımsız işlem için `augmentation.pipeline.augment` RGB uint8 görüntü, sınıf kimliği, örnek kimliği, bölüm ve `version` alır. Kaynak ve bölüm bilgisini doğru vermek çağıranın sorumluluğundadır. Manifest tabanlı kullanımda `Dataset` bu alanları kendisi alır. Gerçek veriler için `real=True`, ayrılmış stiller için `held_out=True` ile eğitim dönüşümü kapatılır. Güvenilir maske yoksa zemin vurgusu atlanır.

YAML dosyası yalnızca `--config` ile yüklenir. Eksik alanlar profil varsayılanlarından alınır. Olasılıklar ilk seçim içindir. Profilin değişmeden geçme olasılığı, işlem sayısı sınırı, kalite denetimi ve aynı pikseli veren işlemler nihai dağılımı değiştirir. STANDARD için döndürme kapalıdır. Deneysel STRONG en fazla 3° döndürme kullanır. Kenar dolgusu çevredeki RGB medyanından hesaplanır.

## Faz 4 · Sentetik veri kümesi

Üretim çevrimdışı çalışır ve ekranı açmaz. [Mühendislik raporu ve lisanslar](docs/faz_4_raporu.md) pilot ölçümlerini, [etiket tablosu](docs/22_etiketleme.md) 13 sabit sınıfı açıklar.

![Beş taş stilinin karşılaştırması](docs/images/tas_stilleri.png)

### PowerShell ile üretim ve inceleme

Proje kökünde mevcut sanal ortamın Python'unu kullanın. İlk iki üretim komutunun her biri yeni bir sürüm oluşturur. Var olan pilotu incelemek için üretimi atlayın.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m chessvision dataset generate --profile smoke --seed 42
& $py -m chessvision dataset generate --profile pilot --seed 314159
```

Seçim yapılmazsa son tamamlanan sürüm açılır. Üretim otomatik doğrulama ve önizleme içerir. `validate` ve `check-leakage` hamleleri tekrar oynatıp dosyaları baştan denetler. Hızlı okuma için `stats` son kayıtlı raporu gösterir.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m chessvision dataset validate
& $py -m chessvision dataset stats
& $py -m chessvision dataset inspect
& $py -m chessvision dataset preview
& $py -m chessvision dataset check-leakage
& $py -m chessvision dataset evaluate-boards
```

Varsayılan kök `data/datasets` klasörüdür. Windows'ta OneDrive altından çalışırken eşitlemeyi önlemek için `$env:LOCALAPPDATA\ChessVision\datasets` kullanılır. Özel bir kök için `--output`, tam sürüm klasörü için `--path`, kök içindeki klasör adı için `--version` kullanın. Bu makinedeki pilotu seçmek için aşağıdaki komutlar yeterlidir.

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = Join-Path $env:LOCALAPPDATA 'ChessVision\datasets'
$ver = 'chessvision_v1_20261225_142200_pilot_8d25734c'
& $py -m chessvision dataset stats --path (Join-Path $root $ver)
& $py -m chessvision dataset inspect --output $root --version $ver
```

| Tuş | İnceleyicide işlevi |
|---|---|
| A, N veya boşluk | Önceki, sonraki örnek |
| C, S, T, Y | Sınıf, bölüm, tema, taş stili filtrelerini sırayla değiştirir |
| M, D | Tam kayıt bilgisi, benzer çiftleri karşılaştırma |
| F | Soldaki örneği işaretler veya işareti kaldırır |
| R, Q veya Esc | R filtreleri temizler. Q veya Esc pencereyi kapatır |

İşaretler `reports/flags.json` içinde saklanır. Etiketler değişmez. İşaretleri inceleyip çözdükten sonra `validate` komutunu tekrarlayın. `complete.json` üretimin bittiğini bildirir. Kullanıma uygunluk için `reports/quality_report.json` içindeki `training_ready` alanını kontrol edin.

### Ayarlar ve kesintiden sonra devam

Smoke, pilot ve full için sınıf hedefi sırasıyla 20, 500 ve 5.000'dir. Varsayılan profil smoke, tohum 42, protokol `grouped`, strateji `mixed` olur. `opening` daha kısa devam yolları, `capture` daha sık taş alma seçer. `style` protokolü seal tasarımını test için ayırır. Birden çok `--quota` kullanılabilir.

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = Join-Path $env:LOCALAPPDATA 'ChessVision\datasets'
& $py -m chessvision dataset generate --seed 42 --output $root
& $py -m chessvision dataset generate --protocol style --strategy capture --seed 73 --quota empty=16 --resolutions 512 800 --max-attempts 120
```

Ctrl+C ile durdurulan üretimde son tamamlanmış tahta SQLite günlüğünde saklanır. Aynı ortam ve sürüm klasörünü kullanın. Devam komutu kayıtlı planı okur, önceki görüntüleri doğrular ve eksik işlemi yineler. Kesinti doğrulama sırasında olduysa `complete.json` mevcuttur, bu durumda `validate --path` kullanın.

```powershell
$dir = Read-Host 'Yarım kalan sürüm klasörünün tam yolu'
& .\.venv\Scripts\python.exe -m chessvision dataset generate --resume $dir
```

Deneme sınırı varsayılan olarak en büyük kotanın üç katına 40 eklenerek bulunur. Kota açığı varsa süreç başarısızlık kodu döndürür. Denetimi gevşetmeden yeni bir sürüm oluşturun. **65.000 hedefli full profili yalnızca ayrıca başlatılır.** Tahmini alan yaklaşık 1,41 GiB'dir. Gerçek tüketim görsellere bağlıdır.

```powershell
& .\.venv\Scripts\python.exe -m chessvision dataset generate --profile full --seed 42
```

### Kayıtlar ve elle doğrulanmış gerçek görüntüler

`train`, `validation` ve `test` içindeki sınıf dizinleri kayıpsız RGB uint8 PNG içerir. `manifests` altında örnekler CSV ve JSONL, kaynaklar JSONL, sınıflar JSON ve üretim planı YAML olarak tutulur. Örnek yolları sürüme görelidir. `reports` ölçümleri, `previews` sınıf galerilerini içerir. Yüklerken RGB'yi float32'ye çevirip 255'e bölün. OpenCV ile okurken BGR'den RGB'ye geçişi unutmayın.

Gerçek bir Faz 3 klasörünü yalnızca FEN ve yönü kesin olarak biliyorsanız seçin. `white` beyaz, `black` siyah altta demektir. Komut tahta, 64 özgün PNG ve üst verilerin tutarlılığını denetler. Bütün etiketleri görüntülerle karşılaştırın. Y onaylar, başka tuş iptal eder. Kabul edilen veriler ayrı `real_reviewed` klasörüne yazılır. Özgün dosyalara dokunulmaz.

```powershell
$folder = Read-Host 'Seçilen Faz 3 dışa aktarım klasörü'
$fen = Read-Host 'Bilinen altı alanlı FEN'
$side = Read-Host 'Alttaki taraf (white veya black)'
& .\.venv\Scripts\python.exe -m chessvision dataset import-export $folder --fen $fen --orientation $side
```

## Faz 3 · Izgara ve kare inceleme

Önceki sürümden geçerken mevcut sanal ortamda `python -m pip install -e ".[dev]"` komutunu tekrarlayın. Özel YAML dosyasında sürümü 0.11.1 yapın. Eksik `grid` ve `detection` bölümlerinde varsayılanlar kullanılır.

```powershell
python -m chessvision --grid
python -m chessvision --grid --orientation black
python -m chessvision --orientation white
```

Her komut ayrı bir hazır pencere açar. Yön tercihi altta olan tarafı bildirir. `--grid` tespiti de etkinleştirir. İzinli bir masaüstünde boşlukla başlatın. Fareyi karenin üzerinde tutarak değerleri okuyun, sol tıklayarak inceleyin. O tuşu görüntüyü döndürmeden koordinatları günceller. Otomatik yön tahmini yapılmaz. Yardımcı pencereleri yakalanan alanın dışında tutun. H ile performans panellerini gizleyebilirsiniz.

![Sentetik tahta üzerinde ızgara ve seçilen hücre](docs/images/grid.png)

### Yerel dosya ve dışa aktarma

Aşağıdaki işlemler ekranı okumaz. `sample.png` yerine yerel bir görüntünün yolunu girin. Tam görüntüde önce dedektör çalışır. Yalnızca önceden kırpılmış, kenar boşluksuz bir tahta verdiğinizde `--board-only` ekleyin. Bu seçenek görüntünün tamamını tahta kabul eder ve görsel tespit yapmaz.

```powershell
python -m chessvision --extract-grid sample.png --orientation white
python -m chessvision --export-squares sample.png --orientation black
python -m chessvision --extract-grid board.png --board-only
python -m chessvision --export-squares board.png --board-only
python -m chessvision --benchmark-grid
python -m chessvision --evaluate-grid
```

`--extract-grid` bütünlüğü kontrol edip JSON yazdırır. E veya `--export-squares` her çağrıda yeni bir dizin oluşturur. Görüntü dosyaları önce geçici bir dizine yazılır. Başarılı yazımdan sonra küme tek adımda yayımlanır. Hata durumunda yarım küme son ad altında görünmez. PNG kodlama ve disk yazımı sırasında önizleme kısa süre durabilir.

```text
data/exports/board_<zaman>_<benzersiz_kimlik>/
  board.png               Özgün BGR tahta
  metadata.json           Sürüm, kare kimliği, yön, sınırlar, kutular, istatistikler
  squares/                a1.png … h8.png, özgün 64 hücre
  normalized/             İsteğe bağlı, standart boyutta 64 renkli PNG
```

Dosya adları yalnızca konumu gösterir. Görüntüler taş sınıfı etiketi içermez. `normalized/` içindeki PNG'ler 8 bit renklidir. RGB float32 değerleri bellek içinde üretilir. Görsel kontrol için [inceleme penceresi](docs/images/inspector.png) ve [toplu görünüm](docs/images/squares.png) örneklerine bakın.

### Python ile kare işleme

```python
from chessvision.detection.synthetic import Scene, render_scene
from chessvision.grid import GridExtractor
from chessvision.grid.grid_validator import validate_grid
from chessvision.grid.square_processor import batch, process

scene = Scene(size=497, pieces=16)
frame = render_scene(scene)
grid = GridExtractor().extract(frame, scene.box, frame_id="demo-1")
validate_grid(grid)
cell = grid.squares[0]
print(cell.algebraic, cell.frame_box, cell.statistics)
print(cell.image.shape, cell.normalized.shape)
print(batch(grid).shape, batch(grid, layout="CHW").shape)
print(process(cell.image, mode="gray").shape)
```

Dedektör sonucunda önce `result.detected` kontrol edilir. Olumluysa `scene.box` yerine `result.bounding_box` verilebilir. Kutuyu atlamak yalnızca önceden kırpılan bir tahtada uygundur. `GridExtractor` görüntüyü BGR uint8 biçiminde bekler. İki eksen en az sekizer piksel olmalıdır. Sınırlar `round(i * uzunluk / 8)` ile hesaplanır ve yarı açık dilimlerde kullanılır. Görsel sıra sol üstte 0'dan başlayıp sağ altta 63'te biter.

Tek bir tahta kopyası özgün pikselleri korur. Hücrelerin salt okunur görünümleri bu kopyayı bellekte tutar. Yazmak için `cell.image.copy()` kullanın. Geometri konuma ve boyuta göre önbelleğe alınır. İstatistikler ve `cell.normalized` ilk erişimde hesaplanır. Canlı görüntüde tespit kutusu güncel görüntüde tekrar doğrulanır ve kaynak kare değiştiğinde önceki piksel verileri kullanılmaz.

## Faz 2 kullanımı

```powershell
python -m chessvision --detect-board
python -m chessvision --detection-debug
```

Bu iki komut da yakalama için boşluk tuşunu bekler. Aşağıdaki işlemler fiziksel ekran gerektirmez. Örnek komutları etkin sanal ortamda proje kökünden çalıştırın.

```powershell
python -m chessvision --generate-samples 50
$folder = Get-ChildItem .\artifacts\samples -Directory | Sort-Object Name -Descending | Select-Object -First 1
python -m chessvision --detect-image (Join-Path $folder.FullName "sample_0000.png")
python -m chessvision --benchmark-detection
python -m chessvision --evaluate-detection
```

`--detect-image` yerel PNG veya JPEG dosyasından JSON üretir. Tahta bulunmazsa `detected` yanlış, `bounding_box` boş olur. `rejection_reason` gerekçeyi verir. Tanılama puanları ve aday listesi aynı çıktıda yer alır.

![Sentetik görüntü üzerinde bulunan tahta](docs/images/detection.png)

**Python arabirimi** bağımsız bir BGR karesiyle çalışır.

```python
from chessvision.detection.board_detector import BoardDetector
from chessvision.detection.models import scale_box, translate
from chessvision.detection.synthetic import Scene, render_scene

frame = render_scene(Scene())
result = BoardDetector().detect(frame)
if result.bounding_box:
    print(result.bounding_box)
    print(translate(result.bounding_box, -1600, 100))
    print(scale_box(result.bounding_box, (960, 640), (480, 320)))
```

Kutular girdi karesinde `(x, y, genişlik, yükseklik)` biçimindedir. Sol ve üst kenarlar dahil, sağ ve alt kenarlar hariçtir. Köşeler sol üstten başlayarak saat yönünde dış sınırlardır. Masaüstüne dönüşümde yakalama bölgesinin başlangıcı eklenir. Önizlemeye dönüşümde her iki kenar gerçek gösterim boyutuna ölçeklenir. Tahta panelinin genişliği hesaba katılmaz. `crop` özgün kare koordinatlarını kullanır.

### Pencere kontrolleri

| Tuş | İşlev |
|---|---|
| Boşluk | Yakalamayı başlatır, duraklatır veya sürdürür. |
| Q veya Esc | Pencereyi kapatır ve kaynağı serbest bırakır. |
| S | Son özgün renkli kareyi kayıpsız PNG olarak kaydeder. Duraklatılmışken de çalışır. |
| G | Renkli ve gri önizleme arasında geçiş yapar. |
| H | Performans bilgilerini gösterir veya gizler. |
| R | Son kareyi özgün renkleriyle dondurur. Sol fare tuşuyla sürükleyip bırakın. Tekrar R iptal eder. |
| F | Seçili monitörün tamamına döner. |
| M | Sonraki monitörü hazır durumda açar. Yakalamak için tekrar boşluğa basın. |
| + veya − | En boy oranını koruyarak görüntüleme alanını büyütür veya küçültür. |
| D | Otomatik tespiti açar veya kapatır. |
| V | Tespit açıkken kenarları, adayları, ızgarayı ve puanları gösterir veya gizler. |
| B | Bulunan tahtanın renkli görüntüsünü sağda gösterir veya gizler. |
| T | Takip kutusunu ve önceki sonucu temizler. |
| K | Mevcut karede kutuyu doğrular ve özgün çözünürlükte `data/screenshots/boards/board_*.png` olarak kaydeder. |
| I | Izgarayı açar veya kapatır. Gerektiğinde tespiti etkinleştirir. |
| O | Beyaz altta ve siyah altta arasında geçiş yapar. |
| C | Izgaradaki cebirsel koordinatları gösterir veya gizler. |
| P | Seçili kareyi inceleme penceresini açar veya kapatır. Sol tıklamayla kare seçilir. |
| J | 64 kareyi aynı görsel sırada ayrı bir pencerede gösterir. |
| E | Doğrulanmış mevcut tahtayı, 64 hücreyi ve üst verileri dışa aktarır. |

Seçim sırasında görüntü akışı durur. Dikdörtgenin iki uç pikseli de seçime dahildir. Tekrar seçim yapmak mevcut alanın içinde daha küçük bir bölge seçer. Duraklatılmışken alan değiştirirseniz yeni kare için boşluğa basın. Seçim sırasında R, Q, Esc ve S kullanılabilir.

S kaydı için örnek ad `data/screenshots/capture_20261224_153045_123456.png`. Aynı isim varsa sayısal ek kullanılır. Mevcut dosya üzerine yazılmaz. Kaydetme sonucu önizlemede ve günlükte bildirilir. Görüntüdeki performans paneli, duraklatma bildirimi ve gri ton seçeneği yalnızca önizleme kopyasını etkiler. Aynı ekranı yakalıyorsanız masaüstünde zaten görünen önizleme penceresi kaynak görüntünün bir parçası olabilir. Önizlemeyi seçilen alanın dışına veya başka bir monitöre taşıyın.

## Ayarlar

Varsayılan dosya çalışma dizinindeki [config.yaml](config.yaml). `--config` ile başka bir dosya seçilebilir. Göreli kayıt yolları ve günlük dizini yapılandırma dosyasının bulunduğu klasöre göre çözülür. Komut satırındaki monitör, FPS, gri tonlama ve panel seçenekleri ilgili YAML ayarlarına göre önceliklidir.

| Alan | Varsayılan | Açıklama |
|---|---|---|
| application.name | ChessVision AI | Pencere adının ön eki |
| application.version | "0.11.1" | Kurulu paket sürümüyle aynı olmalı |
| capture.monitor | 1 | Fiziksel monitör listesinde 1'den başlayan sıra |
| capture.target_fps | 30 | 1–1000 arasında tam sayı, erişilebilir hız donanıma bağlı |
| capture.mode | full | `full` veya `region` |
| capture.region | null | Tam ekranda boş, bölgede dört tam sayı |
| preview.width, preview.height | 960, 540 | Önizlemenin sığacağı kutu, her kenar 1–8192 piksel |
| preview.show_hud | true | Performans paneli |
| preview.grayscale | false | Gri tonlu önizleme |
| logging.level | INFO | Örneğin DEBUG, INFO, WARNING, ERROR veya CRITICAL |
| screenshots.directory | data/screenshots | PNG hedefi |
| performance.rolling_window | 60 | Son 1–100000 kare aralığı |
| detection.enabled, detection.debug | false, false | Tespiti ve tanılama katmanını ayrı ayrı etkinleştirir |
| detection.min_size, detection.max_size | 80, null | Piksel cinsinden alt sınır ve isteğe bağlı üst sınır. Üst sınır en fazla görüntünün kısa kenarıdır. |
| detection.aspect_tolerance | 0,06 | Kenar farkının uzun kenara oranı için tolerans, 0'dan büyük ve en fazla 0,30 |
| detection.acceptance, detection.rejection | 0,78 ve 0,65 | Yeni tespit ve mevcut kutuyu koruma eşikleri. İkincisi daha küçük olmalı. |
| detection.interval_ms, detection.validation_ms | 350 ve 120 | Sonuç sonrasında arama ve doğrulama bekleme süresi, 1–60000 ms |
| detection.max_misses | 2 | Tam aramaya dönmeden önce başarısız yerel doğrulama sayısı, 1–100 |
| detection.candidate_limit | 16 | Ayrıntılı puanlanacak en fazla aday sayısı, 1–128 |
| detection.weights | [YAML](config.yaml) | shape, grid, alternating, periodicity ve boundary ağırlıkları 0–1 aralığında olmalı. Toplamları pozitif olmalı. |
| grid.enabled, grid.labels | false, true | Izgara ve hücre adlarının görünürlüğü |
| grid.orientation | white | Alttaki taraf, white veya black |
| grid.size | 64 | Standart kenar uzunluğu, 32, 48, 64, 96 veya 128 piksel |
| grid.inner_margin | 0 | Her kenardan çıkarılan kaynak piksel sayısı, bir tam hücreyi silemez |
| grid.export_standardized | true | Standart boyuttaki ikinci PNG kümesini de üretir |
| grid.directory | data/exports | Küme dizini, göreli yollar YAML konumuna göredir |
| tracking.enabled | true | Canlı penceredeki oyun takibi |
| tracking.recovery | true | Kaçan tek konumu ve yeni dalı arama |
| tracking.max_candidates, tracking.max_search_ms | 20000, 50 | Bir aramanın üst sınırları |
| tracking.grace_ms | 800 | Açıklanamayan tahta için uyarıdan önceki bekleme |
| tracking.queue | 64 | Bekleyebilecek onaylı konum sayısı |
| tracking.moved_ms | 900 | MOVE_DETECTED yazısının görünme süresi |
| tracking.assist | true | Şüpheli tahtayı, uyan tek yasal hamleyle açıkla |
| tracking.max_hidden | 8 | Açıklanamadan kalabilecek en çok kare |
| live.assist_ms | 500 | Şüpheli okumanın kanıt sayılması için durağan kalma süresi |
| engine.enabled | true | Motor sayfaları |
| engine.path | null | Başka bir UCI motorunun yolu. `null` kurulu kopyayı bulur |
| engine.threads, engine.hash_mb | 4, 256 | İş parçacığı ve bellek tablosu (MiB) |
| engine.multipv | 3 | Aday hamle sayısı, 1–5 |
| engine.preset | BALANCED | QUICK, BALANCED, DEEP, DEPTH 10 / 15 / 20 / 25 veya CUSTOM |
| engine.show_wdl | true | Kazanma, beraberlik, kayıp oranları |
| engine.custom | 18, 10000, null | CUSTOM için derinlik, süre (ms) ve düğüm. İlk dolan sınır bitirir |
| engine.cap_ms | 60000 | Derinlik aramasının en uzun süresi |
| engine.cache_size | 256 | Bellekte tutulan bitmiş analiz sayısı |
| engine.startup_s, engine.stop_s | 15, 3 | Açılış ve durma için beklenen en uzun süre |
| engine.max_restarts | 3 | Bir dakikadaki en çok otomatik yeniden başlatma |

YAML dosyasında ondalık ayırıcı olarak nokta kullanılır. Minimum kenar ayarı 32–100000 arasında tam sayı olmalıdır. Çok küçük tahtalarda güvenilir renk ve kenar ölçümü zorlaşır.

Belirli bir alanla başlamak için yalnızca `capture` bölümünü aşağıdaki gibi değiştirin. Örnek için monitörün bu alanı içermesi gerekir.

```yaml
capture:
  monitor: 1
  target_fps: 30
  mode: region
  region: [100, 80, 640, 640]
```

Sıra soldan uzaklık, üstten uzaklık, genişlik ve yüksekliktir. Başlangıç masaüstü koordinatıdır. Soldaki veya üstteki monitörlerde negatif olabilir. Alan tek bir monitörün sınırları içinde kalmalıdır. `--monitor` kullanırken mutlak koordinatları yeni monitöre göre güncelleyin.

## Mimari

```text
src/chessvision/
  engine/
    cli.py, benchmark.py           engine komutları ve ölçümler
    engine_config.py               Ayarlar, sınırlar, hazır ayarlar
    installation.py                Motoru bulma, indirme, özet denetimi
    position.py                    Doğrulanmış konum, bitmiş oyun, FEN ve PGN
    stockfish_engine.py            UCI süreci
    analysis_service.py            İş parçacığı, iptal, eski sonuç reddi
    engine_events.py, engine_health.py  Durumlar ve ölçümler
    evaluation.py, principal_variation.py, analysis_result.py  Puan, yol, sonuç
    analysis_cache.py              Sınırlı önbellek
    view.py, panel.py              Analiz ve tanılama sayfaları
  specialist/
    cli.py                         specialist komutları
    settings.py                    specialist.yaml doğrulaması
    positions.py                   Konum planı, PGN ve toplama kılavuzu
    squares.py                     Zemin, silüet, vurgu ve alfa matlama
    reference.py                   Referans çözümlemesi ve galeri
    store.py                       Değişmez depo, revizyon, geri alma, denetim
    coverage.py                    Kontrol listesi ve eksik birleşimler
    export.py                      Konum düzeyinde bölme ve 64×64 sürüm
    rendering.py                   Kesilen taşlarla eğitim tahtası çizimi
    training_data.py               Tema koruyan artırma, standardizasyon
    baseline.py                    Şablon eşleştirme, Model C, tanılama
    matching.py                    MSE, NCC ve siluet ölçüleri, ölçü seçimi
    viewer.py                      Specialist Evaluation Inspector
    studio.py, desktop.py, dialogs.py  Dataset Studio
  tracking/
    cli.py                         track komutları
    board_converter.py             64 sınıf ile taş yerleşimi
    fen_manager.py                 Altı FEN alanı, bilinmeyenler, doğrulama
    move_detector.py, recovery.py  Yasal hamle ve sınırlı kurtarma araması
    game_state.py, tracker.py      Oyun ağacı ve durum makinesi
    service.py                     İş parçacığı ve sınırlı kuyruk
    session.py, pgn_exporter.py    Yerel oturum ve PGN
    diagnosis.py                   Teşhis kaydı ve ekransız yineleme
    view.py, panel.py, inspector.py  Sayfalar, tuşlar, adım adım oynatma
    scenarios.py, stress.py, evaluation.py  Hikâyeler ve ölçümler
  live/
    cli.py, app.py, view.py        Komut, pencere, tuşlar, çizim
    controller.py                  Yakalama ve tanıma iş parçacıkları
    recognizer.py                  Bir kareden bir BoardState üretir
    inference_engine.py            Özel CNN ve şablon motorları
    temporal_filter.py, board_state.py, stability.py  Kararlılık ve geçmiş
    confidence.py, placement.py    Şüphe denetimleri
    overlay.py, explain.py         Rozet ayırma ve ret nedenleri
    frame_manager.py, performance.py  Tek karelik kutu ve sayaçlar
    scenes.py, transitions.py, replay.py  Çizilmiş diziler ve oynatma
    robustness.py, evaluation.py   Çevrimdışı ölçümler
  ml/
    cli.py                         model komutları
    specialist/                    Protokol, eğitim, seçim, son ölçüm, hız, rapor
    training/cli.py                train komutları
    training/optimizer.py          Ağırlık azaltma grupları ve kosinüs takvimi
    training/trainer.py            Eğitim ve değerlendirme döngüleri
    training/runner.py             Sıralı deneyler, seçim ve devam etme
    training/experiment.py         Çalışma klasörü, özetler ve süreç kilidi
    training/metrics.py            Karışıklık matrisi, F1 ve seçim kuralı
    training/final_test.py         Test bölümünün tek seferlik ölçümü
    training/analysis.py           Hata grupları ve eşli karşılaştırma
    training/reporting.py          Türkçe grafikler ve karşılaştırma raporu
    training/monitoring.py         GPU, bellek ve ilerleme satırı
    core/configuration.py          ml.yaml doğrulaması
    core/device.py                 CUDA hesabı ve cihaz seçimi
    core/reproducibility.py        Tohum ve belirlenebilir algoritmalar
    core/checkpoints.py            Atomik kayıt ve kısıtlı yükleme
    models/                        Bloklar, ağ, başlatma, isim kaydı, özet
    data/torch_dataset.py          Tensör bağdaştırıcısı ve paylaşılan önbellek
    data/dataloader.py             Epoch taşıyan örnekleyici ve işçiler
    diagnostics/                   Forward, gradyan, kıyaslama, görseller, inceleyici
  augmentation/
    audit.py, review.py            Dış raporlar ve çift karşılaştırması
    loader.py, pipeline.py         Seçmeli yükleme ve bellek içi dönüşümler
    reproducibility.py, models.py  Örnek bazlı tohum ve yapılandırma
    transforms.py, presets.py      İşlem bileşimi ve profiller
    geometric.py, masks.py         Afin dönüşüm ve silüet kontrolü
    photometric.py, degradation.py Renk ve görüntü kalitesi
    validation.py, statistics.py   Denetim ve ölçümler
    preview.py, cli.py             İnceleyici, galeriler ve komutlar
  dataset/
    classes.py, models.py          Etiket sözleşmesi ve üretim planı
    position_generator.py          Yasal oyunlar, FEN ve hamle geçmişi
    board_renderer.py, themes.py   Kesin geometri ve yüzeyler
    piece_assets.py, labeler.py    Silüetler ve konumdan etiketleme
    dataset_builder.py, manifest.py Örnekleme, kontrol noktaları ve dosyalar
    dataset_splitter.py            Gruba göre bölüm ve sınıf kotaları
    deduplication.py               Piksel eşitliği ve yakın çiftler
    quality_control.py             Bütünlük ve kaynak denetimi
    statistics.py, evaluation.py   Görsel raporlar ve ayrı tespit ölçümü
    dataset_inspector.py           Klavyeyle inceleme ve işaretleme
    real_import.py, cli.py         Elle doğrulama ve veri komutları
  __main__.py, cli.py              Komut satırı ve yaşam döngüsü
  capture/
    monitor_manager.py             Ekran listesi, fiziksel koordinatlar, DPI
    screen_capture.py              MSS, kare zamanlaması ve kaynak yönetimi
  processing/
    image_converter.py             Renk, boyut, kırpma ve görüntü bilgileri
    screenshots.py                 Çakışmaya dayanıklı PNG kaydı
  detection/
    board_detector.py, models.py   Tespit arabirimi, kutular, sonuçlar, ayarlar
    candidate_generator.py         İzdüşüm ve kontur adayları
    grid_validator.py              İç çizgiler ve geometrik düzeltme
    color_analyzer.py              Renk örnekleme ve dış kenar kontrolü
    confidence.py                  Ağırlıklı puan ve kabul kuralları
    board_tracker.py               Kutu doğrulama, yerel ve tam arama
    synthetic.py, evaluation.py    Yapay sahneler, ölçümler ve raporlar
  grid/
    grid_extractor.py, models.py   Geometri, tahta kopyası ve 64 kare
    coordinate_mapper.py           Yön, ekran ve önizleme dönüşümleri
    square_processor.py            Renk, yeniden boyutlandırma ve toplu diziler
    grid_validator.py, exporter.py  Bütünlük doğrulama ve PNG kümeleri
  grid_evaluation.py               Sentetik ölçüm ve konum hatası deneyleri
  visualization/
    grid_view.py                   Izgara, fare seçimi ve yardımcı pencereler
    board_overlay.py               Tek iş parçacığında tespit ve önizleme çizimi
    preview.py                     Klavye olayları ve pencere durumları
    render.py, selection.py        Önizleme, panel ve fare koordinatları
  core/
    config.py, logger.py           YAML ve boyutu sınırlı JSON günlükleri
    performance.py                 Süre, hız, CPU, RAM ve kıyaslama
tests/                             Yapay verilerle birim testleri
tests/ml/                          Model, veri hattı ve komut testleri
tests/integration/                 Açık izinli gerçek ekran testi
data/{samples,screenshots,datasets}/
artifacts/{samples,development,heldout,grid}/  Yapay örnek ve raporlar
models/     logs/     docs/
```

MSS'ten gelen BGRA tamponu NumPy ile okunur. `ScreenCapture.grab()` çağrısı her seferinde bağımsız, yazılabilir, C düzeninde bitişik `uint8` bir BGR dizisi döndürür. Şekil `(yükseklik, genişlik, 3)`, indeksleme `frame[y, x, kanal]` biçimindedir. Belleğin sahibi çağırana dönen dizidir. Sonraki yakalamalar eski kareyi değiştirmez. Kırpma, boyutlandırma, renk dönüşümleri ve önizleme de bağımsız sonuçlar üretir. Üretici kare kuyruğu tutmaz.

Aşağıdaki kütüphane örneğini yalnızca yerel ekran yakalamaya izin verildiğinde çalıştırın. Nesne oluşturulduğunda bekler. `resume()` sonrasında `grab()` tek kareyi hemen okur. `frames()` ise FPS sınırını gözetir. Kaynağı açtığınız iş parçacığında kullanın.

```python
from time import perf_counter
from chessvision.capture.monitor_manager import enable_dpi_awareness
from chessvision.capture.screen_capture import ScreenCapture
from chessvision.processing.image_converter import metadata

enable_dpi_awareness()
with ScreenCapture(monitor=1, target_fps=30) as camera:
    camera.resume()
    print(metadata(camera.grab()))
    for frame in camera.frames(until=perf_counter() + 2):
        print(frame.shape)
    camera.pause()
```

## Test ve kalite kontrolleri

Aşağıdaki komutlar etkin sanal ortamda çalıştırılır. Normal testlerde diziler ve sahte aygıtlar kullanılır. Masaüstü testi varsayılan olarak atlanır. Gerçek motor testleri (`-m stockfish`) Stockfish kurulu değilse atlanır.

```powershell
python -m pytest
python -m pytest --cov=chessvision --cov-report=term-missing
python -m coverage report -m
python -m ruff check .
python -m ruff format --check .
```

Gerçek ekran testi tek kare okur, dosya kaydetmez. Açık izin verdiğinizde bunu ayrı bir PowerShell oturumunda çalıştırabilirsiniz.

```powershell
$env:CHESSVISION_ALLOW_CAPTURE = '1'
try {
    python -m pytest -m desktop tests/integration
} finally {
    Remove-Item Env:CHESSVISION_ALLOW_CAPTURE
}
```

### Sentetik tespit değerlendirmesi

Geliştirme kıyaslaması 30 pozitif ve 15 negatif örnek kullanır. Nihai değerlendirme 300 pozitif ve 150 negatif örnek kullanır. Rastgele tohumlar geliştirmede `4i` ve `4i+1`, ayrı tutulan kümede `4i+2` ve `4i+3` olur. İlk sayı negatif, ikincisi pozitif örneği üretir. Her çalıştırma yeni bir dizine JSON ve CSV özeti, görüntü bazında CSV kayıtları ve mevcut her sonuç türünden en fazla beş örnek yazar. Görsellerde mavi gerçek kutuyu, yeşil kabul edilen kutuyu, turuncu en yüksek puanlı reddi gösterir.

0.2.0 ölçümünde 299 doğru pozitif, 1 yanlış negatif ve 0 yanlış pozitif görüldü. Ortalama eşleşme IoU değeri 0,99787 oldu. Bu sonuçlar yalnızca sentetik görüntüler için geçerlidir. Ayrıntılar [değerlendirme dersinde](docs/11_iou_ve_model_degerlendirme.md) yer alır. Sonraki sürümler bu rapordan yararlanarak ayarlanırsa yeni bir bağımsız değerlendirme kümesi kullanılmalıdır.

### Izgara değerlendirmesi

`--benchmark-grid` altı boyutun her birinde 30 tekrar yapar. Önbelleksiz geometri, önbellekli özgün hücre çıkarma ve yeni RGB float32 toplu dizi hazırlama sürelerini ayrı ölçer. PNG, görüntüleme ve dedektör süreleri bu kıyaslamanın dışındadır.

`--evaluate-grid` 1.000.001 + 4i tohumlarıyla 300 yeni pozitif sahne üretir. `artifacts/grid/` altında yeni bir dizine `summary.json`, `boards.csv` ve `offsets.csv` yazar. Referans çizgileri üreticinin özgün piksel sınırlarından türetilir. Yeniden ölçeklenmiş sahnelerde karşılaştırma kesirli geçiş konumlarını kullanır. Sınır hatası, dokuz yatay ve dokuz dikey konumun mutlak farkları üzerinden hesaplanır.

0.3.0 ölçümünde 295 tahta bulundu. 18.880 hücrede ortalama IoU 0,98488 oldu. Hücrelerin %90,06'sı en az 0,95 IoU sağladı. Bulunamayan beş tahtanın 320 hücresi de paydaya katıldığında oran %88,56 oldu. Yeniden birleştirme hatası sıfır pikseldi. [Konum hatası deneyi](docs/18_veri_on_isleme.md) küçük tahtaların hassasiyetini açıklar.

### Fiziksel ekran kıyaslaması

Aşağıdaki komutların her biri **hemen gerçek ekran yakalamaya başlar**. Pencere açmaz, görüntü kaydetmez. İzinli ortamda istediğiniz süreyi seçin.

```powershell
python -m chessvision --benchmark 10
python -m chessvision --monitor 1 --fps 30 --benchmark 30
python -m chessvision --benchmark 60
```

Süre 1–3600 tam saniye olabilir. JSON sonucu geçen süreyi, kare sayısını, kaçırılan zaman aralıklarını, ortalama ve uç FPS değerlerini, ortalama ve P95 yakalama süresini ve örneklenen tepe RSS değerini içerir. Ölçüm MSS okumasını ve BGR dönüşümünü kapsar. Paneldeki işlem süresi önizleme boyutlandırmasını ve isteğe bağlı gri dönüşümü ölçer. Panel çizimi, pencere sunumu ve bilinçli bekleme işlem süresine dahil değildir. CPU sistem genelinde, RAM uygulama süreci için ölçülür. [Ölçümlerin yorumu](docs/05_performans_analizi.md).

### Elle doğrulama

1. Ekranları listeleyin. Hazır penceresinin kendiliğinden canlı görüntü göstermediğini doğrulayın.
2. İzinli bir masaüstünde boşluğa basın. Görüntünün güncellendiğini ve ikinci basışla donduğunu kontrol edin.
3. G ve H tuşlarını deneyin. R ile belirgin bir dikdörtgen seçip gerçek köşeleri karşılaştırın. F ile tam ekrana dönün.
4. Eşitleme ayarlarını kontrol ettikten sonra S ile iki kayıt alın. Yeni dosya adlarını, özgün boyutları, renkleri ve panelin kayda eklenmediğini kontrol edin.
5. İkinci ekran varsa M ile değiştirin. Negatif konum ve farklı DPI ölçeklerinde seçim sınırlarını kontrol edin. Q veya Esc ile çıkın.
6. Tespit için ayrı bir oturumda D ile tespiti, boşlukla yakalamayı başlatın. V ile kutuları inceleyin. B ile tahtayı karşılaştırın. Tahtayı taşıyın, ölçekleyin ve gizleyin. T ile takip sıfırlanmalı. K ile kaydedilen dosya ek çizim içermemeli. Önizlemeyi yakalama bölgesinin dışında tutun.
7. Q ile çıkın. Fiziksel kıyaslamayı yalnızca izinli bir masaüstünde ayrı çalıştırın. 1920 × 1080 için 30 FPS bir performans hedefidir.

## Sorun giderme ve sınırlar

- **Tahta bulunamıyor.** Küçük, az kontrastlı, kısmen kapalı veya perspektifli tahtalarda tespit başarısız olabilir. Tahtayı büyütün ya da R ile çevredeki panelleri çıkarın. Gerçek bir 8×8 dama deseni görsel olarak boş satranç tahtasından ayırt edilemeyebilir. Birden çok geçerli tahtada en yüksek puanlı kutu seçilir.
- **Gecikmeli kutu.** Yakalama ve tespit ayrı hızlarda çalışır. Tek çalışan işçi meşgulken yeni kareler sıraya girmez. Aralık boyunca eski kutu kısa süre görünebilir. K kayıttan önce o anki kareyi yeniden doğrular.

- **Paket bulunamıyor.** Doğru Python'u kontrol edin ve düzenlenebilir kurulumu yenileyin. Proje taşındıysa sanal ortamı yeni konumda yeniden oluşturun.
- **Yapılandırma hatası.** Proje kökünden çalıştırın veya `--config` kullanın. Bilinmeyen anahtar, yanlış tür, hatalı sürüm ve sınır dışı alan reddedilir.
- **Monitör değişti.** Aktif kaynak yaklaşık saniyede bir yeniden denetlenir. Değişiklik algılanırsa önizleme yakalamayı durdurur. M ile kaynağı yenileyin, konumunu kontrol edin ve boşlukla başlatın. Başsız kıyaslama hata koduyla sonlanır.
- **Yanlış ölçek veya siyah görüntü.** Windows için monitör başına DPI farkındalığı istenir. Ekran ölçeğini değiştirdiyseniz uygulamayı yeniden başlatın. Kilitli, korumalı veya etkileşimsiz bir oturumda yakalama kullanılamayabilir. Yalnızca Windows 11 hedef ortamı incelendi.
- **Düşük hız.** Daha küçük bir bölge veya önizleme seçin. Diskte PNG kodlama ve kaydetme eşzamanlıdır, kısa bir duraklamaya neden olabilir. Çok dar alanlarda panel okunmayabilir.
- **Kayıt başarısız.** Yazma iznini, boş alanı ve `logs/chessvision.log` dosyasını kontrol edin. JSON günlükleri 1 MB sınırında döner ve üç yedek tutulur.
- **PyTorch bulunamadı veya CUDA kapalı.** `model check-device` çıktısına bakın. `CPU-only PyTorch build` yazıyorsa kurulumu `cu132` adresiyle yenileyin.
- GPU `chessvision model`, `train`, `specialist` ve `live` komutlarında kullanılır. Eğitilmiş ağırlıklar depoya konmaz, çalışma klasöründe durur. Satranç motoru ayrıca kurulur, depoya konmaz. Uygulama otomatik hamle yapmaz. Paket sürümünün kaynağı `pyproject.toml` dosyasıdır.

## Türkçe dersler

1. [Dijital görüntü ve piksel](docs/01_dijital_goruntu.md)
2. [NumPy, matrisler ve tensörler](docs/02_numpy_ve_matrisler.md)
3. [OpenCV temelleri](docs/03_opencv_temelleri.md)
4. [Ekran yakalama](docs/04_ekran_yakalama.md)
5. [Performans analizi](docs/05_performans_analizi.md)
6. [Tahta tespiti](docs/06_tahta_tespiti.md)
7. [Kenar tespiti](docs/07_kenar_tespiti.md)
8. [Kontur analizi](docs/08_kontur_analizi.md)
9. [Renk analizi](docs/09_renk_analizi.md)
10. [Güven skoru](docs/10_guven_skoru.md)
11. [IoU ve değerlendirme](docs/11_iou_ve_model_degerlendirme.md)
12. [Nesne takibi](docs/12_nesne_takibi.md)
13. [Izgara çıkarma](docs/13_izgara_cikarma.md)
14. [Koordinat sistemleri](docs/14_koordinat_sistemleri.md)
15. [Görüntü kırpma](docs/15_goruntu_kirpma.md)
16. [Normalizasyon](docs/16_normalizasyon.md)
17. [Tensör boyutları](docs/17_tensor_boyutlari.md)
18. [Veri ön işleme](docs/18_veri_on_isleme.md)
19. [Makine öğrenmesine giriş](docs/19_makine_ogrenmesine_giris.md)
20. [Denetimli öğrenme](docs/20_denetimli_ogrenme.md)
21. [Veri kümesi oluşturma](docs/21_veri_kumesi_olusturma.md)
22. [Etiketleme](docs/22_etiketleme.md)
23. [Eğitim, doğrulama ve test](docs/23_train_validation_test.md)
24. [Sınıf dengesizliği](docs/24_class_imbalance.md)
25. [Veri sızıntısı](docs/25_data_leakage.md)
26. [Veri kalitesi](docs/26_veri_kalitesi.md)
27. [FEN biçimi](docs/27_fen_formati.md)
28. [Veri artırma](docs/28_data_augmentation.md)
29. [Geometrik dönüşümler](docs/29_geometrik_donusumler.md)
30. [Fotometrik dönüşümler](docs/30_fotometrik_donusumler.md)
31. [Görüntü gürültüsü](docs/31_goruntu_gurultusu.md)
32. [Normalizasyon ve standardizasyon](docs/32_normalizasyon_ve_standardizasyon.md)
33. [Batch ve epoch](docs/33_batch_ve_epoch.md)
34. [Veri yükleme hattı](docs/34_veri_yukleme_pipeline.md)
35. [Sentetik ve gerçek görüntüler arasındaki alan farkı](docs/35_domain_gap.md)
36. [Aşırı öğrenme ve genelleme](docs/36_overfitting_ve_generalization.md)
37. [Yapay sinir ağları](docs/37_yapay_sinir_aglari.md)
38. [Perceptron](docs/38_perceptron.md)
39. [Ağırlık ve bias](docs/39_agirlik_ve_bias.md)
40. [Evrişim](docs/40_convolution.md)
41. [Kernel ve özellik haritası](docs/41_kernel_ve_feature_map.md)
42. [Stride ve padding](docs/42_stride_ve_padding.md)
43. [ReLU](docs/43_relu.md)
44. [Max pooling](docs/44_max_pooling.md)
45. [Batch normalization](docs/45_batch_normalization.md)
46. [Dropout](docs/46_dropout.md)
47. [Tam bağlı katman](docs/47_fully_connected.md)
48. [Softmax](docs/48_softmax.md)
49. [Cross-entropy kaybı](docs/49_cross_entropy_loss.md)
50. [Geri yayılım](docs/50_backpropagation.md)
51. [Gradient descent](docs/51_gradient_descent.md)
52. [AdamW](docs/52_adamw.md)
53. [GPU ve CUDA](docs/53_gpu_ve_cuda.md)
54. [ChessVisionNet mimarisi](docs/54_chessvisionnet_mimarisi.md)
55. [Model eğitimi](docs/55_model_egitimi.md)
56. [Training loop](docs/56_training_loop.md)
57. [Learning rate](docs/57_learning_rate.md)
58. [Weight decay](docs/58_weight_decay.md)
59. [Learning rate scheduler](docs/59_learning_rate_scheduler.md)
60. [Epoch ve iteration](docs/60_epoch_ve_iteration.md)
61. [Accuracy ve loss](docs/61_accuracy_ve_loss.md)
62. [Precision, recall ve F1](docs/62_precision_recall_f1.md)
63. [Confusion matrix](docs/63_confusion_matrix.md)
64. [Overfitting analizi](docs/64_overfitting_analizi.md)
65. [Checkpoint ve resume](docs/65_checkpoint_ve_resume.md)
66. [Kontrollü deney tasarımı](docs/66_kontrollu_deney_tasarimi.md)
67. [Model seçimi](docs/67_model_secimi.md)
68. [Alan kayması](docs/68_domain_shift.md)
69. [Görülmemiş stile genelleme](docs/69_unseen_style_generalization.md)
70. [Modelin dayanıklılığı](docs/70_model_robustness.md)
71. [Softmax güven skoru](docs/71_softmax_guven_skoru.md)
72. [Model kalibrasyonu](docs/72_model_calibration.md)
73. [Tam tahta doğruluğu](docs/73_exact_board_accuracy.md)
74. [Hata analizi](docs/74_error_analysis.md)
75. [İstatistiksel belirsizlik](docs/75_statistical_uncertainty.md)
76. [Gerçek görüntü değerlendirmesi](docs/76_real_world_evaluation.md)
77. [Sentetikten gerçeğe fark](docs/77_synthetic_to_real_gap.md)
78. [Referans etiketleme](docs/78_ground_truth_annotation.md)
79. [Uçtan uca doğruluk](docs/79_end_to_end_accuracy.md)
80. [Modelin hata çözümlemesi](docs/80_model_failure_analysis.md)
81. [Genel model ve özelleşmiş model](docs/81_ozellesmis_model.md)
82. [Alfa matlama ile taşı zeminden ayırma](docs/82_alfa_matlama.md)
83. [İnsan onaylı veri toplama](docs/83_insan_onayli_veri_toplama.md)
84. [Konum düzeyinde bölme ve yinelenen kareler](docs/84_konum_duzeyinde_bolme.md)
85. [Transfer öğrenme, ince ayar ve sıfırdan eğitim](docs/85_transfer_ogrenme_ve_ince_ayar.md)
86. [Şablon eşleştirme](docs/86_sablon_eslestirme.md)
87. [Özel ve genel model, küçük verinin sınırları](docs/87_ozel_ve_genel_model.md)
88. [Tohum duyarlılığı](docs/88_tohum_duyarliligi.md)
89. [Bağımsız test ve seçim yanlılığı](docs/89_bagimsiz_test_ve_secim_yanliligi.md)
90. [Gerçek zamanlı çıkarım](docs/90_real_time_inference.md)
91. [Zamansal kararlılık](docs/91_temporal_smoothing.md)
92. [Kare işleme ve kuyruklar](docs/92_frame_processing.md)
93. [GPU ile çıkarım](docs/93_gpu_inference.md)
94. [Gecikme ve FPS](docs/94_latency_ve_fps.md)
95. [Tahta durumunu yönetmek](docs/95_board_state_management.md)
96. [Canlı tanımada hata analizi](docs/96_real_time_error_analysis.md)
97. [Tahta gösterimi ve koordinatlar](docs/97_tahta_gosterimi_ve_koordinatlar.md)
98. [FEN](docs/98_fen.md)
99. [UCI, SAN ve PGN](docs/99_uci_san_pgn.md)
100. [Yasal hamle üretimi](docs/100_yasal_hamle_uretimi.md)
101. [Hamle tanıma](docs/101_hamle_tanima.md)
102. [Durum makineleri ve zaman](docs/102_durum_makineleri_ve_zaman.md)
103. [Belirsizlik ve eşitleme](docs/103_belirsizlik_ve_esitleme.md)
104. [Arama ağacı ve karmaşıklık](docs/104_arama_agaci_karmasikligi.md)
105. [Geçmiş ağacı ve geri alma](docs/105_gecmis_agaci_ve_geri_alma.md)
106. [Görüntü işleme ve sembolik yapay zekâ](docs/106_goruntu_isleme_ve_sembolik_yapay_zeka.md)
107. [Gerçek zamanlı takip tasarımı](docs/107_gercek_zamanli_takip_tasarimi.md)
108. [Hata kurtarma ve stres testi](docs/108_hata_kurtarma_ve_stres_testi.md)
109. [Satranç motoru nedir](docs/109_satranc_motoru_nedir.md)
110. [UCI: motorla konuşma dili](docs/110_uci_protokolu.md)
111. [Oyun ağacı, dallanma ve derinlik](docs/111_oyun_agaci_ve_derinlik.md)
112. [Minimax ve negamax](docs/112_minimax_ve_negamax.md)
113. [Alfa-beta budama](docs/113_alfa_beta_budama.md)
114. [Yinelemeli derinleşme ve hamle sıralama](docs/114_yinelemeli_derinlesme_ve_siralama.md)
115. [Sakinlik araması](docs/115_sakinlik_aramasi.md)
116. [Bellek tablosu ve Zobrist özeti](docs/116_bellek_tablosu_ve_zobrist.md)
117. [NNUE: aramanın içindeki sinir ağı](docs/117_nnue.md)
118. [Puan, mat ve değerlendirme çubuğu](docs/118_puan_ve_mat.md)
119. [Ana yol ve MultiPV](docs/119_ana_yol_ve_multipv.md)
120. [Ayrı süreç, iş parçacığı ve iptal](docs/120_asenkron_surec_ve_iptal.md)
121. [Analiz önbelleği](docs/121_analiz_onbellegi.md)
122. [Gerçek zamanlı bütünleştirme](docs/122_gercek_zamanli_butunlestirme.md)

## Yol haritası

| Faz | Planlanan çalışma |
|---|---|
| 2 | Otomatik satranç tahtası tespiti — 0.2.0 sürümünde uygulandı |
| 3 | Tahta ızgarasının ve 64 karenin çıkarılması — 0.3.0 sürümünde uygulandı |
| 4 | Sentetik veri kümesi üretimi, etiketleme ve denetim — 0.4.0 sürümünde uygulandı |
| 5 | Veri artırma ve eğitim verisi hattı — 0.5.0 sürümünde uygulandı |
| 6 | Evrişimli sinir ağı (CNN) mimarisi ve PyTorch — 0.6.0 sürümünde uygulandı |
| 7 | Model eğitimi ve kontrollü deneyler — 0.7.0 sürümünde uygulandı |
| 8.1 | Bağımsız test: ayrılmış 975 kare — uygulandı |
| 8.2 | Görülmemiş taş stillerinde değerlendirme — uygulandı |
| 8.3 | Gerçek satranç görüntülerinde değerlendirme — 0.8.0 sürümünde uygulandı |
| 8.4.1 | Tek temalı özelleşmiş veri kümesi araçları — uygulandı, veri yerelde toplandı |
| 8.4.2 | Özelleşmiş model eğitimi ve kıyaslama — tamamlandı, tek tema |
| 8.4 (genel) | Taş çizimi ve zemin çeşitliliğini artırma (önerildi) |
| 9 | Gerçek zamanlı taş sınıflandırması — 0.9.0 sürümünde uygulandı, elle denendi |
| 10 | Oyun takibi, yasal hamle ve FEN üretimi — 0.10.0 sürümünde uygulandı, bir kez elle gösterildi |
| 11 | Stockfish entegrasyonu — 0.11.0 sürümünde uygulandı, fiziksel ekranla birlikte deneme bekliyor |
| 12 | Görsel hamle açıklamaları |
| 13 | İzinli eğitim ortamlarında otomasyon |
| 14 | Yapay zekâ destekli satranç antrenörü |
| 15 | Masaüstü uygulamasının paketlenmesi |
