# ChessVision AI 0.7.0 · Faz 7 mühendislik raporu

26 Aralık 2026 · Çalışma kimliği `phase7_20261226_131019_5491ee`

**Sonuç.** Üç kontrollü deney 30'ar epoch tamamlandı. Üç modelin seçilen epoch'ları 975 sentetik doğrulama karesinin tamamını doğru bildi. Bu bir **tavan etkisidir**: doğrulama kümesi NONE, LIGHT ve STANDARD profillerini ayırt edemedi. Önceden yazılmış kural kayıp farkıyla C'yi (STANDARD, epoch 28) seçti. Test bölümü açılmadı. Gerçek ekran görüntüsü başarısı ölçülmedi.

## 1. Git başlangıcı ve dal

0.6.0 `5c3780b` commit'i ve `v0.6.0` etiketiyle kaydedildi. Faz 7 `feat/phase-7-cnn-training` dalındadır. Uzak depoya gönderim yapılmadı.

Eğitim, Faz 7 kodu commit edilmeden önce çalıştı. `run.json` bu yüzden `5c3780b` ve `dirty=true` gösterir. Kullanılan kaynağın özeti `50f6bec8a613…` olarak kayıtlıdır. Sonradan yalnızca rapor ve grafik kodu (`reporting.py`) düzeltildi.

## 2. Veri doğrulaması

| Alan | Değer |
|---|---|
| Sürüm | `chessvision_v1_20261225_142200_pilot_8d25734c` |
| İmza | `eca7889d094b…52a505a`, dış denetim `verified=true` |
| Eğitim / doğrulama | 4.550 / 975, sınıf başına 350 / 75 |
| Biçim | 64 × 64 RGB uint8 PNG |
| Test | Açılmadı. Eğitim koşusu test görüntüsü okumadı |

Bir veri sürümü ilk kez kullanıldığında bütünlük denetimi bütün bölümlerin dosyalarını okur. Pilotun denetimi Faz 5'te (25 Aralık) yapılmıştı, eğitim bu kaydı kullandı.

Pilotun kendi raporunda `training_ready=false` yazar. Geçerli karar dış denetim kaydındadır. Veri değiştirilmedi.

## 3. Eğitim yapılandırması

AdamW, η 0,001, λ 0,0001, CosineAnnealingLR (T 30, η_min 10⁻⁵), 30 epoch, batch 64, 4 worker, tohum 42, dropout 0,25, etiket yumuşatma 0, gradyan kırpma kapalı, FP32, AMP kapalı, TF32 kapalı, belirlenebilir algoritmalar açık.

**Önbellek worker başına değildir.** Bölüm başına tek paylaşılan bellek vardır: eğitim 71,1 MiB, doğrulama 15,2 MiB, toplam 86,3 MiB. Asıl bellek tüketimi süreçlerdedir. Dört worker'ın özel belleği toplam yaklaşık 5,1 GB, ana süreçinki 3,1 GB'tır.

## 4. Optimize edici grupları

9 evrişim ve doğrusal ağırlık tensörü (1.174.624 parametre) azaltılır. 17 BatchNorm ve bias tensörü (1.933 parametre) azaltılmaz. 26 tensörün her biri tam bir gruptadır.

## 5. Eğitim altyapısı

`ml/training` paketi eklendi: optimize edici, ölçütler, izleme, döngü, çalışma klasörü, yürütücü, analiz, raporlama ve komut satırı. İkinci bir eğitim süreci kilitle engellenir.

Ana deneylerden önce devam etme GPU'da sınandı. 2 epoch'luk bir koşu ile ikinci epoch'un ortasında kesilip yeni süreçte sürdürülen koşu, aynı ağırlık özetlerini ve aynı epoch kayıtlarını verdi.

## 6–8. Deney sonuçları

| Ölçüt | NONE | LIGHT | STANDARD |
|---|---:|---:|---:|
| Eğitim doğruluğu, son epoch | %100,00 | %100,00 | %100,00 |
| Doğrulama doğruluğu | %100,00 | %100,00 | %100,00 |
| Doğrulama makro F1 | 1,00000 | 1,00000 | 1,00000 |
| Doğrulama kaybı | 0,000254 | 0,000231 | 0,000159 |
| Seçilen epoch | 30 | 30 | 28 |
| Genelleme farkı, artırmasız (puan) | 0,00 | 0,00 | 0,00 |
| Toplam eğitim süresi | 1 dk 46 sn | 1 dk 46 sn | 1 dk 49 sn |
| Tepe VRAM (PyTorch) | 424 MiB | 424 MiB | 424 MiB |
| İlk %100 doğrulama | 3 | 6 | 5 |
| En düşük doğrulama, 3. epoch ve sonrası | %55,28 (e4) | %83,18 (e9) | %77,74 (e3) |

![Doğrulama kaybı](images/phase7_val_loss.png)

## 9–13. Seçim

Makro F1, sonra kayıp, doğruluk ve erken epoch sırası uygulandı. Makro F1 1,0 olan epoch sayısı A'da 22, B'de 21, C'de 24'tür. Seçilen modeller dosyadan yeniden yüklendi ve kayıtlı makro F1 ile kaybı yeniden üretti.

7 epoch sabırlı erken durdurma A ve B için 23. epoch'u önerirdi, C için önermezdi. Uygulanmadı.

## 14–15. Sınıflar ve karışıklık matrisi

Üç modelde 13 sınıfın precision, recall ve F1 değeri 1,000'dir. Matrisler köşegende 13 × 75, dışında sıfırdır. Hata olmadığından hata galerisi üretilmedi. Doğru kareler içindeki en düşük olasılık A'da 0,9926, B'de 0,9950, C'de 0,9981'dir.

Sıfır hata, sıfır hata oranı değildir. Bağımsızlık varsayımıyla %95 üst sınır bölüm için yaklaşık %0,31, tek sınıf için %4'tür.

## 16. Artırmanın etkisi

Doğrulama başarısına etkisi **belirlenemedi**. Eşli karşılaştırmada yalnızca bir modelin doğru bildiği kare yoktur. Tek tohumla ölçülen kayıp farkı ön bulgudur.

| | LIGHT | STANDARD |
|---|---:|---:|
| Değişmeden kalan görünüm | %65,45 | %22,60 |
| Reddedilen deneme | 3.493 / 139.971 (%2,50) | 7.558 / 143.978 (%5,25) |
| Kırpılma nedenli ret | 3.493 | 7.514 |
| Ret oranı: beyaz / siyah / boş | %4,19 / %0,92 / %1,45 | %7,86 / %2,82 / %3,33 |
| Özgün kareye geri dönüş | 22 | 80 |

![Artırma retleri](images/phase7_rejections.png)

Retler beyaz taşlarda belirgin biçimde sıktır. Hata sayısı sıfır olduğundan ret oranı ile hata arasında korelasyon **hesaplanamaz**. Bu, ilişki olmadığını göstermez.

## 17. Aşırı uyum ve doğrulamanın zorluğu

Bu doğrulama bölümünde aşırı uyum belirtisi yok. Bölümün sınırlı bir sınav olduğunu gösteren ek ölçümler (model kullanılmadan, yalnızca eğitim ve doğrulama verisi):

| Ölçüm | Sonuç |
|---|---:|
| Ortak tema ve taş stili | 10/10 ve 5/5 |
| Eğitimde olmayan tema, stil ve sınıf bileşimi | 480'de 1 |
| Ham pikselde en yakın eğitim karesi (1-NN) | %67,90 |
| Ham pikselde en yakın sınıf ortalaması | %24,72 |

Ağ piksel benzerliğinden fazlasını öğrenmiştir. Görülmemiş bir taş çizimini tanıyıp tanımadığı bilinmiyor.

## 18. Beyaz ve siyah taşlar

Seçilen modellerde üç grubun recall'u %100'dür. Geçici düşüşlerde hata bazen tek renkte toplandı: C'nin 9. epoch'unda beyaz %54,7 ve siyah %100, B'nin 11. epoch'unda beyaz %100 ve siyah %81,8. A'nın 4. epoch'unda ikisi de düştü (%56,2 ve %46,9). Sabit bir renk zayıflığı görülmedi.

## 19–20. GPU ve süre

| 2–30. epoch ortalaması | NONE | LIGHT | STANDARD |
|---|---:|---:|---:|
| Eğitim, görüntü/sn | 1.705 | 1.666 | 1.607 |
| Doğrulama, görüntü/sn | 3.608 | 3.438 | 3.445 |
| GPU kullanımı | %78,0 | %83,0 | %80,4 |
| GPU gücü | 39,4 W | 39,2 W | 37,6 W |
| En yüksek sıcaklık | 81 °C | 84 °C | 85 °C |
| Sistem CPU kullanımı | %34,6 | %36,0 | %39,2 |

Toplam eğitim süresi 322 saniyedir. İlk epoch'lar worker açılışı nedeniyle 18,7–20,6 saniye, diğerleri yaklaşık 3 saniye sürdü. PyTorch'un ayırdığı bellek 550 MiB'dir. CUDA bağlamının kendi payı buna dahil değildir. Sıcaklık koşu boyunca arttığı için hız farkları yalnızca artırmaya bağlanamaz.

## 21–22. Dosyalar

```text
%LOCALAPPDATA%\ChessVision\experiments\phase7_20261226_131019_5491ee\
  run.json   shared_initialization\initial.pt
  A_none\  B_light\  C_standard\
    best.pt  last.pt  config.yaml  history.csv  history.json
    metrics.json  validation_predictions.csv  plots\ (11 görsel)  errors\
  comparison\
    report.md  summary.json  comparison.csv  plots\ (10 görsel)
```

Toplam yaklaşık 65 MB. Hiçbiri OneDrive'da veya git'te değildir. Derslerde kullanılan yedi küçültülmüş grafik `docs/images/phase7_*.png` altındadır.

## 23. Testler

**287 test geçti, 1 test atlandı.** Atlanan, açık izin isteyen fiziksel ekran testidir. Kapsam %97,90'dır (Faz 6'da %98,10). Ruff denetimi, biçim denetimi ve `pip check` temizdir. Kapsam dışlamaları değiştirilmedi.

Eklenen 32 test eğitim ve doğrulama döngüsünü, parametre gruplarını, takvimi, ölçütleri, kesintiden devam etmeyi, bozuk değerleri, test bölümü korumasını, raporu ve komutları kapsar. Mevcut `test_commands` testinde yalnızca yeni 4 worker varsayılanı yerine `--workers 0` verildi, PyTorch içe aktarma testine `ml.training.cli` eklendi.

## 24. Bilinen sınırlar

- Doğrulama tavana ulaştı, profiller sıralanamaz. Tek tohum kullanıldı.
- Doğrulama eğitimle aynı tema ve taş stillerini kullanır. Test bölümü de aynı üretim planından gelir, büyük olasılıkla benzer biçimde kolaydır.
- Tespit hatasından doğan kare kayması, gerçek yazı tipleri, hamle vurguları ve sıkıştırma ölçülmedi.
- 3–12. epoch'lardaki sert düşüşlerin nedeni bilinmiyor. BatchNorm birikmiş istatistiklerinin geride kalması bir hipotezdir. Epoch başına karışıklık matrisi ve ara ağırlıklar saklanmadığı için geriye dönük sınanamaz.
- Ağırlık azaltma bu ayarda çok zayıftır, toplam çekme yaklaşık %0,011'dir.
- `.venv` OneDrive klasöründedir. OneDrive açılırsa birkaç GB eşitlemeye kalkabilir. Taşınmadı.

## 25. Faz 8 için önerilen model

`C_standard\best.pt`, epoch 28. Gerekçe önceden yazılmış seçim kuralıdır. Üstünlüğü kanıtlanmış değildir.

## 26. Faz 8'e hazırlık

Yazılım, checkpoint ve seçim kaydı hazır. Önerilen sıra:

1. Test bölümünü yalnızca C modeliyle **bir kez** ölçmek ve sonucu olduğu gibi yazmak.
2. Yeni bir veri sürümüyle görülmemiş taş stili ve tema protokolü kurmak. Artırma sorusu ancak orada yanıtlanabilir, üç tohumla tekrarlanmalıdır.
3. Kare kaymasına dayanıklılığı ayrı ölçmek.
4. İzinli ve elle doğrulanmış gerçek kareleri ayrı bir küme olarak toplamak.
5. Epoch başına karışıklık matrisini kaydetmek.

## Komutlar

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'phase7_20261226_131019_5491ee'
& $py -m chessvision train --status
& $py -m chessvision train --compare --run $run
& $py -m chessvision train --report --run $run
explorer "$env:LOCALAPPDATA\ChessVision\experiments\$run"
```
