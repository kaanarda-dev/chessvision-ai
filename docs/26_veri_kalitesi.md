# 26 · Veri kalitesi

Bir görüntünün açılabilmesi başlangıçtır. Doğru sınıfa, doğru kaynak tahtaya ve doğru bölüme bağlanmış olması da gerekir. Bir siyah piyonun PNG dosyasını beyaz piyonun dosya adıyla kaydettiğimizi düşünün. Boyut ve kanal sayısı doğru olsa bile bu görüntü ile etiket birbirini tutmaz.

## Doğrulayıcı ne yapar?

| Sorun | Denetim |
|---|---|
| Eksik veya fazladan dosya | Manifest yolları ile üç bölümün dosya listelerini karşılaştırır |
| Bozuk veya saydam görüntü | PNG yapısını ve çözülmüş 64 × 64 × 3 uint8 dizisini sınar |
| Yanlış renk kanalı veya yanlış etiket | Hamleleri tekrar oynar, kareyi çizer, RGB piksellerini ve etiketi karşılaştırır |
| Kesik veya görünmeyen taş | Alfa maskesinin sınırlarını, kapladığı alanı ve dolu karedeki renk değişimini sınar |
| Eksik sınıf veya sızıntı | Kota, kaynak kimliği, dizilim ve görüntü özetlerini denetler |

Tek renkli bir boş karenin varyansı sıfır olabilir. Aynı durum bir at etiketi taşıyan görüntüde şüphelidir. Çizici, taşın ön plan maskesini de verdiği için görüntüde gerçekten bir silüet olup olmadığı denetlenebilir.

## Raporu yorumlamak

`dataset validate` başlarken hazır durumunu kapatır. Kritik hata, eksik kota veya açık bir elle inceleme kaydı varken `reports/quality_report.json` içindeki `training_ready` değeri doğru olamaz. Denetimler geçse bile modelin gerçek bir arayüze genelleme başarısı henüz bilinmez.

**Uygulama.** İnceleyicide D ile benzer çiftlere, M ile kaynak bilgilerine bakın. Şüpheli bir örneği F ile işaretlediğinizde etiket korunur. İşaret hatalıysa aynı örnekte F ile kaldırıp doğrulamayı yeniden çalıştırın. Gerçek bir kusur varsa üretim nedenini inceleyin ve düzeltilmiş yeni bir sürüm oluşturun.

**Ölçüm örneği.** Pilot üretiminde 51.264 adaydan 6.500 tanesi seçildi. Kabul oranı yaklaşık %12,68'dir. Geri çevrilenlerin birçoğu dolmuş kotalara veya aynı tahtadaki ikinci örneklere aittir. Bu oran etiket hatası oranını göstermez.

[Sonraki ders · FEN biçimi](27_fen_formati.md)
