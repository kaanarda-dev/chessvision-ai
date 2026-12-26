# 30 · Fotometrik dönüşümler

Fotometrik işlemler görüntünün parlaklığını ve renk dağılımını değiştirir. Renk değerleri önce kayan noktaya dönüştürülür. Böylece örneğin 250 × 1,1 sonucunda taşma yoluyla karanlık bir piksel oluşmaz. Sonuç aralığa sınırlandırılıp 255'e yuvarlanır.

| İşlem | 0–1 aralığındaki hesap | Beklenen etki |
|---|---|---|
| Parlaklık | x′ = b x | Genel aydınlık değişir |
| Kontrast | x′ = μ + c(x − μ) | Gri görüntü ortalamasına uzaklık değişir |
| Gama | x′ = x^γ | Orta tonlar doğrusal olmayan biçimde değişir |
| Doygunluk | S′ = min(1, a S) | Renklerin canlılığı değişir |
| Renk tonu | H′ = (H + Δ) mod 360 | Ton çemberinde küçük bir kayma oluşur |

Örneğin 0,25 değerine 0,9 gama uygulandığında yaklaşık 0,287 elde edilir. Bu uygulamada gama doğrudan üst olarak kullanılır. Standart profilin ilk üç çarpanı ve doygunluk için aralık 0,85–1,15'tir.

## Kanal düzeni önemlidir

OpenCV, PNG ve JPEG verisini genellikle BGR olarak çözer. Veri yükleyici bunu RGB'ye çevirir ve manifestteki RGB özetiyle karşılaştırır. HSV için kayan noktalı RGB kullanılır. Bu durumda H derece cinsindedir. JPEG kodlayıcısına girerken BGR'ye, dönüşte RGB'ye geçilir. Bir dizinin yalnızca şekline bakarak RGB ile BGR ayırt edilemez.

## Arka planı vurgulamak

Eğitimdeki e3 beyaz piyonunun STANDARD örneğinde zemin yaklaşık %6,23 oranında yeşil tonla karıştırıldı. Taşın yarı saydam kenarları dahil, maskesi sıfırdan büyük olan piksellere zemin rengi uygulanmadı. Geometrik işlem daha sonra yapıldı. Güvenilir maske yoksa vurgulama atlanır.

**Alıştırma.** Bir beyaz piyonun parlaklığını yükseltirken hangi bölgelerde ayrıntı kaybolur? İnceleyicide özgün ve artırılmış görüntülerin 0 veya 255'e ulaşan kanal yüzdelerini karşılaştırın.

[Görüntü gürültüsü](31_goruntu_gurultusu.md)
