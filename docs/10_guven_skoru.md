# 10. Güven skoru ve karar eşikleri

Bir adayın kare olması yararlıdır. Ancak masaüstündeki bir simge de kare olabilir. Bu yüzden `confidence.py` farklı ipuçlarını birlikte değerlendirir. Her bileşen 0 ile 1 arasındadır.

| Bileşen | Ağırlık | Ölçülen özellik |
|---|---:|---|
| shape | 0,10 | Kare biçimine yakınlık |
| grid | 0,25 | Yedi yatay ve yedi dikey sınırdaki renk geçişlerinin desteği |
| alternating | 0,35 | Arka plan renkleri beklenen gruba uyan hücre oranı |
| periodicity | 0,15 | Daha zayıf eksende yeterli destek alan çizgi oranı |
| boundary | 0,15 | Dış sıraların tutarlılığı ve desenin kutu dışında sona ermesi |

`grid_validator.py` her çizgide 32 konum örnekler. Sınırın iki tarafındaki renk farkının, hücre içindeki değişimden yeterince güçlü olup olmadığına bakar. Destek oranı en az 0,45 olan çizgi, periyodiklik hesabına katılır. Bir eksende 7, diğerinde 6 çizgi desteklenirse periyodiklik 6/7 ≈ 0,857 olur.

## Ağırlıklı ortalama

**S = Σ(wᵢ × sᵢ) / Σwᵢ**

Tablo sırasıyla [1, 0,90, 0,875, 1, 0,80] puanlarını kullanalım. Sonuç 0,10 + 0,225 + 0,30625 + 0,15 + 0,12 = 0,90125 olur. Ağırlıkların toplamına bölmek, toplamları 1 olmayacak biçimde ayarlandıklarında da ölçeği korur.

![Sentetik bir adayın karar bileşenleri](images/diagnostics.png)

Bu değer **sezgisel bir uyum puanıdır**. 0,90 puanı, aynı puandaki her yüz adaydan doksanının doğru olacağı anlamına gelmez. Böyle bir yorum için bağımsız veride olasılık kalibrasyonu gerekir.

## İki eşik neden gerekli?

Yeni bir kutu için varsayılan kabul eşiği 0,78'dir. Önceden doğrulanan konumda 0,65'e kadar düşüşe izin verilir. İki farklı eşik kullanımı, sınırda dalgalanan sonuçların sürekli açılıp kapanmasını azaltır. Buna **histerezis** denir.

Dört ek koşul her zaman geçerlidir. Renk uyumu en az 0,68, ızgara desteği 0,57, periyodiklik 0,70 ve sınır tutarlılığı 0,50 olmalıdır. Bir koşul sağlanmazsa toplam puan yüksek olsa bile aday reddedilir. Örneğin ayrı tutulan kümedeki kaçırılmış örnekte en iyi aday 0,790625 puan aldı. Dış kenar tutarlılığı yetersiz kaldığı için kabul edilmedi.

**Alıştırma.** Diğer değerler aynıyken yalnızca renk uyumu 0,875'ten 0,625'e düşerse yeni puanı hesaplayın. Toplam 0,81375 olsa da renk koşulu sağlanmadığı için sonuç olumsuzdur.

[Sonraki ders — IoU ve değerlendirme](11_iou_ve_model_degerlendirme.md)
