# 65 · Checkpoint ve resume

**Checkpoint**, eğitimin belirli bir andaki kaydıdır. **Resume**, eğitimin o kayıttan devam etmesidir.

## Ne saklanır?

| Dosya | İçerik | Boyut |
|---|---|---:|
| `best.pt` | Seçim ölçütüne göre en iyi epoch'un ağırlıkları | 4,7 MB |
| `last.pt` | Son epoch, optimize edici, takvim, rastgelelik durumu | 14,2 MB |

`last.pt` daha büyüktür, çünkü AdamW her ağırlık için iki hareketli ortalama (m ve v) saklar. `4,7 × 3 ≈ 14,1`. Her epoch'un dosyasını tutmak yerine yalnızca bu ikisi yenilenir. Çalışmanın tamamı, görsellerle birlikte yaklaşık 65 MB tutar.

## Yalnızca ağırlık neden yetmez?

- m ve v sıfırlanırsa AdamW'nin ilk adımları farklı olur.
- Takvim sıfırlanırsa η yeniden 0,001'e çıkar.
- Rastgelelik durumu farklıysa dropout başka özellikleri siler.
- Epoch bilinmezse örnek sırası ve artırma değişir.

## Atomik yazma

Dosya önce geçici bir ada yazılır, sonra tek işlemle asıl adına taşınır. Elektrik yazma sırasında kesilirse eski checkpoint sağlam kalır. Önce `best.pt`, sonra `last.pt` yazılır. Kesinti ikisinin arasına denk gelirse o epoch aynı rastgelelikle yinelenir ve aynı dosya yeniden oluşur.

## Ctrl+C

Yarım epoch atılır, son tamamlanan epoch korunur ve durum `interrupted` olur.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m chessvision train --status
& $py -m chessvision train --resume CALISMA_KIMLIGI
```

Devam eden çalışma kayıtlı ayarları kullanır. `--epochs` veya `--seed` gibi bir değişiklik reddedilir, yoksa aynı deney iki farklı ayarla eğitilmiş olurdu. Tamamlanan deney yeniden eğitilmez.

## Gerçekten aynı mı?

Ana deneylerden önce ayrı bir klasörde, GPU ve 4 worker ile 2 epoch'luk bir deneme yapıldı. Bir koşu kesintisiz çalıştı. Diğeri 2. epoch'un 30. grubunda durduruldu ve **yeni bir süreçte** sürdürüldü.

| Karşılaştırma | Sonuç |
|---|---|
| `best.pt` ve `last.pt` ağırlık özetleri | Aynı |
| Süre ve donanım dışındaki bütün epoch kayıtları | Aynı |

Bit düzeyindeki bu eşitlik aynı donanım ve yazılım sürümü için geçerlidir. Başka bir GPU'da küçük farklar beklenir.

## Kendinizi sınayın

1. Neden yalnızca `best.pt` dosyasından devam etmiyoruz?
2. `weights_only=True` neyi önler?

<details><summary>Yanıtlar</summary>

1. En iyi epoch son epoch olmayabilir, ayrıca optimize edici durumu orada yoktur. 2. Dosyanın içine gizlenmiş rastgele Python kodunun çalışmasını.
</details>

[Kontrollü deney tasarımı](66_kontrollu_deney_tasarimi.md)
