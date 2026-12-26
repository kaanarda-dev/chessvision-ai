# Proje durumu

Son güncelleme: 25 Aralık 2026 · Sürüm 0.6.0 · Faz 6 tamamlandı

## Şu an

- ChessVisionNetV1 yazıldı ve denetlendi. **Eğitilmedi**, taş tanıma başarısı bilinmiyor.
- PyTorch 2.16.0+cu132 RTX 4050 Laptop üzerinde gerçek hesapla doğrulandı.
- Sıradaki iş: Faz 7 A, B ve C deneyleri. Tanımları [EXPERIMENTS.md](EXPERIMENTS.md) içindedir.

## Fazlar

| Faz | Durum | Kanıt veya açık kalan |
|---|---|---|
| 0 Kurulum | Tamamlandı | |
| 1 Yakalama | Yazılım uygulandı | Fiziksel ekran testi atlanıyor, kıyaslama kaydı yok |
| 2 Tespit | Uygulandı | Sentetik ölçüm var. Kullanıcı gerçek tahtada çalıştığını bildirdi, sistematik ölçüm yok |
| 3 Izgara | Uygulandı | Küçük konum hatası hizayı belirgin bozuyor |
| 4 Veri | Tamamlandı | [Rapor](faz_4_raporu.md) |
| 5 Artırma | Tamamlandı | [Rapor](faz_5_raporu.md) |
| 6 CNN | Tamamlandı | [Rapor](faz_6_raporu.md) |
| 7–15 | Başlanmadı | [Yol haritası](ROADMAP.md) |

## Faz 7 başlamadan karar bekleyenler

1. Kıyaslama önerisi (batch 64, 4 worker, 128 MiB önbellek) `ml.yaml`'a **yazılmadı**. Kabul edilirse elle seçilecek.
2. Karma hassasiyet kullanılacak mı? Üç deneyde aynı olmalı.
3. Ağırlık azaltma BatchNorm ve bias parametrelerine de uygulanacak mı?

## Bilinen sorunlar

- Git deposunda hiç commit yok, bütün dosyalar izlenmiyor durumda. Geri dönülebilecek bir sürüm bulunmuyor.
- `.venv` OneDrive klasörü içinde ve PyTorch ile birkaç GB büyüdü. OneDrive çalışırsa eşitlemeye kalkabilir.
- C: diskinde yaklaşık 16 GB boş yer var. Full veri üretiminden önce kontrol edilmeli.
- Windows'ta worker süreçlerinin açılışı 7–44 saniye sürdü. Kalıcı worker şarttır.
- Pilotun kaynak raporunda `training_ready=false` (Manual review: revalidate) yazıyor. Kaynak değiştirilmedi, geçerli karar dış denetim kaydındadır (`verified=true`).
