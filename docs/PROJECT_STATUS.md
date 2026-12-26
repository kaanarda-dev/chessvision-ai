# Proje durumu

Son güncelleme: 26 Aralık 2026 · Sürüm 0.7.0 · Faz 8.1 tamamlandı

## Şu an

- ChessVisionNetV1 üç artırma profiliyle eğitildi. Üç model de 975 **sentetik doğrulama** karesinin tamamını doğru bildi.
- Bu tavan etkisidir, profiller sıralanamadı. Ön aday: Deney C (STANDARD), epoch 28.
- C, ayrılmış 975 **sentetik test** karesinde de 0 hata yaptı. Bölüm bir kez açıldı, yeni model için bağımsız sayılmaz.
- Gerçek ekran görüntüsü başarısı ölçülmedi.
- Çalışma: `%LOCALAPPDATA%\ChessVision\experiments\phase7_20261226_131019_5491ee`. Aday dosya `C_standard\best.pt`.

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
| 7 Eğitim | Tamamlandı | [Rapor](faz_7_raporu.md) |
| 8.1 Bağımsız test | Tamamlandı | [Rapor](faz_8_1_raporu.md) |
| 8.2–15 | Başlanmadı | [Yol haritası](ROADMAP.md) |

## Faz 8'de karar bekleyenler

Faz 8 üç alt faza ayrıldı: 8.1 bağımsız test, 8.2 görülmemiş stil, 8.3 gerçek görüntü. Tanımlar [yol haritasındadır](ROADMAP.md).

1. **8.2:** Yeni taş tasarımları gerekiyor. Eğitim mevcut beş stilin hepsini gördü.
2. **8.3:** İzinli gerçek görüntülerin kaynağı belirlenecek.

## Bilinen sorunlar

- Doğrulama bölümü eğitimle aynı 10 temayı ve 5 taş stilini paylaşıyor. Test bölümü de aynı plandan geliyor.
- Epoch başına karışıklık matrisi saklanmıyor. 3–12. epoch'taki geçici düşüşler geriye dönük incelenemiyor.
- `.venv` OneDrive klasörü içinde ve birkaç GB. OneDrive çalışırsa eşitlemeye kalkabilir.
- C: diskinde yaklaşık 22 GB boş yer var. Full veri üretiminden önce kontrol edilmeli.
- Windows'ta worker açılışı ilk epoch'u 19–21 saniyeye çıkarıyor. Dört worker toplam yaklaşık 5 GB özel bellek kullanıyor.
- Pilotun kaynak raporunda `training_ready=false` yazıyor. Geçerli karar dış denetim kaydındadır (`verified=true`).
