# Proje durumu

Son güncelleme: 26 Aralık 2026 · Sürüm 0.7.0 · Faz 8.2 tamamlandı

## Şu an

- ChessVisionNetV1 üç artırma profiliyle eğitildi. Üç model de 975 **sentetik doğrulama** karesinin tamamını doğru bildi.
- Bu tavan etkisidir, profiller sıralanamadı. Ön aday: Deney C (STANDARD), epoch 28.
- C, ayrılmış 975 **sentetik test** karesinde de 0 hata yaptı. Bölüm bir kez açıldı, yeni model için bağımsız sayılmaz.
- **Faz 8.2:** Yeni temalarda üç model de hatasız. Yeni taş çizimlerinde C dolu karelerin %81,6–82,2'sini, tahtaların %20,5–22,0'ını doğru okudu. A ve B belirgin biçimde daha kötü.
- Gerçek ekran görüntüsü başarısı ölçülmedi.
- Çalışma: `%LOCALAPPDATA%\ChessVision\experiments\phase7_20261226_131019_5491ee`. Aday dosya `C_standard\best.pt`.
- Değerlendirme: `%LOCALAPPDATA%\ChessVision\evaluations`, veri `styles_v1_20261226_144346_f9cfb503`.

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
| 8.2 Görülmemiş stil | Tamamlandı | [Rapor](faz_8_2_raporu.md) |
| 8.3–15 | Başlanmadı | [Yol haritası](ROADMAP.md) |

## Karar bekleyenler

1. **8.3:** İzinli gerçek görüntülerin kaynağı belirlenecek. FEN ve yön elle doğrulanacak.
2. **Yeni eğitim:** Taş çizimi çeşitliliği artırılmış bir veri sürümü 8.3'ten önce mi, sonra mı yapılacak? 8.3 mevcut modelle yalnızca başlangıç ölçümü olur.

## Bilinen sorunlar

- Model yeni taş çizimlerine zayıf genelliyor. En zayıf stil `contour`, en zayıf sınıf beyaz kale (C, D4 recall %43).
- Doğrulama bölümü eğitimle aynı 10 temayı ve 5 taş stilini paylaşıyor. Test bölümü de aynı plandan geliyor.
- Epoch başına karışıklık matrisi saklanmıyor. 3–12. epoch'taki geçici düşüşler geriye dönük incelenemiyor.
- `.venv` OneDrive klasörü içinde ve birkaç GB. OneDrive çalışırsa eşitlemeye kalkabilir.
- C: diskinde yaklaşık 22 GB boş yer var. Full veri üretiminden önce kontrol edilmeli.
- Windows'ta worker açılışı ilk epoch'u 19–21 saniyeye çıkarıyor. Dört worker toplam yaklaşık 5 GB özel bellek kullanıyor.
- Pilotun kaynak raporunda `training_ready=false` yazıyor. Geçerli karar dış denetim kaydındadır (`verified=true`).
