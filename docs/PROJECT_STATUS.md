# Proje durumu

Son güncelleme: 26 Aralık 2026 · Sürüm 0.7.0 · Faz 7 tamamlandı

## Şu an

- ChessVisionNetV1 üç artırma profiliyle eğitildi. Üç model de 975 **sentetik doğrulama** karesinin tamamını doğru bildi.
- Bu tavan etkisidir, profiller sıralanamadı. Ön aday: Deney C (STANDARD), epoch 28.
- Test bölümü açılmadı. Gerçek ekran görüntüsü başarısı ölçülmedi.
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
| 8–15 | Başlanmadı | [Yol haritası](ROADMAP.md) |

## Faz 8 başlamadan karar bekleyenler

1. Test bölümü yalnızca C modeliyle bir kez ölçülecek mi? (Öneri: evet)
2. Görülmemiş taş stili ve tema için yeni bir veri sürümü üretilecek mi? Artırma sorusu ancak orada yanıtlanabilir.
3. İzinli gerçek kareler nasıl toplanıp elle doğrulanacak?

## Bilinen sorunlar

- Doğrulama bölümü eğitimle aynı 10 temayı ve 5 taş stilini paylaşıyor. Test bölümü de aynı plandan geliyor.
- Epoch başına karışıklık matrisi saklanmıyor. 3–12. epoch'taki geçici düşüşler geriye dönük incelenemiyor.
- `.venv` OneDrive klasörü içinde ve birkaç GB. OneDrive çalışırsa eşitlemeye kalkabilir.
- C: diskinde yaklaşık 22 GB boş yer var. Full veri üretiminden önce kontrol edilmeli.
- Windows'ta worker açılışı ilk epoch'u 19–21 saniyeye çıkarıyor. Dört worker toplam yaklaşık 5 GB özel bellek kullanıyor.
- Pilotun kaynak raporunda `training_ready=false` yazıyor. Geçerli karar dış denetim kaydındadır (`verified=true`).
