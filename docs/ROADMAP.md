# Yol haritası

Durum yalnızca yapılmış ve doğrulanmış işe göre güncellenir. Ayrıntılı durum [PROJECT_STATUS.md](PROJECT_STATUS.md) dosyasındadır.

| Faz | Konu | Durum |
|---:|---|---|
| 0 | Proje kurulumu | Tamamlandı |
| 1 | Ekran yakalama | Yazılım uygulandı. Fiziksel ekran testi ve kıyaslaması kayıtlı değil |
| 2 | Otomatik tahta tespiti | Uygulandı. Gerçek görüntülerde kapsamlı ölçüm yok |
| 3 | Izgara ve kare çıkarma | Uygulandı |
| 4 | Veri kümesi üretimi | Tamamlandı (smoke, pilot). Full üretilmedi |
| 5 | Veri artırma | Tamamlandı |
| 6 | CNN mimarisi ve PyTorch | Tamamlandı (0.6.0) |
| 7 | Eğitim ve kontrollü deneyler | Tamamlandı (0.7.0). Doğrulama tavana ulaştı, profiller sıralanamadı |
| 8 | Değerlendirme ve hata analizi | Sırada |
| 9 | Gerçek zamanlı taş sınıflandırma | Planlandı |
| 10 | Konum ve oyun durumu | Planlandı |
| 11 | Stockfish entegrasyonu | Planlandı |
| 12 | Görsel hamle açıklamaları | Planlandı |
| 13 | İzinli eğitim ortamlarında otomasyon | Planlandı |
| 14 | Yapay zekâ destekli satranç koçu | Planlandı |
| 15 | Paketleme ve optimizasyon | Planlandı |

## Faz 8 için öneriler

1. Test bölümünü yalnızca seçilen C modeliyle bir kez ölçmek.
2. Görülmemiş taş stili ve tema içeren yeni bir veri sürümü kurmak, artırma sorusunu orada en az üç tohumla yinelemek.
3. Kare kaymasına ve gerçek, elle doğrulanmış karelere dayanıklılığı ayrı ölçmek.

Full veri üretimi ikinci maddeden önce anlamlı değildir. Mevcut zorluk düzeyinde pilot zaten tavana ulaşıyor.

## B aşaması: kendi satranç zekâmız

A aşaması bittikten sonra araştırılacak konular: Minimax, Alpha-Beta, değerlendirme fonksiyonu, transposition table, iterative deepening, hamle sıralama, taklit öğrenmesi, policy ve value ağları, pekiştirmeli öğrenme, MCTS ve self-play. Şimdi kod yazılmaz. Görüntü tanıma FEN üretip durur, motor bu FEN'i tüketir. Bu sınır korunursa Stockfish yerine kendi motorumuz takılabilir.

Proje, insanlar arası karşılaşmalarda gizli yardım sağlamayı hedeflemez.
