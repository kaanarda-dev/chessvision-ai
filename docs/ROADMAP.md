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
| 7 | Eğitim ve kontrollü deneyler | Sırada |
| 8 | Değerlendirme ve hata analizi | Planlandı |
| 9 | Gerçek zamanlı taş sınıflandırma | Planlandı |
| 10 | Konum ve oyun durumu | Planlandı |
| 11 | Stockfish entegrasyonu | Planlandı |
| 12 | Görsel hamle açıklamaları | Planlandı |
| 13 | İzinli eğitim ortamlarında otomasyon | Planlandı |
| 14 | Yapay zekâ destekli satranç koçu | Planlandı |
| 15 | Paketleme ve optimizasyon | Planlandı |

## Faz 7'nin sınırları

- [EXPERIMENTS.md](EXPERIMENTS.md) içindeki A, B ve C deneyleri yalnızca artırma profilinde farklılaşır.
- Test bölümü model seçimi bitene kadar açılmaz. `open_split` bunu varsayılan olarak engeller.
- Pilot sonuçları incelenmeden full veri üretilmez.

## B aşaması: kendi satranç zekâmız

A aşaması bittikten sonra araştırılacak konular: Minimax, Alpha-Beta, değerlendirme fonksiyonu, transposition table, iterative deepening, hamle sıralama, taklit öğrenmesi, policy ve value ağları, pekiştirmeli öğrenme, MCTS ve self-play. Şimdi kod yazılmaz. Görüntü tanıma FEN üretip durur, motor bu FEN'i tüketir. Bu sınır korunursa Stockfish yerine kendi motorumuz takılabilir.

Proje, insanlar arası karşılaşmalarda gizli yardım sağlamayı hedeflemez.
