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
| 8.1 | Bağımsız test | Tamamlandı. 975 sentetik karede 0 hata ([rapor](faz_8_1_raporu.md)) |
| 8.2 | Görülmemiş taş stili değerlendirmesi | Tamamlandı. Yeni çizimde C dolu karelerin %82'sini, tahtaların %20–22'sini doğru bildi ([rapor](faz_8_2_raporu.md)) |
| 8.3 | Gerçek görüntü değerlendirmesi | Tamamlandı (0.8.0). C taşların %77'sini, uçtan uca %60'ını doğru bildi, 15 tahtada 0 tam okuma ([rapor](faz_8_3_raporu.md)) |
| 8.4.1 | Tek temalı özelleşmiş veri: Studio, konum planı, depo, eğitim hazırlığı | Tamamlandı, 16 gerçek ve 25 çizilmiş tahta ([rapor](faz_8_4_1_raporu.md)) |
| 8.4.2 | Tek tema için sıfırdan eğitim ve ince ayar, şablon eşleştirme ve Model C ile kıyas | Tamamlandı, ayrılmış 10 tahtada 10 / 10, Model C 0 / 10 ([rapor](faz_8_4_2_raporu.md)) |
| 8.4 (genel) | Genel modelin genellemesi: yeni özgün taş çizimleri, dokulu zeminler, en az üç tohum | Önerildi, başlanmadı |
| 9 | Gerçek zamanlı taş sınıflandırma | Yazılım tamamlandı (0.9.0), çevrimdışı ölçüldü, elle denendi. Fiziksel ekranda sistematik ölçüm yok ([rapor](faz_9_raporu.md)) |
| 10 | Oyun takibi, yasal hamle ve FEN üretimi | Tamamlandı (0.10.0), çevrimdışı ölçüldü. Gerçek ekranda bir kez elle gösterildi ([rapor](faz_10_raporu.md)) |
| 11 | Stockfish entegrasyonu | Yazılım tamamlandı (0.11.0), gerçek motorla sınandı ve ölçüldü. Fiziksel ekranla birlikte deneme bekliyor ([rapor](faz_11_raporu.md)) |
| 11.1 | Rozetler, oyun sonu, yardımlı kurtarma | Yazılım tamamlandı (0.11.1), çizilmiş görüntülerle sınandı. Gerçek ekran doğrulaması bekliyor ([rapor](faz_11_1_raporu.md)) |
| 12 | Görsel hamle açıklamaları | Planlandı |
| 13 | İzinli eğitim ortamlarında otomasyon | Planlandı |
| 14 | Yapay zekâ destekli satranç koçu | Planlandı |
| 15 | Masaüstü uygulamasının paketlenmesi | Planlandı |

## Faz 8'in alt fazları

| Alt faz | Soru | Gereken | Sınır |
|---|---|---|---|
| 8.1 | Seçilen model ayrılmış 975 karede ne yapıyor? | C, epoch 28 ve test bölümü | Yapıldı. Bu kareler yeni bir model için artık bağımsız değildir |
| 8.2 | Model hiç görmediği taş çizimini tanıyor mu? | Yeni taş tasarımları içeren ayrı bir veri sürümü | Yapıldı. Beş yeni stil ve beş yeni tema kullanıldı. Bu stiller eğitime alınırsa ölçüm için yenileri gerekir |
| 8.3 | Gerçek satranç görüntülerinde doğruluk nedir? | İzinli, FEN ve yönü elle doğrulanmış görüntüler | Yapıldı. 15 tahta tek konumdur, genel oyun başarısını göstermez. Görüntüler eğitime alınmaz |

Üç sonuç ayrı raporlanır ve tek bir başarı sayısında birleştirilmez. Artırma profillerinin karşılaştırması 8.2 verisiyle, en az üç tohumla yinelenebilir. Full veri üretiminden önce taş çizimi çeşitliliği artırılmalıdır. 8.2, kaybın temadan değil taş biçiminden geldiğini gösterdi.

## B aşaması: kendi satranç zekâmız

A aşaması bittikten sonra araştırılacak konular: Minimax, Alpha-Beta, değerlendirme fonksiyonu, transposition table, iterative deepening, hamle sıralama, taklit öğrenmesi, policy ve value ağları, pekiştirmeli öğrenme, MCTS ve self-play. Şimdi kod yazılmaz. Görüntü tanıma FEN üretip durur, motor bu FEN'i tüketir. Faz 11'de motor `engine.stockfish_engine.Engine` arayüzünün arkasındadır. Bu sınır korunursa Stockfish yerine kendi motorumuz takılabilir.

Proje, insanlar arası karşılaşmalarda gizli yardım sağlamayı hedeflemez.
