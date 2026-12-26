# 88. Tohum duyarlılığı

**Amaç:** Bir sonucun yöntemden mi, şanslı bir başlangıçtan mı geldiğini ayırmak.

## Tohum neyi değiştirir?

Kare sırasını, artırmayı ve dropout'u. Sıfırdan eğitimde ayrıca başlangıç ağırlıklarını. Kod, veri ve ayarlar aynı kalsa da her tohum başka bir ağ üretir. Tek koşu bu dağılımdan çekilmiş tek örnektir.

## Bu projede ne görüldü?

| Strateji | Tohum | Doğrulama hatası | Seçilen epoch | Doğrulama kaybı |
|---|---:|---:|---:|---:|
| Sıfırdan | 42 | 0 / 64 | 24 | 6,6·10⁻⁵ |
| Sıfırdan | 123 | 0 / 64 | 38 | 5,5·10⁻⁵ |
| Sıfırdan | 2026 | 0 / 64 | 40 | 4,4·10⁻⁵ |
| İnce ayar | 42 | 0 / 64 | 36 | 2,3·10⁻⁵ |
| İnce ayar | 123 | 0 / 64 | 34 | 2,2·10⁻⁵ |
| İnce ayar | 2026 | 0 / 64 | 33 | 2,8·10⁻⁵ |

Son epoch'larda altı koşu da aynı yere vardı. Yol aynı değildi: sıfırdan eğitimin 2026 tohumu 6. epoch'ta doğrulamada %76,6'ya, 9. epoch'ta %84,4'e düştü, 10. epoch'tan sonra %100'de kaldı. İnce ayar koşularının hiçbiri doğrulamada hata yapmadı. Yalnızca 42 tohumunu çalıştırsaydık bu kararsızlığı görmezdik.

Düşüşün nedeni sınanmadı. Yüksek öğrenme oranı ve BatchNorm istatistiklerinin geriden gelmesi olası adaylardır.

## Ortalama ve seçim

Strateji, üç tohumun **ortalamasıyla** seçilir. Hepsi 1,0 makro F1 verdiğinden kural ikinci ölçüte, ortalama kayba geçti: ince ayar 2,4·10⁻⁵, sıfırdan 5,5·10⁻⁵. Bu fark doğru sayılan karelerde güvenin ne kadar 1'e yakın olduğunu gösterir. **İnce ayarın daha doğru olduğunu göstermez.**

## Sık yapılan hatalar

- Üç tohum çalıştırıp yalnızca en iyisini bildirmek.
- Üç tohumla standart sapmayı kesin bilgi saymak.
- Tavana ulaşmış bir ölçümde küçük kayıp farkını başarı farkı diye yazmak.

## Kendinizi sınayın

1. İnce ayar koşuları neden başlangıçta birbirine daha yakındır?
2. Altı koşu da 64/64 ise tohum duyarlılığı yok denebilir mi?

<details><summary>Yanıtlar</summary>

1. Aynı ağırlıklarla başlarlar ve öğrenme oranı on kat küçüktür. 2. Hayır. Tek tahta farkı gösteremeyecek kadar kolay ve küçüktür, ayrıca eğitim sırasında belirgin fark görüldü.
</details>

[Önceki ders](87_ozel_ve_genel_model.md) · [Sonraki ders](89_bagimsiz_test_ve_secim_yanliligi.md)
