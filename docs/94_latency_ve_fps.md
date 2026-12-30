# 94. Gecikme ve FPS

**Amaç:** "Kaç FPS?" sorusunun neden tek yanıtı olmadığını görmek.

## İki ayrı büyüklük

- **Gecikme:** Bir karenin yakalanmasından sonucunun yayımlanmasına kadar geçen süre.
- **Verim (throughput):** Saniyede tamamlanan iş.

Bir boru hattında üç aşama 10'ar ms sürüyor ve paralel çalışıyorsa verim 100 kare/s, gecikme 30 ms'dir. Kuyruk eklemek verimi artırabilir ama gecikmeyi de artırır. Tahta okurken önemli olan gecikmedir.

## Ayrı sayaçlar

Gerçek pencere, bellekten saniyede 60 görüntüyle beslendi. Her görüntü başka konumdaydı. Beş saniyelik ölçüm, **fiziksel ekran yakalama yoktur**:

| | CNN, GPU | Şablon, CPU | CNN, CPU | Hedef |
|---|---:|---:|---:|---:|
| Görüntü kaynağı (kare/s) | 60,0 | 60,0 | 60,0 | |
| Tanıma (güncelleme/s) | 23,2 | 18,4 | 6,7 | ≥ 10 |
| Model çalışması (1/s) | 23,2 | 14,3 | 5,6 | |
| Pencere (kare/s) | 21,4 | 21,4 | 21,4 | ≥ 15 |
| Kareden sonuca, ortanca (ms) | 50,0 | 70,9 | 181,7 | < 150 |
| Kareden sonuca, p95 (ms) | 74,7 | 93,2 | 211,4 | |

GPU ve şablon hedefleri bu ölçümde karşıladı. CPU'daki CNN karşılamadı. Fiziksel yakalama birkaç ms daha ekler, değeri henüz ölçülmedi.

## Neden ortanca ve p95?

Ortalama, tek bir 200 ms'lik takılmayla kayar. Ortanca olağan kareyi, p95 yirmi karede bir yaşanan kötü durumu anlatır.

## Onay gecikmesi ayrı bir şeydir

Konum durduktan sonra `STABLE` olana kadar:

$$ t_{onay} \approx t_{kare} + 150\ \text{ms} + t_{işlem} $$

Çizilmiş dizilerde kare zamanıyla 167 ms, yeniden bulunan tahtada en çok 233 ms ölçüldü. İşlem süresi buna eklenir. Hedef 500 ms'dir.

## Kendinizi sınayın

1. Tanıma 23/s iken yakalamayı 60'tan 120'ye çıkarmak neyi iyileştirir?
2. Durağan tahtada "Model runs" neden 0 görünür?

<details><summary>Yanıtlar</summary>

1. Yalnızca işlenen karenin biraz daha taze olmasını. Verimi artırmaz, CPU'yu daha çok yorar. 2. Değişmeyen kare yeniden sınıflandırılmaz, önceki okuma geçerlidir.
</details>

[Önceki ders](93_gpu_inference.md) · [Sonraki ders](95_board_state_management.md)
