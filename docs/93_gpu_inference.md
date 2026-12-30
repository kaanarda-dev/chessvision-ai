# 93. GPU ile çıkarım

**Amaç:** GPU'nun neyi hızlandırdığını, neyi hızlandırmadığını ölçerek görmek.

## Ölçüm

1920×1080 çizilmiş görüntü, 744 piksellik tahta, her karede başka konum, 60 tur, ortanca süre (ms). Fiziksel yakalama dahil değildir.

| Aşama | CNN, GPU | CNN, CPU | Şablon, CPU |
|---|---:|---:|---:|
| Değişim denetimi | 2,7 | 3,4 | 2,6 |
| 64 kareyi kesme | 3,5 | 4,3 | 3,4 |
| Standartlaştırma | 3,5 | 4,3 | yok |
| Model | **9,2** | **134,4** | **35,1** |
| Şüphe denetimi | 5,6 | 7,3 | 5,4 |
| Toplam | 25,4 | 153,7 | 47,2 |

Model GPU'da yaklaşık 15 kat hızlıdır, toplam yalnızca 6 kat. Kalan süre CPU'da geçer. Amdahl yasası: bir bölümü ne kadar hızlandırırsanız hızlandırın, toplam kazancı hızlanmayan bölüm sınırlar. Burada model 0 ms sürse bile toplam yaklaşık 16 ms olurdu.

## Doğru ölçmek

CUDA çağrıları eşzamansızdır: Python satırı döndüğünde hesap bitmemiş olabilir. Süre almadan önce `torch.cuda.synchronize()` gerekir. Yoksa model 1 ms görünür ve bedel başka satıra yazılır.

## Aktarım

Girdi 64·3·64·64·4 bayt ≈ 3 MiB'dir. Tek seferde gider, dönüşte yalnızca 64·13 sayı gelir. Kare başına ayrı aktarım yapılmaz.

## GPU yoksa

`auto`, gerçek bir CUDA hesabını CPU ile karşılaştırır. Tutmazsa CPU'ya geçer ve ekranda söyler. `--device cuda` açıkça istenmişse sessizce geçmez, hata verir. Çalışırken GPU hatası oluşursa ağ CPU'da yeniden yüklenir ve uyarı görünür.

CPU'da CNN hedeflenen saniyede 10 okumaya **ulaşamadı** (pencerede 5,6 model çalışması). GPU'suz bilgisayarda `M` ile şablon eşleştirmeye geçmek daha hızlıdır, ama renkli karelerde daha sık kararsız kalır.

## Kendinizi sınayın

1. Yarım duyarlık (float16) toplamı en çok ne kadar kısaltabilir?
2. Pencere penceresiz ölçümden neden yavaştır?

<details><summary>Yanıtlar</summary>

1. En çok model süresi kadar, 25,4 ms'nin 9,2'si. Sonuçların değişmediği de ayrıca gösterilmelidir. 2. Çizim, yakalama ve tanıma aynı CPU'yu ve Python'un genel kilidini paylaşır.
</details>

[Önceki ders](92_frame_processing.md) · [Sonraki ders](94_latency_ve_fps.md)
