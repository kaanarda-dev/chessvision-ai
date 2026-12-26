# 21 · Veri kümesi oluşturma

Bir **veri kümesi** örnekleri, etiketleri ve bunların nasıl üretildiğini açıklayan kayıtları bir araya getirir. Bir PNG dosyasının hangi oyundan geldiğini kaydetmezsek aynı oyunun başka bir karesini yanlışlıkla test bölümüne koyabiliriz.

## ChessVision'da üretim sırası

1. Tohum ve deneme sırası kaynak grubunun bölümünü belirler.
2. Başlangıç konumundan itibaren yasal hamleler oynanır. Aynı taş dizilimine ulaşan ikinci bir oyun elenir.
3. Çizici temayı, taş stilini, çözünürlüğü ve yönü seçer. Tahtanın gerçek sınırlarını hücre çıkarıcıya verir.
4. Altmış dört hücrenin her biri konumdan etiketlenir. Kota ve çeşitlilik süzgeçlerinden geçenler 64 × 64 RGB PNG olarak yazılır.
5. Doğrulayıcı hamleleri tekrar oynar, tahtayı yeniden çizer ve her kayıtlı karenin piksellerini karşılaştırır.

Bir kaynakta 32 boş kare olması 32 bağımsız örnek kazandırmaz. Bu yüzden tek tahtadan bir sınıfa en fazla bir örnek alınır. Tüm sürümde aynı piksel içeriği yalnızca bir kez saklanır.

## Sentetik görüntü ve gerçek görüntü

**Sentetik veri** burada bir satranç konumunun programla çizilmesiyle elde edilir. Hangi taşın nerede olduğu ve karenin sınırı kesin olarak bilinir. Gerçek ekranlarda ekran ölçeği, sıkıştırma, son hamle vurgusu, simge tasarımı veya kısmen kesilmiş bir tahta farklı pikseller üretir. Eğitim ile kullanım ortamlarının dağılımları arasındaki bu fark, sentetik veriden gerçek görüntülere geçişte bir **alan farkı** oluşturur.

![Aynı taş dizilimiyle farklı zemin ve şekiller](images/tas_stilleri.png)

On temayı beş stille eşleştirmek 50 olası ikili verir. Binlerce benzer çizim, hiç görülmemiş bir taş tasarımının yerini tutmayabilir. Yeni örneklerin hangi koşulları kapsadığına ve hangi hataları açığa çıkardığına bakın.

**Uygulama.** Bir smoke sürümünün `manifests/samples.jsonl` dosyasından bir kayıt seçin. `board_id` ile `sources.jsonl` içindeki kaynağı bulun. Aynı sürümdeki `dataset_config.yaml` dosyasından tohum ve kütüphane sürümlerini doğrulayın. Yeniden üretimde klasör kimliği ve çalışma süreleri değişebilir.

[Sonraki ders · Etiketleme](22_etiketleme.md)
