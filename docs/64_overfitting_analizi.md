# 64 · Overfitting analizi

**Overfitting** (aşırı uyum), modelin eğitim örneklerine özgü ayrıntıları öğrenip yeni örneklerde başarısız olmasıdır. Tipik işareti, eğitim kaybı düşerken doğrulama kaybının **kalıcı** biçimde yükselmesidir.

## Eğrileri okuma

| Görünüm | Olası yorum |
|---|---|
| İki kayıp da yüksek | Yetersiz öğrenme |
| İkisi de düşüyor | Öğrenme sürüyor |
| Eğitim düşüyor, doğrulama kalıcı yükseliyor | Aşırı uyum |
| Doğrulama zıplıyor, sonra dönüyor | Kararsız eğitim, tek başına aşırı uyum değil |

![Doğrulama doğruluğu](images/phase7_val_accuracy.png)

Bizim eğrilerimiz dördüncü satıra uyar. Düşüşler 3. ile 12. epoch arasındadır ve geri döner.

## Sonuç

| Seçilen model | Eğitim doğruluğu (artırmasız) | Doğrulama doğruluğu | Fark | Eğitim kaybı (artırmasız) | Doğrulama kaybı |
|---|---:|---:|---:|---:|---:|
| A NONE | %100 | %100 | 0 | 0,00023 | 0,00025 |
| B LIGHT | %100 | %100 | 0 | 0,00021 | 0,00023 |
| C STANDARD | %100 | %100 | 0 | 0,00015 | 0,00016 |

Bu doğrulama bölümünde aşırı uyum belirtisi yok. Bu cümlenin sınırı **"bu doğrulama bölümünde"** ifadesidir.

## Eğitim doğruluğu neden yetmez?

Her kareyi ezberleyen bir tablo da %100 eğitim doğruluğu alır. Doğrulama ise ancak **eğitimden farklı olduğu ölçüde** bilgi verir. Bizde iki bölüm farklı konum ve tahtalardan gelir, fakat aynı 10 temayı ve aynı 5 taş stilini paylaşır. Doğrulamadaki 480 tema, stil ve sınıf bileşiminden yalnızca **1'i** eğitimde yoktur.

Peki görev bu yüzden önemsiz mi? Modelsiz iki karşılaştırma yaptık:

| Yöntem | Doğrulama doğruluğu |
|---|---:|
| En yakın sınıf ortalaması, ham piksel | %24,72 |
| En yakın eğitim karesi (1-NN), ham piksel | %67,90 |
| ChessVisionNetV1 | %100 |

Piksel kopyalamak 313 hata yapar. Ağ bundan fazlasını öğrenmiştir. Yine de **görmediği bir taş çizimini** tanıyıp tanımadığı bilinmiyor. Model aşırı uyumu taş stillerine yapmış olabilir ve bu bölüm onu gösteremez.

## Geçici düşüşler için hipotez

Eğitimde BatchNorm grubun kendi istatistiklerini, doğrulamada ise birikmiş istatistikleri kullanır. Ağırlıklar hızlı değişirken birikmiş değerler geride kalabilir. Bu, eğitim doğruluğu %99,9 iken doğrulamanın düşmesiyle uyumludur. **Sınanmadı.** Sınamak için o epoch'un ağırlıklarıyla istatistikleri yeniden hesaplayıp doğrulamayı tekrarlamak gerekir. O ağırlıklar saklanmadı.

## Kendinizi sınayın

1. Doğrulama eğitimin birebir kopyası olsaydı genelleme farkı ne söylerdi?
2. Yeni taş stiline genellemeyi nasıl ölçersiniz?

<details><summary>Yanıtlar</summary>

1. Hiçbir şey, ezber de sıfır fark üretir. 2. Bir stili eğitimden tamamen çıkarıp yalnızca onunla doğrulama yaparak.
</details>

[Checkpoint ve resume](65_checkpoint_ve_resume.md)
