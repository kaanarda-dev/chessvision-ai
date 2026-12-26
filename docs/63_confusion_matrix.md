# 63 · Confusion matrix

**Confusion matrix** (karışıklık matrisi), her gerçek sınıfın hangi sınıf olarak tahmin edildiğini sayar. Bizde satır **gerçek**, sütun **tahmindir**. Başka kaynaklar tersini kullanabilir, önce eksen adlarına bakın.

## Nasıl okunur?

Üç sınıflı uydurma bir örnek:

| Gerçek ↓ / Tahmin → | Fil | Piyon | At |
|---|---:|---:|---:|
| Fil | 60 | 15 | 0 |
| Piyon | 2 | 73 | 0 |
| At | 0 | 0 | 75 |

1. **Köşegen** doğru tahminlerdir.
2. **Satır boyunca** okuyun: 75 filin 15'i piyon sanılmış. Fil recall'u 60/75 = 0,80.
3. **Sütun boyunca** okuyun: "piyon" denen 88 karenin 73'ü piyon. Piyon precision'ı 0,83.
4. **Simetriye** bakın: fil sık sık piyon sanılıyor, tersi nadir. Bu tek yönlü bir karışıklıktır.

**Ham** matris örnek sayısını, **normalize** matris satır oranını gösterir. Sınıf sayıları eşit değilse renkleri karşılaştırmak için normalize olan gerekir.

## Faz 7 sonucu

![Deney C karışıklık matrisi](images/phase7_confusion_matrix.png)

Üç deneyin seçilen modellerinde matris aynıdır: köşegende 13 × 75, dışında sıfır. Hiç hata olmadığı için yanlış sınıflandırma, fil ve piyon, şah ve vezir gibi hata galerileri **üretilmedi**. Boş galeri yerine her grubun sayısı `errors/counts.json` dosyasına 0 olarak yazıldı.

## Hata yoksa neye bakılır?

En düşük olasılıklı doğru tahminlere bakılabilir. Bunlar hata değildir, yalnızca modelin en az emin olduğu karelerdir.

| Deney | Gerçek sınıf | İkinci sıradaki sınıf | Olasılık |
|---|---|---|---:|
| A | Beyaz şah | Beyaz at | 0,9926 |
| B | Siyah at | Siyah fil | 0,9950 |
| C | Siyah kale | Siyah şah | 0,9981 |

Bir "zor sınıf" sonucu çıkarmak için bu üç kare yetmez.

## Eksik kalan kayıt

Epoch geçmişinde renk gruplarının recall'u vardır, ama her epoch'un tam matrisi saklanmadı. Bu yüzden örneğin C'nin 9. epoch'unda beyaz taşların hangi sınıflarla karıştığı artık bilinemez.

## Kendinizi sınayın

1. Bir sütunun tamamı sıfırsa ne anlaşılır?
2. Normalize matrisin satır toplamı neden 1'dir?

<details><summary>Yanıtlar</summary>

1. Model o sınıfı hiç tahmin etmemiştir. 2. Her satır o sınıfın gerçek örnek sayısına bölünür.
</details>

[Overfitting analizi](64_overfitting_analizi.md)
