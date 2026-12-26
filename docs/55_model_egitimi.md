# 55 · Model eğitimi

**Eğitim**, ağırlıkları örneklerdeki hatayı azaltacak biçimde adım adım değiştirmektir. Faz 6'da ağ yazılmıştı, ağırlıkları rastgeleydi. Faz 7'de aynı ağ üç kez, üç farklı artırma profiliyle eğitildi.

## Bir adımda ne olur?

```text
64 kare ─► ağ ─► logit [64,13] ─► çapraz entropi ─► geri yayılım ─► AdamW ─► yeni ağırlıklar
```

1. Ağ her kare için 13 logit üretir.
2. Çapraz entropi, doğru sınıfın olasılığı düşükse büyük bir kayıp verir.
3. Geri yayılım her ağırlık için "bu ağırlık artarsa kayıp ne kadar değişir?" sorusunu yanıtlar. Yanıt **gradyandır**.
4. Optimize edici ağırlığı gradyanın tersine küçük bir adım kaydırır.

## Kayıp neden azalır?

Küçük bir adım için `L(θ − ηg) ≈ L(θ) − η‖g‖²` olur. `‖g‖²` negatif olamadığından yeterince küçük η ile o grubun kaybı azalır. Bu bir garanti değil, birinci dereceden yaklaşımdır. Adım büyükse veya sonraki grup farklıysa kayıp artabilir.

Deney A'nın (NONE) ilk epoch'ları:

| Epoch | Eğitim kaybı | Eğitim doğruluğu | Doğrulama kaybı | Doğrulama doğruluğu |
|---:|---:|---:|---:|---:|
| 1 | 1,4727 | %54,07 | 0,7946 | %73,03 |
| 2 | 0,2513 | %97,58 | 0,1808 | %96,92 |
| 3 | 0,0337 | %99,91 | 0,0169 | %100,00 |
| 4 | 0,0142 | %99,96 | **1,6740** | **%55,28** |

Rastgele tahminin kaybı `ln 13 = 2,565` olurdu. Ağ ilk epoch'un ortalamasında bunun altına inmiştir.

![Eğitim kaybı](images/phase7_train_loss.png)

## Dördüncü satır neden önemli?

Eğitim kaybı düşerken doğrulama doğruluğu %55'e geriledi. Yalnızca eğitim tablosuna bakan biri bunu göremezdi. **Doğrulama bölümü** ağırlık güncellemesinde kullanılmaz, bu yüzden eğitimde görülmeyen karelerdeki davranışı gösterir. Ayrıntı [overfitting analizinde](64_overfitting_analizi.md).

## Üç veri bölümü

| Bölüm | Örnek | Görevi | Faz 7'de |
|---|---:|---|---|
| Eğitim | 4.550 | Ağırlıkları güncellemek | Kullanıldı |
| Doğrulama | 975 | Epoch ve model seçmek | Kullanıldı |
| Test | 975 | Seçim bittikten sonra tek ölçüm | **Açılmadı** |

Doğrulama sonucuna bakarak seçim yaptığımız için o sonuç hafifçe iyimserdir. Test bölümü bu yüzden ayrı tutulur. Ona bakıp karar değiştirirsek o da doğrulama bölümüne dönüşür.

## Kullanım

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m chessvision train --all --device cuda
& $py -m chessvision train --status
```

## Sık yapılan hatalar

- Düşük eğitim kaybını başarı saymak.
- Sentetik doğrulama sonucunu gerçek ekran başarısı gibi sunmak. Bu projede gerçek ekran başarısı henüz ölçülmedi.

## Kendinizi sınayın

1. Gradyan sıfırsa düz gradyan inişinde ağırlık değişir mi?
2. Test bölümüne beş kez bakıp en iyi modeli seçmek neden sakıncalıdır?

<details><summary>Yanıtlar</summary>

1. Hayır. AdamW'de ise momentum ve ağırlık azaltma nedeniyle değişebilir. 2. Seçim test bölümüne göre yapılmış olur, ölçüm artık bağımsız değildir ve iyimserleşir.
</details>

[Training loop](56_training_loop.md)
