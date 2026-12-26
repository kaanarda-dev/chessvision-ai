# 78. Referans etiketleme

**Tanım:** Ölçümde doğru kabul edilen kutu, yön ve kare etiketleri. Hatalı referans, doğru modeli yanlış gösterir.

## Kayıtta ne var?

Dosya adı ve göreli yol, boyut, SHA-256, kutu `[x, y, w, h]`, yön, kare etiketleri, grup (R1 zemin, R2 taş, R3 karışık), taş ve tema kimliği, kategori, durum, not ve gözden geçiren.

## Sınır nasıl bulundu?

1. Komşu piksel sütunları arasındaki renk farkının **medyanı** alınır. Kare kenarı bütün satırlardan geçer, taş kenarı yalnızca birkaçından. Medyan bu yüzden taşları bastırır.
2. İç çizgilerin $x_k = x_0 + k\,s$ düzenine en iyi uyan başlangıç $x_0$ ve adım $s$ seçilir.
3. Aynı arşivdeki görüntüler aynı ölçekte olduğundan ortak adım medyanla bulunur: tahtada 93, önizlemede 90 piksel.
4. Her kutu ızgara bindirmesi ve büyütülmüş köşelerle gözle denetlenir.

Yöntem ne tahta algılayıcısını ne de CNN'i kullanır. Aksi hâlde ölçtüğümüz şeyi referans yapmış olurduk.

## Kırpılmış kenarlar

Bazı ekran görüntüleri tahtanın kenarını 1–5 piksel kesiyor. Kutuyu görüntüye sıkıştırmak iç çizgileri 4 piksele kadar kaydırıyordu. Bu yüzden gerçek kutu saklanır (örneğin $x=-4$) ve eksik şerit kenar pikseli yinelenerek doldurulur. Bu yalnızca R-A'da yapılır. R-B özgün görüntüyü alır.

## Belirsizlik gizlenmez

| Durum | Sayı | Ne yapıldı? |
|---|---:|---|
| Perspektifli 3B önizleme (39) | 1 görüntü | Tümüyle dışlandı |
| Kırpık ve taşan önizlemeler (18, 37, 38) | 3 görüntü | Üst iki sıra belirsiz (18 kare), alt sıra ayrı raporlandı |
| Miğfer biçimli taş (17) | 1 kare | Belirsiz, ölçülmedi |
| Aynı pikselli zemin (15 ve 27) | 1 çift | Bir kez sayıldı |

Kalan asıl önizleme kümesi 35 görüntü ve 314 karedir (209 dolu, 105 boş). Önizlemelerde beyaz piyon, fil, vezir ile siyah at, kale, şah hiç yoktur.

## Dondurma

`--validate` her kaydı denetler, sonra `frozen.json` içine bütün etiket ve görüntülerin tek imzasını yazar. Ölçüm imza olmadan başlamaz. Sonradan değişen bir etiket hata verir.

## Kim doğruladı?

Kayıtlar yapay zekâ asistanının görsel incelemesiyle onaylandı ve `reviewer` alanında bu açıkça yazıyor. Proje sahibinin ayrıca denetlemesi önerilir: `evaluate real --annotate` dondurulmuş kayıtları salt okunur açar.

Renkli setlerde (kahverengi, altın, neon) taraf, renkten değil dizilişten belirlendi: önizlemelerin hepsinde üst sıra siyahtır.

## Sık yapılan hatalar

- Etiketi model tahminine bakarak seçmek.
- Emin olunmayan kareyi sessizce kümeden çıkarmak.
- Kutuyu görüntü sınırına yuvarlayıp hizayı bozmak.

## Kendinizi sınayın

1. Kenar profilinde neden ortalama yerine medyan ağırlıklı bir ölçü kullanılır?
2. Dondurma neden tahminden **önce** yapılır?

<details><summary>Yanıtlar</summary>

1. Taş kenarları ortalamayı yükseltir ama satırların çoğunda bulunmadığı için medyanı etkilemez. 2. Etiketlerin sonuca göre değiştirilmesini önlemek için.
</details>

[Sonraki: Uçtan uca doğruluk](79_end_to_end_accuracy.md)
