# 42 · Stride ve padding

**Stride** (adım) kernel'in her seferinde kaç piksel kayacağını, **padding** (dolgu) kenarlara kaç piksel ekleneceğini belirler. İkisi birlikte çıktı boyutunu verir.

`çıktı = ⌊(n + 2p − k) / s⌋ + 1`

## Adım adım

| İşlem | n, k, p, s | Hesap | Çıktı |
|---|---|---|---:|
| Projedeki evrişim | 64, 3, 1, 1 | (64 + 2 − 3)/1 + 1 | 64 |
| Dolgusuz evrişim | 64, 3, 0, 1 | (64 − 3)/1 + 1 | 62 |
| Max pooling | 64, 2, 0, 2 | (64 − 2)/2 + 1 | 32 |
| Adımlı evrişim | 64, 3, 1, 2 | ⌊63/2⌋ + 1 | 32 |

3 × 3 kernel için p = 1, s = 1 boyutu korur. Genel kural: tek sayılı k için p = (k − 1)/2.

Dolgusuz sekiz evrişim her seferinde 2 piksel kaybettirirdi. Kenar pikselleri de daha az pencereye girerdi. Karenin kenarına yaklaşan taş parçaları için dolgu yararlıdır. Eklenen değer 0'dır. Standartlaştırılmış girdide 0 siyah değil, **eğitim ortalaması rengidir**.

## Alıcı alan

**Alıcı alan** (receptive field) bir çıktının girdide görebildiği bölgedir. Her katman onu `(k − 1) × o ana kadarki adımların çarpımı` kadar büyütür.

| Aşama | Artış | Alıcı alan |
|---|---|---:|
| Blok 1 evrişimleri | 2 + 2 | 5 |
| Havuzlama | 1 | 6 |
| Blok 2 evrişimleri | 4 + 4 | 14 |
| Havuzlama | 2 | 16 |
| Blok 3 evrişimleri | 8 + 8 | 32 |
| Havuzlama | 4 | 36 |
| Blok 4 evrişimleri | 16 + 16 | **68** |

Son blokta kuramsal alan 68 pikseldir, yani 64 piksellik karenin tamamını kapsayabilir. Bir taşı tanımak için dış hattın bütünü gerekebildiğinden bu iyi bir özelliktir.

```python
def output_size(n, k, p=0, s=1):
    return (n + 2 * p - k) // s + 1


print(output_size(64, 3, 1), output_size(64, 2, s=2))  # 64 32
```

## Sık yapılan hatalar

- Padding'i görüntüye bilgi eklemek sanmak.
- Tek boyutlu haritada havuzlamanın son satırı atacağını unutmak: 65 → 32.
- Stride'ı yalnızca hız ayarı sanmak. Ayrıntı da kaybolur.

## Kendinizi sınayın

1. 5 × 5 kernel ile boyutu korumak için p kaç olmalı?
2. Dördüncü blokta da havuzlama olsaydı çıktı kaça kaç olurdu?

<details><summary>Yanıtlar</summary>

1. 2. 2. 4 × 4.
</details>

[ReLU](43_relu.md)
