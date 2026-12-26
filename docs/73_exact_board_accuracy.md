# 73. Tam tahta doğruluğu

Tam tahta doğruluğu, 64 karesinin **hepsi** doğru okunan tahtaların oranıdır. FEN ve motor analizi için önemli olan budur. Tek bir yanlış taş bütün konumu bozar.

## Tanım

$$\text{Tam tahta} = \frac{1}{B}\sum_{b=1}^{B} \prod_{s=1}^{64} [\hat y_{bs} = y_{bs}]$$

## Kare doğruluğundan hesaplanamaz

Hatalar bağımsız olsaydı, dolu kare doğruluğu $a$ ve ortalama $n$ taş için sonuç kabaca $a^n$ olurdu. Model C, D4'te $a = 0{,}8163$ ve tahta başına ortalama 17,7 taş verir: $0{,}8163^{17{,}7} \approx 0{,}027$.

Ölçülen değer **%22,0**. Fark büyüktür, çünkü hatalar bağımsız değildir. Bir tahtadaki bütün taşlar aynı stildedir. `heritage` tahtalarının %80'i hatasızken `contour` tahtalarının yalnızca %2,5'i hatasızdır. Bu yüzden değer tahtalar üzerinde doğrudan ölçüldü.

## Ölçüm (D4, 200 tahta)

| | A | B | C |
|---|---:|---:|---:|
| Kare doğruluğu | %90,5 | %92,2 | %94,9 |
| Tam tahta | %1,0 | %4,0 | %22,0 |
| 1 hata | %6,5 | %6,5 | %17,0 |
| 2 hata | %15,5 | %15,5 | %11,0 |
| 3 ve üstü | %77,0 | %74,0 | %50,0 |
| Ortalama hata | 6,07 | 5,03 | 3,26 |
| En çok hata | 19 | 20 | 17 |

%94,9 kare doğruluğu kulağa hoş gelir, ama beş tahtadan yaklaşık dördü yanlış okunur.

## Kural yardımı kullanılmadı

"İki beyaz şah olamaz" gibi kurallar bazı hataları düzeltebilirdi. Burada ağın ham çıktısı ölçüldü. Kural tabanlı düzeltme ayrı bir bileşendir ve katkısı ayrı ölçülmelidir.

Bu ölçüm tahta sınırlarını **bilinen** kabul eder. Otomatik tespitteki konum hatası burada yoktur.

## Sık yapılan hatalar

- Yalnızca kare doğruluğu yazmak.
- Boş tahtaya yakın konumlarla ölçüp kalabalık konumlara genellemek.

## Kendinizi sınayın

1. Bütün kareleri boş sayan bir model D4'te kaç kare doğruluğu alır?
2. Bu modelin tam tahta doğruluğu nedir?

<details><summary>Yanıtlar</summary>

1. 9.251 / 12.800 = %72,3. 2. Sıfır. Her tahtada en az iki şah vardır.
</details>

[Sonraki ders: Hata analizi](74_error_analysis.md)
