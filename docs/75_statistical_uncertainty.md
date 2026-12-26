# 75. İstatistiksel belirsizlik

Ölçtüğümüz her sayı bir örneklemden gelir. Başka 200 konum seçseydik sonuç biraz farklı çıkardı. Güven aralığı bu oynamayı gösterir. Ama yalnızca **hesaba kattığı** oynamayı gösterir.

## Kareler bağımsız değildir

D4'te 3.549 dolu kare var. Bunlar 200 tahtadan geldi ve aynı tahtadaki taşlar aynı stili paylaşır. Kareleri bağımsız saymak aralığı yapay olarak daraltır.

## Küme bootstrap

1. 200 konumdan, yerine koyarak 200 konum seç.
2. Seçilen konumların **bütün** kareleriyle ölçütü yeniden hesapla.
3. Bunu 10.000 kez yap.
4. Sonuçların %2,5 ve %97,5 yüzdelikleri aralığı verir.

Seçilen birim (küme) konumdur. Her konum ayrı bir oyundan geldiği için oyun düzeyiyle aynıdır.

## Eşleştirme

Üç model aynı tahtaları gördü. Aynı seçim üç modele de uygulanır ve her tekrarda **fark** hesaplanır. Zor tahtaların etkisi farkta kısmen birbirini götürür.

| D4, dolu kare | Fark (puan) | %95 aralık |
|---|---:|---:|
| B − A | 5,9 | 3,8; 8,0 |
| C − A | 15,8 | 13,8; 17,9 |
| C − B | 9,9 | 8,0; 11,9 |

Tam tahtada C, A'nın çözemediği 43 tahtayı çözdü, tersi 1 tahtada oldu.

## Aralığın söylemediği şey

Yukarıdaki aralıklar bu **beş stili sabit** sayar. "Altıncı bir stilde ne olur?" sorusunda bağımsız birim stildir ve elimizde yalnızca 5 tane vardır. Bu kez Student t aralığı kullanılır:

$$\bar x \pm t_{0{,}975;\,4} \cdot \frac{s}{\sqrt 5}, \qquad t = 2{,}776$$

| D4, stil düzeyinde | Ortalama | %95 aralık |
|---|---:|---:|
| C | 81,7 | 65,7; 97,8 |
| C − A | 15,9 | 4,6; 27,1 |
| C − B | 9,9 | 0,9; 19,0 |
| B − A | 5,9 | −5,7; 17,6 |

C'nin aralığı ±2 puandan ±16 puana çıktı. B − A farkı bu düzeyde sıfırdan ayrılamıyor. Beş stil rastgele seçilmedi, hepsini aynı kişi çizdi. Bu yüzden bu aralık da yaklaşık bir fikir verir.

## Hiç ölçülmeyen belirsizlik

Her model **tek tohumla** eğitildi. Başka bir tohum başka ağırlıklar verir. Bu oynama iki aralıkta da yoktur. C'nin üstünlüğü bu yüzden kesin bir sonuç değil, güçlü bir adaydır. Ayrıca birçok fark birlikte raporlandı ve çoklu karşılaştırma düzeltmesi yapılmadı.

## Sık yapılan hatalar

- 12.800 kareyi 12.800 bağımsız deney saymak.
- Tekrar sayısını artırınca belirsizliğin azalacağını sanmak. 10.000 tekrar yalnızca hesap gürültüsünü azaltır.
- Sıfır hatadan sıfır belirsizlik çıkarmak.

## Kendinizi sınayın

1. Neden kare değil konum seçiyoruz?
2. Aralığı gerçekten daraltmak için ne eklenmeli: bootstrap tekrarı, konum, stil veya tohum?

<details><summary>Yanıtlar</summary>

1. Aynı tahtadaki hatalar birlikte oluşur. 2. Soruya bağlıdır. Yeni stillere genelleme için stil, artırma karşılaştırması için tohum. Tekrar hiçbirini daraltmaz.
</details>

[Sonraki: Gerçek görüntü değerlendirmesi](76_real_world_evaluation.md)
