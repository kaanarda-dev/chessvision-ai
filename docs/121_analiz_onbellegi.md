# 121. Analiz önbelleği

**Amaç:** Hangi yanıtın hangi soruya ait olduğunu eksiksiz yazmak.

Bir hamle geri gidip ileri geldiğinizde aynı analizi beklemek gereksizdir. Önbellek tamamlanmış sonucu saklar. Zor olan saklamak değil, **doğru anahtarı** seçmektir.

## Anahtar

| Parça | Yoksa ne olur? |
|---|---|
| Tam FEN | Rok hakkı veya geçerken alma farkı kaybolur |
| Son alış veya piyon hamlesinden sonraki konumlar | Tekrarla berabere olan hamle fark edilmez |
| Motor adı ve sürümü | Eski sürümün puanı yeni sanılır |
| İş parçacığı, bellek, WDL | Başka ayarın sonucu gelir |
| Derinlik, süre, düğüm, zaman tavanı | Sığ sonuç derin sanılır |
| Aday sayısı | Üç satır istenir, bir satır gelir |

Bakış açısı anahtarda yoktur, çünkü puan hep beyaza göre saklanır. Ön ayar adı da yoktur: aynı sınırları olan iki ad aynı sorudur.

Örnek: `Af3 Af6 Ag1 Ag8` sonrasında taşlar başlangıçtaki gibidir. Ama konum bir kez yinelenmiştir. Anahtarlar farklıdır, testte de sınanır.

## "10 derinlik 15'in yerine geçer mi?"

Geçmez. Tersi, 15'i 10 isteyene vermek savunulabilir, ama ölçüm ve karşılaştırmayı bozar. Kural basit tutuldu: **sınırlar birebir aynı olmalı.** Yarım kalan aramalar hiç saklanmaz.

## LRU

En çok 256 kayıt tutulur. Dolunca **en uzun süredir kullanılmayan** çıkar. `OrderedDict` ile bulma, sona taşıma ve baştan silme $O(1)$'dir.

$$ \text{isabet oranı} = \frac{\text{isabet}}{\text{isabet} + \text{ıska}} $$

## Belirlenimsizlik

Süre sınırlı aramada ulaşılan nokta işlemcinin o anki yüküne bağlıdır. Çok iş parçacıklı aramada parçacıklar ortak tabloya farklı sırayla yazar. İki koşu farklı puan, hatta farklı hamle verebilir. Önbellek bu yüzden ayrıca **tutarlılık** sağlar: aynı konuma dönünce aynı yanıtı görürsünüz. Ekranda `from the cache` yazar. Yeni bir koşu için `8` ile temizleyin.

Yinelenebilir sonuç gerekiyorsa tek iş parçacığı ve düğüm sınırı kullanın.

## Kendinizi sınayın

1. Yarım hamle sayacı (50 hamle kuralı) anahtarda olmalı mı?
2. İsabet oranı %90 ise program iyi midir?

<details><summary>Yanıtlar</summary>

1. Evet. FEN’in parçasıdır, 98’deki konum ile 0’daki konum farklı değerlendirilir. 2. Yalnızca kullanıcının aynı konumlara çok döndüğünü söyler, analizin kalitesini söylemez.
</details>

[Önceki ders](120_asenkron_surec_ve_iptal.md) · [Sonraki ders](122_gercek_zamanli_butunlestirme.md)
