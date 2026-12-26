# 80. Modelin hata çözümlemesi

**Amaç:** "Kaç hata var?" sorusundan "hangi tür hata, nerede ve neden?" sorusuna geçmek.

## Yöntem

1. Hataları stil, tema ve sınıf bazında gruplayın.
2. Tek bir grupta toplanan hatayı ayırın.
3. Rakip açıklamayı bir kontrolle sınayın.
4. Kalanı hipotez olarak yazın.

## Bulgu 1: taş çizimi

![Sınıf sonuçları](images/phase_8_3_classes.png)

C'nin en zayıf sınıfı **siyah şahtır**: 15 taştan 1'i doğru (%6,7). Beyaz at %53, beyaz kale ve şah %60. Önizlemelerde beyaz şah %17, beyaz at %49. Galeride haçlı ve iki loblu gövdeyle çizilmiş şahlar sık sık piyon, vezir veya kale sanılıyor. Eğitimdeki beş stil şahı böyle çizmiyor. Bu açıklama görsel incelemeye dayanır, ayrı bir deneyle sınanmadı.

| Taş çizimi (tahta sayısı) | A | B | C |
|---|---:|---:|---:|
| s01 (5) | %36 | %50 | %84 |
| s02 (3) | %19 | %17 | %74 |
| s03 (2) | %69 | %70 | %94 |
| s04 (1) | %69 | %66 | %84 |
| s05 (2) | %64 | %58 | %59 |
| s07 (2) | %52 | %67 | %61 |

s05'in iki tahtasından biri taş dokulu temadadır, o yüzden iki etki karışıktır (temiz temada C %84).

## Bulgu 2: tür mü, renk mi?

C renkte %95, türde %78 doğru. A renkte %69. A'nın en sık hatası beyaz piyonu siyah piyon sanmak (80 kare). Yani A'da renk, C'de biçim sorundur.

## Bulgu 3: hayalet taş

C, taş dokulu temada boş kareleri at sanıyor. 36 farklı zemin önizlemesinin 4'ünde en az bir hayalet taş var: şeritli (06), parıltılı (09), taş (10) ve paslı (23). İlk ikisi üç modelde de hata veriyor. Bu nedenle sorun yalnızca C'ye özgü değildir.

## Bulgu 4: güven

| Referans kutu | A | B | C |
|---|---:|---:|---:|
| Doğruda ortalama güven | 0,959 | 0,956 | 0,916 |
| Yanlışta ortalama güven | 0,815 | 0,822 | 0,658 |
| Dolu kare ECE | 0,393 | 0,356 | 0,079 |
| ≥ 0,90 güvenle hata | 111 | 115 | 38 |
| Bunların boş karede olanı | 0 | 0 | 30 |

C'nin dolu kare ECE'si 8.2'deki 0,045'ten 0,079'a çıktı. Yüksek güvenli 38 hatasının 30'u hayalet taştır. Yalnızca güvene bakan bir eşik bu temada çalışmaz.

## Sık yapılan hatalar

- Stil ve temayı ayrı ayrı okuyup birlikte değiştiklerini unutmak.
- Bir galeriye bakıp nedeni kanıtlanmış saymak.
- İki tahtalık bir stili beş tahtalık bir stille aynı kesinlikte sıralamak.

## Kendinizi sınayın

1. s05 neden "en kötü taş çizimi" diye sunulamaz?
2. Hayalet taşın taşlardan bağımsız olduğunu hangi iki ölçüm gösterir?

<details><summary>Yanıtlar</summary>

1. İki tahtasından biri `b10` temasındadır, stil ve tema etkisi karışır. 2. Kontrol tahtaları ve boş zemin önizlemesi 10.
</details>

[Faz 8.3 raporu](faz_8_3_raporu.md) · [Sonraki ders](81_ozellesmis_model.md)
