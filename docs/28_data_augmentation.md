# 28 · Veri artırma

Bir satranç arayüzünde atın şekli aynı kalırken pencere boyutu, tahta vurgusu ve görüntü keskinliği değişebilir. **Veri artırma**, etiketini koruyarak bir örneğin başka görünümlerini üretir. Bir beyaz atın biraz kaymış görüntüsü hâlâ 2 numaralı sınıftadır. Taşın başını kesen veya rengini tersine çeviren işlem ise etiketi tartışmalı hâle getirir.

ChessVision bir görüntüyü yükler, RAM'de dönüştürür ve ardından standartlaştırır. Orijinal PNG'ye yeni pikseller yazılmaz. Aynı 4.550 eğitim örneği iki görünüm ve beş profil ile 4.550 × 2 × 5 = 45.500 kez değerlendirildi. Bu sayı bağımsız kaynak oyunu sayısını artırmaz.

## Gerçek pilot örneği

Aşağıdaki metin görselinde pilotun eğitim bölümündeki a3 beyaz atı görülüyor. Her karakter 4 × 4 pikselin ortalama parlaklık aralığını temsil eder. Solda özgün kare, sağda STRONG profilinin 0. görünümü vardır. Açık alanlar daha yoğun karakterlerle gösterilir.

```text
Özgün               STRONG
----:::::::.....    ------::::::::::
---::::::::...::    -----:::::::::::
-:::::::::::::::    -----::--:::::::
::::::+%=:::::::    ------*%+:::::::
:::::#@%*-::::::    --::-#%%*+::::::
::::##%@##+:::::    :::-%%%@%##:::::
:::#@@@%@#%:::::    :::*%@@#@#%:::::
:::-%@%#@#@:::::    :::-#%%*@%#-::::
:::::+=@@#@:::::    :::::=+%@%%=::::
::::-**%@%@=::::    ::-:-**#%%%+::::
::::+#####+:::::    ::::+*#%##*:::::
:::-@@@@@@@-::::    :::-%@@@@@%=::::
::::-=-----:::::    ::::-------:::::
::::::::::::::::    ::::::::::::-:-:
::::::::::::::::    ::::::::::::---:
::::::::::::::::    :::::::::::---::
```

Tam renkli karşılaştırma için yerel `gallery/white_knight.png` dosyasının ilk satırına bakın. Aynı örnekte ölçülen gri düzey ortalaması ve standart sapması aşağıdadır.

| Görünüm | Ortalama | Standart sapma |
|---|---:|---:|
| Özgün | 95,99 | 70,60 |
| LIGHT | 93,81 | 69,71 |
| STANDARD | 95,91 | 72,01 |
| STRONG | 102,25 | 60,14 |
| LOCALIZATION | 98,83 | 69,35 |
| DEGRADATION | 95,97 | 70,63 |

Galeride değişimi görünür kılmak için en fazla sekiz görünüm denenir. Deney sonuçlarında değişmeden kalanlar da sayılır. Bir CNN'in bu veriden yararlanıp yararlanmadığını ölçmek için aynı koşullarda artırma açık ve kapalı eğitimler karşılaştırılmalıdır.

[Geometrik dönüşümler](29_geometrik_donusumler.md)
