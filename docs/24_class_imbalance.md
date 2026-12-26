# 24 · Sınıf dengesizliği

Başlangıç tahtasında 32 boş kare, 16 piyon ve yalnızca iki şah bulunur. Her kareyi olduğu gibi almak, nesnelerin doğal sıklığını korur. Ancak her sınıfı eşit derecede iyi tanıması beklenen bir sistemde seyrek sınıflar az örnekle temsil edilebilir.

## Yüksek doğruluk nereden geliyor?

Pilotun 113 test tahtasını kota uygulamadan saydığımızda 7.232 karenin 4.589'u boştur. Her hücreye sürekli “boş” diyen varsayımsal bir kuralın doğruluğu 4.589 / 7.232 ≈ %63,45 olur. Kural tek bir taşı bile doğru tanıyamaz.

Her sınıfın duyarlılığı, o sınıfta doğru bulunanların gerçek örnek sayısına oranıdır. On üç sınıfın tamamının bulunduğu bu örnekte kuralın boş kare duyarlılığı 1, diğerlerinin duyarlılığı 0'dır. Sınıflara eşit ağırlık veren ortalama duyarlılık 1 / 13 ≈ %7,69 çıkar. İki ölçüm arasındaki fark sınıf dağılımının etkisini gösterir.

## Kota neyi değiştirir?

Kota her sınıfa kaç benzersiz görüntü ayıracağımızı belirler. Üretici bir tahtadan sınıf başına en çok bir örnek alır. Yinelenen görüntüleri ve dolmuş kotalara gelen adayları eler. Yeterince farklı örnek bulunamazsa açık kalan miktarı `shortfall` alanında bildirir.

Dengeli pilot sınıflar arası karşılaştırmaya uygundur. Tam tahtadaki kullanım deneyimi için ayrıca `dataset evaluate-boards` komutuyla tüm kareler sayılır. Bu komut günümüzde yalnızca konum bulma ve geometriyi değerlendirir. Gelecekte sınıf başına duyarlılık ve tüm 64 karesi doğru tanınan tahtaların oranı birlikte izlenebilir.

**Alıştırma.** Her karede doğruluk %99 olsaydı ve hataların bağımsız olduğunu varsaysaydık, hatasız tahta olasılığı 0,99⁶⁴ ≈ %52,56 olurdu. Bir piksel kayması birden çok kareyi etkileyebildiğinden gerçek uygulamada bağımsızlık varsayımını sınamak gerekir.

[Sonraki ders · Veri sızıntısı](25_data_leakage.md)
