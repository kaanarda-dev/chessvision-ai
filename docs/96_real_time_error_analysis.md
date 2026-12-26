# 96. Canlı tanımada hata analizi

**Amaç:** Doğru karelerde hatasız bir ağın neden canlıda yine de yanılabildiğini anlamak.

## Hareket eden taş neden hata üretir?

Eğitim karelerinde taş hep yerindedir. Sürüklenen taş iki kareye bölünür, başka taşın üstüne biner. Ağın "bilmiyorum" sınıfı yoktur, on üç sınıftan birini seçmek zorundadır.

$$ p_k = \frac{e^{z_k}}{\sum_j e^{z_j}} $$

Softmax yalnızca sınıfları birbirine göre tartar. Girdi hiçbirine benzemese de biri 1'e yakın çıkabilir. Bu yüzden düşük skor aramak tek başına yetmez. Skor ve kenar denetimi birlikteyken bile sürükleme dizisinde 8 karelik yanlış onay oluştu, yer denetimi eklenince 0'a indi.

## Üç bağımsız şüphe

| Denetim | Soru | Dayanağı |
|---|---|---|
| Skor | En büyük Softmax 0,90'ın altında mı? | Ağ |
| Kenar | Bir kenarın %10'undan fazlası zeminden farklı mı? | Temada duran taş kenara değmez |
| Yer | Taşın dış hattı, bilinen yerleşimle 0,78'den az mı örtüşüyor? | Eğitim karelerindeki dış hatlar |

Yer denetimi kesişim / birleşim oranıdır:

$$ IoU = \frac{|A\cap B|}{|A\cup B|} $$

Yerinde duran taşlarda en düşük değer 0,835, 0,08 kare kaymış taşlarda en yüksek değer 0,786 çıktı. Eşik bu aralığın hemen altına kondu. Bütün taşlar birlikte kaymışsa neden taş değil kutudur, ortak kayma önce çıkarılır.

**Uyarı.** Eşikler aynı tür çizilmiş görüntülere bakılarak seçildi ve yine onlarla ölçüldü. Sonuç bağımsız doğrulama değildir.

## Hangi koşulda ne oldu?

580 çizilmiş görüntüde tahta her zaman bulundu, kutu hatası 0 pikseldi. Boyut (400–900 piksel), büyütme yöntemi, vurgu, kırmızı şah karesi, eksik taş ve hamle noktaları CNN'de hata üretmedi. Şablon eşleştirme de doğru sınıfı seçti ama kırmızı karelerin 28 / 33'ünde kararsız kaldı.

198 sürükleme görüntüsünün hepsinde CNN en az bir uyarı aldı. Şablonla 4'ü uyarısız geçti.

## Satranç kuralı neden düzeltmiyor?

İki beyaz şah görülürse ekranda not çıkar, tahmin değişmez. Sessiz düzeltme gerçek hatayı gizler ve elle kurulmuş geçerli konumları bozar. Kurallarla konum çözme Faz 10'un işidir.

## Kendinizi sınayın

1. "Only one square changed" notu neden yararlıdır?
2. Yeni bir temada hangi denetim ilk bozulur?

<details><summary>Yanıtlar</summary>

1. Her hamle en az iki kareyi değiştirir. Tek kare değiştiyse taş görüntü dışında tutuluyor olabilir. 2. Yer denetimi, çünkü bilinen dış hatlara dayanır. CNN'in başarısı da garanti değildir.
</details>

[Önceki ders](95_board_state_management.md) · [Sonraki ders](97_tahta_gosterimi_ve_koordinatlar.md) · [Faz 9 raporu](faz_9_raporu.md)
