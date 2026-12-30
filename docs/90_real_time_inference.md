# 90. Gerçek zamanlı çıkarım

**Amaç:** Eğitilmiş bir ağı, sürekli değişen bir ekranda işe yarayan bir okuyucuya dönüştürmek.

## Eğitim ile çıkarımın farkı

| | Eğitim | Çıkarım |
|---|---|---|
| Ağırlıklar | Her adımda değişir | Sabittir, dosyaya yazılmaz |
| BatchNorm | Grubun istatistiği | Birikmiş istatistik (`model.eval()`) |
| Dropout | Açık | Kapalı |
| Türev kaydı | Gerekir | Gerekmez (`torch.inference_mode()`) |
| Girdi | Karışık ve artırılmış örnekler | Tek tahtanın 64 karesi, artırmasız |
| Ölçüt | Kayıp, makro F1 | Doğruluk ve **gecikme** |

`model.eval()` unutulursa 64 karenin biri diğerinin sonucunu değiştirir, çünkü BatchNorm o anki grubun ortalamasını kullanır.

## Bu projedeki akış

```text
yakalama ► tahta kutusu ► 64 kare ► [64,3,64,64] ► CNN ► [64,13] ► şüphe denetimi ► zamansal süzgeç ► BoardState
```

Bütün adımlar `Recognizer.process(kare)` içindedir. Pencere açmaz, ekran yakalamaz. Canlı kullanım ile kayıttan oynatma aynı kodu çalıştırdığı için sınanan şey ile kullanılan şey aynıdır.

## Model nasıl bulunuyor?

Dosya adı tahmin edilmez. `load_engine` sırasıyla deney protokolünü, dondurulmuş seçimi, dosya özetini, ağırlık parmak izini ve normalizasyonu denetler. Seçimde yazan ağ `fine_tune_seed123`, epoch 34'tür. Dosyaya tek bayt eklenirse yükleme reddedilir, bunu bir test korur.

Ağ bir kez yüklenir, beş boş grupla ısıtılır. İlk CUDA çağrısı bellek ayırma ve kitaplık açılışı yüzünden yavaştır, ısıtma bu bedeli kullanıcıdan önce öder.

## Neden 64 kare tek grupta?

64 ayrı çağrı, 64 kez veri aktarımı ve 64 kez çağrı hazırlığı demektir. Tek grupta bu bedel bir kez ödenir ve GPU kareleri paralel işler.

## Sık yapılan hatalar

- Normalizasyonu hem veri hattında hem modelden önce uygulamak. Burada tek yer `Normalizer.apply`'dır.
- Softmax değerini doğru olma olasılığı sanmak. Ayrıntı [96. derste](96_real_time_error_analysis.md).
- Her karede modeli yeniden yüklemek.

## Kendinizi sınayın

1. İnce ayarlı ağ neden Model C'nin ortalama ve standart sapmasını kullanır?
2. Pencere kodu tanıma kodunun içinde olsaydı hangi test yazılamazdı?

<details><summary>Yanıtlar</summary>

1. Bu istatistiklerle eğitildi. Başka değerler girdinin ölçeğini değiştirir. 2. Aynı kare dizisini belirli zamanlarla verip hep aynı sonucu bekleyen, ekransız çalışan test.
</details>

[Önceki ders](89_bagimsiz_test_ve_secim_yanliligi.md) · [Sonraki ders](91_temporal_smoothing.md)
