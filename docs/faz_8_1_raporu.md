# Faz 8.1 · Bağımsız test raporu

26 Aralık 2026 · Çalışma `phase7_20261226_131019_5491ee` · Model: Deney C (STANDARD), epoch 28

**Sonuç.** Model, ayrılmış 975 sentetik test karesinin tamamını doğru bildi. Bu, modelin **bildiği tema ve taş stillerindeki yeni tahtalarda** çalıştığını gösterir. Yeni taş çizimleri (8.2) ve gerçek görüntüler (8.3) hakkında bilgi vermez.

## Yöntem

1. Model, Faz 7'deki kurala göre test açılmadan önce seçilmişti.
2. Komut sentetik bir deneme kümesinde sınandı. Ölçüm planı (`protocol.json`) test verisi okunmadan önce yazıldı.
3. Checkpoint'in ağırlık özeti, seçilen modelin özetiyle karşılaştırıldı.
4. Test bölümü bir kez ölçüldü. Yalnızca C ölçüldü, A ve B ölçülmedi.
5. Sonuçtan sonra model veya ayar değiştirilmedi.

## Sonuçlar

| Ölçüt | Doğrulama | Test |
|---|---:|---:|
| Doğruluk | %100,00 | %100,00 |
| Makro F1 | 1,00000 | 1,00000 |
| Kayıp | 0,000159 | 0,000169 |
| Hatalı kare | 0 / 975 | 0 / 975 |

- 13 sınıfın hepsinde precision, recall ve F1 1,000'dir (sınıf başına 75 kare).
- Beyaz taş, siyah taş, boş kare, 10 tema ve 5 taş stili gruplarının hiçbirinde hata yoktur.
- En düşük birinci sınıf olasılığı 0,9979'dur (siyah piyon, ikinci sıradaki sınıf siyah şah).
- Hata olmadığı için hata galerisi üretilmedi.

## Belirsizlik

%95 Wilson aralığı %99,61 ile %100 arasındadır. Bu hesap kareleri bağımsız sayar. 975 kare yalnızca 109 tahtadan geldiği için gerçek belirsizlik daha büyüktür.

## Neden tek başına yeterli değil?

- Test kareleri eğitimle aynı üretim planından gelir ve aynı 10 tema ile 5 taş stilini kullanır.
- Faz 4 ve 5 denetimleri bölümler arasında birebir kopya bulmadı, ama birbirine çok benzeyen 148 çift kaydetti.
- Kareler kusursuz hizalıdır. Tahta bulma hatası, hamle vurgusu, sıkıştırma ve fare imleci yoktur.

Test sonucunun doğrulamayla aynı çıkması, model seçiminin sonucu belirgin biçimde şişirmediğini destekler. Testin zorluğunu artırmaz.

## Yeniden kullanım

Bu 975 kare artık görülmüştür. Sonuca bakılarak geliştirilen bir model için bağımsız test sayılamaz. Komut aynı çalışmada ikinci ölçümü yapmaz, kayıtlı sonucu gösterir.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m chessvision train --final-test C --run phase7_20261226_131019_5491ee
```

Kayıtlar çalışma klasöründeki `final_test` altındadır: `protocol.json`, `result.json`, `test_predictions.csv`, `report.md`, `plots`.

## Testler

290 test geçti, fiziksel ekran testi atlandı. Kapsam %97,90. Ruff ve `pip check` temiz.
