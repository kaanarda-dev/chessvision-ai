# 46 · Dropout

**Dropout** eğitimde bazı değerleri rastgele sıfırlar. Ağ tek bir özelliğe aşırı güvenemez, bilgiyi birden çok özelliğe yayması teşvik edilir. Aşırı öğrenmeyi azaltmayı hedefleyen bir düzenlileştirme yöntemidir.

## Formül

`y = x · m / (1 − p)`,  m her eleman için p olasılıkla 0, aksi halde 1

1 − p'ye bölmek beklenen değeri korur: `E[y] = x · (1 − p)/(1 − p) = x`. Bu sayede değerlendirmede ek ölçekleme gerekmez.

## Adım adım

x = [2, 4, 6, 8], p = 0,25, rastgele maske m = [1, 0, 1, 1]:

- Maske sonrası: [2, 0, 6, 8]
- 0,75'e bölünce: [2,667; 0; 8; 10,667]

Değerlendirmede: [2, 4, 6, 8], değişiklik yok.

```python
import torch

drop = torch.nn.Dropout(0.25)
x = torch.ones(10_000)
print(drop(x).mean())  # yaklaşık 1
drop.eval()
print(torch.equal(drop(x), x))  # True
```

## Projedeki yeri

`Dropout(0.25)` yalnızca 256 özellikle son katman arasındadır. Eğitimde ortalama 64 özellik kapanır. Evrişim bloklarında dropout yoktur, orada BatchNorm bulunur.

Küçük deneyde train doğruluğunun eval doğruluğundan farklı görünmesinin bir nedeni dropout, diğeri BatchNorm'dur. İki eğriyi bu nedenle ayrı kaydediyoruz.

## Sık yapılan hatalar

- Eğitim kaybını doğrulama kaybıyla dropout farkını hesaba katmadan karşılaştırmak. Doğrulama kaybının daha düşük çıkması tek başına hata değildir.
- Tahminde train modunda kalmak. Aynı kare her seferinde farklı sonuç verir.
- p değerini tutma olasılığı sanmak. PyTorch'ta p **sıfırlama** olasılığıdır.

## Kendinizi sınayın

1. p = 0,5 ise tutulan değerler kaçla çarpılır?
2. Dropout az veride neden daha çok işe yarayabilir?

<details><summary>Yanıtlar</summary>

1. 2. 2. Az veride ezberleme riski yüksektir, rastgele kapatma ezberi zorlaştırır. Yararı yine de ölçülmelidir.
</details>

[Tam bağlı katman](47_fully_connected.md)
