# 50 · Geri yayılım (backpropagation)

**Geri yayılım**, kaybın her ağırlığa göre kısmi türevini zincir kuralıyla sondan başa doğru hesaplar. "Bu ağırlığı azıcık artırırsam kayıp ne kadar değişir?" sorusunu 1.176.557 ağırlık için tek geri geçişte yanıtlar.

## Zincir kuralı

`L = f(a)`, `a = g(z)`, `z = wx + b` ise

`∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w`

## Elle bir nöron

x = 2, w = 0,5, b = 0,1, hedef 2, `L = (a − 2)²`:

**İleri:** z = 1,1 → a = ReLU(1,1) = 1,1 → L = 0,81

**Geri:**

1. ∂L/∂a = 2(1,1 − 2) = −1,8
2. ∂a/∂z = 1 (z > 0)
3. ∂z/∂w = x = 2, ∂z/∂b = 1
4. ∂L/∂w = −1,8 · 1 · 2 = **−3,6**, ∂L/∂b = **−1,8**

**Güncelleme** (η = 0,1): w = 0,86, b = 0,28. Yeni z = 2,0 ve L = 0. Negatif gradyan "artır" demektir.

```python
import torch

w = torch.tensor(0.5, requires_grad=True)
b = torch.tensor(0.1, requires_grad=True)
loss = (torch.relu(w * 2 + b) - 2) ** 2
loss.backward()
print(w.grad, b.grad)  # -3.6  -1.8
```

## Neden sondan başa?

Çok sayıda ağırlık ve **tek** kayıp vardır. Baştan sona türev almak her ağırlık için ayrı geçiş ister. Sondan başa gidildiğinde `∂L/∂a` bir kez hesaplanır, önceki katmanların hepsi onu kullanır. Bunun için ileri geçişteki ara değerler saklanır. Eğitimin tahminden çok daha fazla VRAM kullanmasının ana nedeni budur.

Matris katmanında `z = Wx` için `∂L/∂W = (∂L/∂z) xᵀ`. Evrişimde aynı kernel birçok konumda kullanıldığı için bütün konumların katkıları toplanır.

## PyTorch'ta beş adım

```python
optimizer.zero_grad()  # eski gradyanı sil
loss = criterion(model(x), y)  # ileri geçiş, grafik kurulur
loss.backward()  # .grad alanları dolar
optimizer.step()  # ağırlıklar değişir
```

Beşinci adım denetimdir. `python -m chessvision model gradient-check` her parametrede gradyanın var, sonlu ve sıfırdan farklı olduğunu, adım sonrası ağırlıkların değiştiğini ve başlangıç kopyasının bozulmadığını sınar.

![Katmanlara göre gradyan normu](images/cnn_gradient_norms.png)

## Sönen ve patlayan gradyan

Zincirdeki çarpanlar hep 1'den küçükse gradyan söner, büyükse patlar. ReLU, Kaiming başlatması ve BatchNorm bu riski azaltır.

## Sık yapılan hatalar

- `zero_grad` unutmak. PyTorch gradyanları **toplar**.
- Kaybı `float` yapıp biriktirmek yerine tensör olarak saklamak. Grafik bellekte kalır.
- Geri yayılımı öğrenme sanmak. O yalnızca türevi verir, güncellemeyi optimize edici yapar.

## Kendinizi sınayın

1. Örnekte w = −1 olsaydı ∂L/∂w ne olurdu?
2. `backward()` iki kez, `zero_grad` olmadan çalışırsa (grafik yeniden kurularak) ne olur?

<details><summary>Yanıtlar</summary>

1. z = −1,9, ReLU türevi 0, gradyan 0. 2. İki gradyan toplanır, etkin adım büyür.
</details>

[Gradient descent](51_gradient_descent.md)
