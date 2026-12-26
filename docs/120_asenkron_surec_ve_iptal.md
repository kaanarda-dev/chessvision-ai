# 120. Ayrı süreç, iş parçacığı ve iptal

**Amaç:** Eski konumun yanıtının yeni konumda görünmesini imkânsız kılmak.

## Üç iş parçacığı, iki süreç

```text
ChessVision süreci                                 │  Stockfish süreci
                                                   │
pencere ──request()──► [tek yuva] ──► motor işçisi │──stdin──► arama
   ▲                                      │        │
   └────── Status (değişmez nesne) ◄──────┘◄───────│──stdout── info
                       gözcü: süre, işlemci, bellek│
```

Motor ayrı süreçtir. Çökerse pencere yaşar. `request()` hiçbir zaman beklemez.

## Neden kuyruk yok?

Oyunda hızla 20 hamle geri giderseniz 20 istek doğar. Kuyruk olsaydı 20 saniye boyunca eski konumlar hesaplanırdı. **Tek yuva** kullanılır: yeni istek bekleyeni siler, çalışanı durdurur. Aradaki konumlar motora hiç gitmez.

## Yarış durumu

```text
t0  A konumu aranıyor
t1  kullanıcı B'ye geçer, stop gönderilir
t2  motor A için son satırlarını yazar      ← tehlike
t3  B aranmaya başlar
```

Dört önlem vardır:

1. Her isteğin **numarası** vardır. Yayımlama, kilit altında "bu hâlâ istenen istek mi?" diye sorar.
2. `python-chess`, eski aramanın `bestmove` satırını beklemeden yeni aramayı başlatmaz.
3. Pencere çizerken sonucun konumunu, gösterdiği konumla bir kez daha karşılaştırır.
4. Arama başlarken iptal edildiyse (istek alındı, süreç henüz başlamadı) başlar başlamaz durdurulur.

Üçüncü önlem fazla görünebilir. Ama ilk ikisini bozan bir hata olursa kullanıcı yanlış hamle değil, boş panel görür.

## Yanıt vermeyen motor

`stop` sonrası 3 saniye içinde bitmeyen veya süresini aşan aramayı **gözcü** iş parçacığı süreci kapatarak bitirir. İşçi yeniden başlatır ve son isteği yineler. Bir dakikada en çok üç kez, yoksa bozuk bir motor sonsuz döngüye girerdi. Sonra `ERROR` olur ve `9` beklenir.

## Durumlar

`NOT_INSTALLED`, `INITIALIZING`, `READY`, `WAITING_FOR_POSITION`, `ANALYZING`, `COMPLETED`, `CANCELLED`, `PAUSED`, `ERROR`, `RESTARTING`, `STOPPED`. Bunlar görüntünün ve takibin durumlarından ayrıdır. Motor hatası oyunu bozmaz, kaybolan tahta motoru kapatmaz.

Testler gerçek Stockfish yerine [sahte bir UCI motoru](../tests/fake_uci.py) kullanır. O motor istenince susar, çöker veya `stop` komutunu duymazdan gelir. Gerçek motora bunları yaptıramazdık.

## Kendinizi sınayın

1. `request()` motorun durmasını bekleseydi ne hissederdiniz?
2. Numara yerine yalnızca FEN karşılaştırılsa hangi durum kaçar?

<details><summary>Yanıtlar</summary>

1. Her hamlede pencere takılırdı. 2. Aynı konum farklı ayarla yeniden istenirse eski, sığ sonuç yenisi sanılırdı.
</details>

[Önceki ders](119_ana_yol_ve_multipv.md) · [Sonraki ders](121_analiz_onbellegi.md)
