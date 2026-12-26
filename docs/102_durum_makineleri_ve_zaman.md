# 102. Durum makineleri ve zaman bilgisi

**Amaç:** Görsel durum ile oyun durumunun neden ayrı tutulduğunu öğrenmek.

## İki soru, iki makine

| | Soru | Örnek durumlar |
|---|---|---|
| Görsel (Faz 9) | Şu an ekranda ne okunuyor? | STABLE, UNSTABLE, LOST |
| Eşitleme (Faz 10) | Son okuma oyuna uyuyor mu? | synchronized, checking, several explanations, no explanation |

Sekme değişince tahta kaybolur, ama oyun kaybolmaz. İki bilgi tek değişkende olsaydı her kaybolma oyunu da silerdi.

```mermaid
stateDiagram-v2
    [*] --> UNINITIALIZED
    UNINITIALIZED --> POSITION_RECOGNIZED: tahta onaylandı
    POSITION_RECOGNIZED --> TRACKING: W veya FEN
    TRACKING --> MOVE_DETECTED: tek yasal açıklama
    MOVE_DETECTED --> TRACKING: 900 ms
    TRACKING --> RECOVERING: açıklanamadı
    RECOVERING --> TRACKING: açıklama bulundu
    RECOVERING --> DESYNCHRONIZED: 800 ms geçti
    DESYNCHRONIZED --> TRACKING: bilinen konum, FEN veya Y
    TRACKING --> AMBIGUOUS: birden çok açıklama
    AMBIGUOUS --> TRACKING: kullanıcı seçti
    TRACKING --> BOARD_LOST: tahta yok
    BOARD_LOST --> TRACKING: tahta geri geldi
    TRACKING --> GAME_OVER: mat veya pat
```

`PAUSED`, `WAITING_FOR_BOARD` ve `WAITING_FOR_STABILITY` görsel durumdan gelir. Ekrandaki tek sözcük, iki makineden **hesaplanır**, ayrıca saklanmaz. Böylece çelişemezler. Kod: `Tracker.state`.

## Zaman iki yerde kullanılır

1. **Onaydan önce.** Faz 9 aynı okumayı en az 3 kare ve 150 ms ister. Takip yalnızca onaylı okumayı alır.
2. **Onaydan sonra.** Açıklanamayan bir okuma bir animasyonun ortası olabilir. `grace_ms` kadar beklenir, sonra uyarı verilir.

## Eskimiş bilgi

Her okuma kare numarası ve zaman taşır. Numarası veya zamanı geride kalan okuma atılır. Aynı tahta arka arkaya gelirse yalnızca sayaç artar. Böylece hiçbir hamle iki kez yazılmaz.

## Belirlenimci tasarım

`Tracker` saate bakmaz, zaman ona verilir. Bu yüzden test bir saniyeyi beklemeden "800 ms geçti" diyebilir ve aynı girdi hep aynı sonucu verir.

## Kendinizi sınayın

1. `BOARD_LOST` sırasında doğrulanmış FEN ne olur?
2. Bekleme süresi 0 yapılırsa ne değişir?

<details><summary>Yanıtlar</summary>

1. Değişmez. 2. Animasyon ortasında onaylanan her ara görüntü bir an için `DESYNCHRONIZED` gösterir. Oyun yine bozulmaz, yalnızca uyarı titrer.
</details>

[Önceki ders](101_hamle_tanima.md) · [Sonraki ders](103_belirsizlik_ve_esitleme.md)
