# 103. Belirsizlik ve eşitleme

**Amaç:** Program ne zaman karar vermeli, ne zaman sormalı?

## Açıklamaların önceliği

Görülen tahtayı açıklayan **en küçük hikâye** aranır:

```text
1. Aynı konum                     → bir şey olmadı
2. Tek yasal hamle                → hamle
3. Bir önceki konum               → geri alma
4. Bilinen başka tek konum        → atlama
5. Kaçan bir konum (iki hamle)
   veya eski konumdan yeni dal    → yalnızca tek açıklama varsa
6. Birden çok açıklama            → kullanıcıya sor
7. Hiç açıklama yok               → bekle, sonra DESYNCHRONIZED
```

Bilinen konum, iki kaçan hamleden önce gelir. Çünkü ilki geçmişe hiçbir şey eklemez, ikincisi görülmemiş bir hamle ekler.

## Gerçek bir belirsizlik

Beyaz piyon `a7`'de, siyah kale `b8`'de. Sonraki onaylı tahtada piyon yok, kale `a8`'de. Arada piyon terfi etti ve alındı. Peki neye terfi etti?

```text
a8=Q Rxa8+    a8=R Rxa8+    a8=B Rxa8+    a8=N Rxa8+
```

Dördü de aynı resmi üretir. Doğru yanıt resimde **yoktur**. Program birini seçseydi geçmişi uydurmuş olurdu. Listeyi gösterir, `J` ile gezilir, `ENTER` ile seçilir.

```powershell
.\.venv\Scripts\python.exe -m chessvision track inspect --demo "several explanations"
```

## Tekrarlanan konum

`Nf3 Nf6 Ng1 Ng8` sonrasında taşlar başlangıçtaki gibidir. FEN'in sayaçları farklıdır, resim aynıdır.

- Sırayla oynandıysa yasal hamle açıklaması (2. adım) kazanır ve sayaçlar doğru ilerler.
- Uzaktan atlandıysa iki aday vardır ve program sorar.
- Taşları aynı iki konum arasında atlama hiç görülmez, çünkü ekranda bir şey değişmez.

## Neden sessiz düzeltme yok?

Ağ iki beyaz şah görürse "biri vezirdir" diye düzeltmek çekicidir. O zaman hem ağın hatasını hem de kuralın yanlış tahminini gizlerdik. Program iki tahtayı yan yana, farklı kareleri işaretli gösterir.

## Kendinizi sınayın

1. Kullanıcının seçtiği hamle geçmişte nasıl işaretlenir?
2. Üç konum kaçtı, ama iki hamlelik tek bir açıklama bulundu. Doğru mudur?

<details><summary>Yanıtlar</summary>

1. `recovered`, çünkü ara konum görülmedi. 2. Garanti değildir. Ölçümde 3–6 yarım hamle atlatmayı deneyen 289 hatanın 8'inde böyle kısa ve yanlış bir açıklama kabul edildi. Bu yüzden ekranda turuncu görünür.
</details>

[Önceki ders](102_durum_makineleri_ve_zaman.md) · [Sonraki ders](104_arama_agaci_karmasikligi.md)
