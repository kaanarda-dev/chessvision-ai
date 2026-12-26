# 36 · Aşırı öğrenme ve genelleme

**Aşırı öğrenme**, bir modelin eğitim kümesine özgü ayrıntılara çok iyi uyarken yeni örneklerde aynı başarıyı sürdürememesidir. **Genelleme**, öğrenilen ilişkilerin daha önce görülmemiş örneklerde işe yaramasıdır.

Örneğin bir CNN, atın boyun çizgisi yerine belirli bir temanın zeminini ipucu olarak kullanabilir. Aynı stildeki taşlar farklı kaynak oyunlarında bulunsa bile bu kestirme yol çalışabilir. Bu yüzden kaynak yalıtımına ek olarak görülmemiş bir stil üzerinde ayrı ölçüm yararlıdır.

## Artırma neden denenir?

Bir sınıfa ait görüntülerin renk ve konumunu kontrollü biçimde değiştirmek, eğitim sırasında modelin aynı etikete giden farklı örneklerle karşılaşmasını sağlar. Aşırı bulanıklık filin çizgisini kaybettirebilir. Böyle bir dönüşüm öğrenilmesi gereken ayrımı zayıflatabilir. Hangi ayarın işe yaradığını bir eğitim deneyi göstermelidir.

## Adil bir karşılaştırma tasarlamak

1. Aynı veri sürümü ve kaynak bölümleriyle NONE profili için bir başlangıç deneyi tanımlayın.
2. Aynı model, başlangıç ağırlıkları, optimizasyon ayarları ve eğitim süresiyle LIGHT ve STANDARD profillerini deneyin.
3. Birden çok tohumla doğrulama kaybını, sınıf başına duyarlılığı ve makro F1 değerini karşılaştırın.
4. Seçim tamamlanınca sabit test kümesinde son ölçümü yapın. Test sonucunu yeniden ayar seçmek için kullanmayın.
5. Gerçek görüntü ve görülmemiş stil sonuçlarını ayrı raporlayın. Daha önce eğitimde görülmüş bir stil, aynı model için görülmemiş sayılamaz.

Faz 5'teki %0,11 STANDARD geri dönüş oranı yazılımın bazı görünümleri güvenli biçimde özgün görüntüyle değiştirdiğini gösterir. Bu sayı sınıflandırma hata oranı değildir. Henüz bir model eğitilmedi.

[Kullanım kılavuzu ve dersler](../README.tr.md)
