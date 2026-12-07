# Bitirme Tasarımı – Prototip 1

## Meyve/Sebzelerde Bozulmanın Erken Tespiti ve Dinamik Fiyatlama Önerisi

### Projenin Amacı

Bu çalışma, meyve ve sebzelerin görsel tazelik durumlarının derin öğrenme tabanlı öznitelikler aracılığıyla değerlendirilmesini ve elde edilen sonuçların dinamik fiyatlandırma karar desteğinde kullanılmasını amaçlamaktadır.

Prototip 1 kapsamında salatalık görüntüleri üzerinde pilot çalışma gerçekleştirilmiştir.

### Önerilen Yöntem

- AgriFreshNET veri setinin incelenmesi
- Grup temelli eğitim, doğrulama ve test ayrımı
- MobileNetV3-Large modelinin eğitilmesi
- 960 ve 1280 boyutlu derin özniteliklerin çıkarılması
- Taze ve bozuk referans prototiplerinin oluşturulması
- İzdüşüm tabanlı bozulmaya yakınlık skorunun hesaplanması
- Göreli eksen uzaklığının hesaplanması
- Alternatif skor yöntemlerinin karşılaştırılması
- PCA ile öznitelik uzayının görselleştirilmesi
- Özgün görüntüler üzerinde zamansal analiz
- Deneysel fiyatlandırma karar desteği
- Masaüstü araştırma prototipinin geliştirilmesi

### Kullanılan Teknolojiler

- Python
- PyTorch
- Torchvision
- NumPy
- Pillow
- Matplotlib
- CUDA
- MobileNetV3-Large

### Deneysel Sonuçlar

| Performans ölçütü | Sonuç |
|---|---:|
| İki sınıflı CNN test doğruluğu | %100 |
| Üç sınıflı CNN test doğruluğu | %78,95 |
| Üç sınıflı model Macro F1 | 0,8024 |
| Nihai öznitelik boyutu | 960 |
| Fresh – Semi-Fresh sıralama başarısı | 0,9988 |
| Semi-Fresh – Rotten sıralama başarısı | 0,5853 |
| Fresh – Rotten sıralama başarısı | 1,0000 |
| Zamansal Spearman korelasyonu | 0,8214 |

Sonuçlar sınırlı sayıdaki görüntü ve çekim grubundan oluşan pilot çalışma kapsamında elde edilmiştir.

### Proje Klasörleri

- `kod/`: Python kaynak kodları
- `modeller/`: Eğitilmiş modeller ve referans prototipleri
- `sonuclar/`: Deneysel sonuçlar, tablolar ve grafikler
- `requirements.txt`: Geliştirme ortamındaki Python kütüphaneleri

### Araştırma Prototipi

Geliştirilen masaüstü araştırma prototipi, ürün görüntülerinin analiz edilmesini, bozulmaya yakınlık skorunun hesaplanmasını, manuel kontrol kararlarının gösterilmesini ve temsili fiyatlandırma senaryolarının değerlendirilmesini sağlamaktadır.

### Çalışmanın Sınırlılıkları

- Mevcut deneyler salatalık pilot çalışmasıyla sınırlıdır.
- Yarı taze ve bozuk sınıfların ayrımında geliştirilmesi gereken noktalar bulunmaktadır.
- Hesaplanan skor fiziksel bozulma yüzdesi veya kalan raf ömrü değildir.
- Fiyatlandırma parametreleri deneysel niteliktedir.
- Sistem gıda güvenliği veya kesin satış uygunluğu kararı vermemektedir.

### Proje Durumu

Prototip 1 geliştirilmiştir. Deneysel değerlendirme ve akademik raporlama çalışmaları devam etmektedir.

Bu depo, bitirme tasarımı çalışmasının ilk prototip sürümünü belgelemek amacıyla hazırlanmıştır.

### Veri Seti ve Kaynak

AgriFreshNET Freshness and Shelf-Life Image Dataset
Risdin, F., Salauddin, H., Tufa, T. A. ve Hossain, M. J. (2026).
Mendeley Data, V1.
DOI: https://doi.org/10.17632/42m5tb7yv9.1
Veri seti lisansi: CC BY 4.0.

Bu projede veri setinin islenmis surumu kullanilmistir.
Orijinal veri seti bu depoya dahil edilmemistir.
