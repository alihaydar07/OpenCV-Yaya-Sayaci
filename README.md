# OpenCV Yaya Sayacı

Bir cadde videosunda yürüyen insanları **HOG (Histogram of Oriented Gradients) + SVM** ile tespit eden, her kişiye bir ID verip takip eden ve ekrandaki kırmızı çizgiyi geçen kişileri sayan bir OpenCV projesi.

![Programın örnek video üzerindeki sonucu](onizleme.gif)

Yukarıda örnek sonuç videosunun tamamı 2 kat hızlı oynar. **[Orijinal videoyu indir](https://github.com/alihaydar07/OpenCV-Yaya-Sayaci/raw/main/ornek_sonuc.mp4)** (80 saniye, 3 MB)

## Projenin amacı

Bir yerden kaç kişinin geçtiğini elle saymak yorucudur ve hataya açıktır. Bu projenin amacı, bu işi kameradan veya bir videodan otomatik olarak yapmaktır.

Proje aynı zamanda görüntü işlemenin temel adımlarını tek bir uygulamada bir araya getirir: görüntüde insanı **bulma**, bulunan kişiyi kareler boyunca **takip etme** ve belirli bir çizgiyi geçenleri **sayma**.

## Ne işe yarar?

Bu tür bir sayaç şu alanlarda kullanılabilir:

- **Mağaza ve AVM:** Girişten geçen kişi sayısını ve yoğun saatleri görmek
- **Şehir planlama:** Bir kaldırım veya yaya geçidinin ne kadar kullanıldığını ölçmek
- **Etkinlik ve kampüs:** Bir kapıdan hangi yönde kaç kişinin geçtiğini izlemek

Program kişilerin kim olduğunu tanımaz, yüz tanıma yapmaz. Yalnızca görüntüde insan olup olmadığına bakar ve her kişiye geçici bir numara verir.

## Neden HOG?

- OpenCV'nin içinde hazır eğitilmiş olarak gelir. Ayrıca model eğitmek veya büyük bir model dosyası indirmek gerekmez.
- Ekran kartı gerektirmez, normal bir bilgisayarın işlemcisinde çalışır.
- Çalışma mantığı açıktır: insan şeklini kenarların yönlerinden tanır. Bu yüzden görüntü işlemeyi öğrenmek için uygundur.

## Örnek sonuç

Program, OpenCV'nin örnek videosu `vtest.avi` üzerinde varsayılan ayarlarla çalıştırıldığında şu sonucu verir:

| Toplam geçen | Sağa | Sola |
|---|---|---|
| 18 | 9 | 9 |

Bu sayı programın kendi sayımıdır, elle yapılmış bir sayımla karşılaştırılmamıştır.

Ekranda görülenler:

- **Kırmızı çizgi:** Sayımın yapıldığı sanal çizgi
- **Renkli kutu ve ID:** Bulunan kişi ve ona verilen numara
- **Renkli iz:** Kişinin izlediği yol
- **Sol üstteki panel:** Toplam geçen, yönlere göre sayı, o an ekranda bulunan kişi ve işleme hızı (FPS)

## Dosyalar

| Dosya | İçeriği |
|---|---|
| `yaya_sayaci.py` | Programın tamamı |
| `ornek_sonuc.mp4` | Programın örnek video üzerindeki çıktısı |
| `requirements.txt` | Gerekli kütüphaneler |

## Kurulum

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python yaya_sayaci.py --video cadde.mp4                  # video dosyası
python yaya_sayaci.py --video 0                          # webcam
python yaya_sayaci.py --video cadde.mp4 --kaydet sonuc.mp4
python yaya_sayaci.py --video cadde.mp4 --cizgi yatay --cizgi-konum 0.6
```

Çalışırken **q / ESC** ile çıkılır, **p** ile duraklatılır.

| Parametre | Açıklama | Varsayılan |
|---|---|---|
| `--video` | Video yolu ya da webcam için `0` | `0` |
| `--kaydet` | Sonuç videosunun kaydedileceği dosya | yok |
| `--genislik` | İşleme genişliği. Büyütünce küçük/uzaktaki insanlar da bulunur ama program yavaşlar | `640` |
| `--cizgi` | Sayım çizgisinin yönü: `dikey` veya `yatay` | `dikey` |
| `--cizgi-konum` | Çizginin yeri (0–1 arası oran) | `0.5` |
| `--gosterme` | Pencere açmadan çalışır (sadece kaydeder) | — |

Test videosu: OpenCV'nin kendi örnek videosu `vtest.avi`
(https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi)

## Nasıl çalışıyor?

1. **Tespit (HOG):** Her karede `cv2.HOGDescriptor` ile hazır eğitilmiş insan dedektörü çalışır. Görüntü 64×128 piksellik pencerelerle taranır, her pencerede kenar yönlerinin histogramı çıkarılır ve SVM "insan / değil" kararı verir.
2. **Temizleme (NMS):** Aynı kişi için çıkan üst üste kutular Non-Maximum Suppression ile teke indirilir. Kare yüksekliğinin %60'ından büyük kutular yanlış alarm sayılıp atılır.
3. **Takip:** Her kutunun merkez noktası bir önceki karedeki en yakın merkezle eşleştirilir. Böylece kişi her karede aynı ID'yi korur. 15 kare boyunca görülmeyen kişi silinir.
4. **Sayım:** Bir kişinin merkez noktası çizginin bir tarafından öbür tarafına geçtiğinde, yönüne göre (sağa/sola ya da aşağı/yukarı) sayaç bir artar. Her kişi her yönde yalnızca bir kez sayılır.

### Kodun bölümleri

| Bölüm | Görevi |
|---|---|
| `yayalari_bul()` | Karedeki insanları bulur, tekrar eden kutuları temizler |
| `MerkezTakipci` | Kişilere ID verir ve kareler arasında takip eder |
| `CizgiSayaci` | Çizgiyi geçenleri yönüne göre sayar |
| `ciz()` | Kutuları, izleri, çizgiyi ve bilgi panelini çizer |
| `main()` | Videoyu okur ve adımları her kare için sırayla çalıştırır |

## Bilinen sınırlamalar

- HOG, ayakta ve dik duran insanları iyi bulur. Uzaktaki küçük insanları (yaklaşık 100 pikselden kısa), oturanları ve kalabalıkta birbirini kapatanları kaçırabilir.
- Normal bir bilgisayarda 640 piksel genişlikte saniyede 5–10 kare işler, yani gerçek zamanlıya yakın ama tam değil.
- İki kişi yan yana yürüyüp kesiştiğinde ID'ler karışabilir. Takip koptuğunda aynı kişiye yeni bir ID verilebilir, bu yüzden sayım kesin değil, yaklaşıktır.
- Daha iyi sonuç için bir sonraki adım, DNN tabanlı bir dedektöre (SSD / YOLO) geçmektir.
