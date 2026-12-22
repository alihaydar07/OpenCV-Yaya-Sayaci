"""
HOG ile Yaya Sayacı
===================
Bu program bir cadde videosundaki (ya da webcam görüntüsündeki) yayaları
OpenCV'nin HOG + SVM insan dedektörü ile tespit eder, her kişiye bir
kimlik (ID) verip takip eder ve ekrana çizilen sanal bir çizgiyi geçen
kişileri sayar.

Kullanım örnekleri:
    python yaya_sayaci.py --video cadde.mp4
    python yaya_sayaci.py --video 0                      # webcam
    python yaya_sayaci.py --video cadde.mp4 --kaydet sonuc.mp4
    python yaya_sayaci.py --video cadde.mp4 --cizgi dikey --cizgi-konum 0.5

Çalışırken:
    q / ESC  -> çıkış
    p        -> duraklat / devam et
"""

import argparse
import time

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 1) HOG dedektörü
# ---------------------------------------------------------------------------
def hog_dedektor_olustur():
    """OpenCV'nin hazır eğitilmiş insan dedektörünü yükler."""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog


def yayalari_bul(hog, kare, guven_esigi=0.3, nms_esigi=0.4):
    """
    Karedeki yayaları bulur ve [(x, y, w, h), ...] listesi döndürür.

    detectMultiScale parametreleri:
      winStride : pencerenin kaç piksel kayarak tarandığı (küçük = daha
                  hassas ama daha yavaş)
      padding   : pencere etrafına eklenen boşluk
      scale     : görüntü piramidinin ölçek adımı (1.05 = %5 küçülterek)
    """
    kutular, agirliklar = hog.detectMultiScale(
        kare, winStride=(4, 4), padding=(8, 8), scale=1.05
    )
    if len(kutular) == 0:
        return []

    kutular = [list(map(int, k)) for k in kutular]
    agirliklar = [float(a) for a in np.array(agirliklar).flatten()]

    # Gereksiz tespitleri ayıkla: kare yüksekliğinin %60'ından büyük
    # kutular neredeyse her zaman yanlış alarmdır.
    max_yukseklik = kare.shape[0] * 0.6
    filtre = [(k, a) for k, a in zip(kutular, agirliklar)
              if k[3] <= max_yukseklik and a >= guven_esigi]
    if not filtre:
        return []
    kutular, agirliklar = map(list, zip(*filtre))

    # Non-Maximum Suppression: aynı kişiye ait üst üste binen kutuları
    # tek kutuya indirir.
    secilenler = cv2.dnn.NMSBoxes(kutular, agirliklar, guven_esigi, nms_esigi)
    return [tuple(kutular[i]) for i in np.array(secilenler).flatten()]


# ---------------------------------------------------------------------------
# 2) Basit merkez (centroid) takipçisi
# ---------------------------------------------------------------------------
class MerkezTakipci:
    """
    Her karede bulunan kutuların merkez noktalarını bir önceki karedeki
    kişilerle eşleştirir. En yakın merkez = aynı kişi varsayımı.
    """

    def __init__(self, max_kayip=15, max_mesafe=80):
        self.sonraki_id = 0
        self.kisiler = {}        # id -> (cx, cy)
        self.kutular = {}        # id -> (x, y, w, h)
        self.kayip = {}          # id -> kaç karedir görülmedi
        self.gecmis = {}         # id -> merkez noktalarının listesi
        self.max_kayip = max_kayip
        self.max_mesafe = max_mesafe

    def _ekle(self, merkez, kutu):
        self.kisiler[self.sonraki_id] = merkez
        self.kutular[self.sonraki_id] = kutu
        self.kayip[self.sonraki_id] = 0
        self.gecmis[self.sonraki_id] = [merkez]
        self.sonraki_id += 1

    def _sil(self, kid):
        for sozluk in (self.kisiler, self.kutular, self.kayip, self.gecmis):
            sozluk.pop(kid, None)

    def guncelle(self, kutular):
        # Hiç tespit yoksa: herkesin kayıp sayacını artır
        if len(kutular) == 0:
            for kid in list(self.kayip):
                self.kayip[kid] += 1
                if self.kayip[kid] > self.max_kayip:
                    self._sil(kid)
            return self.kisiler

        yeni_merkezler = [(x + w // 2, y + h // 2) for (x, y, w, h) in kutular]

        # İlk kişiler
        if len(self.kisiler) == 0:
            for m, k in zip(yeni_merkezler, kutular):
                self._ekle(m, k)
            return self.kisiler

        idler = list(self.kisiler.keys())
        eski = np.array(list(self.kisiler.values()))
        yeni = np.array(yeni_merkezler)

        # Eski ve yeni merkezler arasındaki tüm mesafeler
        mesafe = np.linalg.norm(eski[:, None, :] - yeni[None, :, :], axis=2)

        # En küçük mesafeden başlayarak eşleştir
        satirlar = mesafe.min(axis=1).argsort()
        sutunlar = mesafe.argmin(axis=1)[satirlar]

        kullanilan_satir, kullanilan_sutun = set(), set()
        for s, c in zip(satirlar, sutunlar):
            if s in kullanilan_satir or c in kullanilan_sutun:
                continue
            if mesafe[s, c] > self.max_mesafe:
                continue
            kid = idler[s]
            self.kisiler[kid] = yeni_merkezler[c]
            self.kutular[kid] = kutular[c]
            self.kayip[kid] = 0
            self.gecmis[kid].append(yeni_merkezler[c])
            self.gecmis[kid] = self.gecmis[kid][-30:]   # son 30 nokta
            kullanilan_satir.add(s)
            kullanilan_sutun.add(c)

        # Eşleşmeyen eski kişiler -> kayıp
        for s in set(range(len(idler))) - kullanilan_satir:
            kid = idler[s]
            self.kayip[kid] += 1
            if self.kayip[kid] > self.max_kayip:
                self._sil(kid)

        # Eşleşmeyen yeni tespitler -> yeni kişi
        for c in set(range(len(yeni_merkezler))) - kullanilan_sutun:
            self._ekle(yeni_merkezler[c], kutular[c])

        return self.kisiler


# ---------------------------------------------------------------------------
# 3) Çizgi geçişi sayımı
# ---------------------------------------------------------------------------
class CizgiSayaci:
    """
    Bir kişinin merkezi sanal çizginin bir tarafından diğerine geçtiğinde
    sayacı artırır. Her kişi her yönde yalnızca bir kez sayılır.
    """

    def __init__(self, yon, konum_px):
        self.yon = yon              # "yatay" veya "dikey"
        self.konum = konum_px
        self.ileri = 0              # aşağı / sağa geçen
        self.geri = 0               # yukarı / sola geçen
        self.sayilanlar = set()     # (id, yön)

    def _taraf(self, nokta):
        deger = nokta[1] if self.yon == "yatay" else nokta[0]
        return deger >= self.konum

    def kontrol_et(self, takipci):
        for kid, gecmis in takipci.gecmis.items():
            if len(gecmis) < 2:
                continue
            onceki = self._taraf(gecmis[0])
            simdi = self._taraf(gecmis[-1])
            if onceki == simdi:
                continue
            if simdi and (kid, "ileri") not in self.sayilanlar:
                self.ileri += 1
                self.sayilanlar.add((kid, "ileri"))
            elif not simdi and (kid, "geri") not in self.sayilanlar:
                self.geri += 1
                self.sayilanlar.add((kid, "geri"))

    @property
    def toplam(self):
        return self.ileri + self.geri


# ---------------------------------------------------------------------------
# 4) Ekrana çizim
# ---------------------------------------------------------------------------
RENKLER = [(255, 99, 71), (60, 179, 113), (30, 144, 255), (255, 215, 0),
           (238, 130, 238), (0, 206, 209), (255, 140, 0), (147, 112, 219)]


def ciz(kare, takipci, sayac, fps, anlik):
    h, w = kare.shape[:2]

    # Sanal çizgi
    if sayac.yon == "yatay":
        cv2.line(kare, (0, sayac.konum), (w, sayac.konum), (0, 0, 255), 2)
    else:
        cv2.line(kare, (sayac.konum, 0), (sayac.konum, h), (0, 0, 255), 2)

    # Kişiler: kutu, ID ve hareket izi
    for kid, (x, y, bw, bh) in takipci.kutular.items():
        if takipci.kayip.get(kid, 0) > 0:
            continue
        renk = RENKLER[kid % len(RENKLER)]
        cv2.rectangle(kare, (x, y), (x + bw, y + bh), renk, 2)
        cv2.putText(kare, f"ID {kid}", (x, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)
        noktalar = takipci.gecmis[kid]
        for i in range(1, len(noktalar)):
            cv2.line(kare, noktalar[i - 1], noktalar[i], renk, 2)

    # Bilgi paneli (yarı saydam)
    panel = kare.copy()
    cv2.rectangle(panel, (0, 0), (240, 115), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.55, kare, 0.45, 0, kare)

    ok1, ok2 = ("Asagi", "Yukari") if sayac.yon == "yatay" else ("Saga", "Sola")
    satirlar = [
        f"Toplam gecen : {sayac.toplam}",
        f"{ok1:<7}      : {sayac.ileri}",
        f"{ok2:<7}      : {sayac.geri}",
        f"Ekrandaki    : {anlik}",
        f"FPS          : {fps:.1f}",
    ]
    for i, s in enumerate(satirlar):
        cv2.putText(kare, s, (10, 22 + i * 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return kare


# ---------------------------------------------------------------------------
# 5) Ana döngü
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="HOG ile yaya sayacı")
    ap.add_argument("--video", default="0",
                    help="Video dosyası yolu ya da webcam için 0")
    ap.add_argument("--kaydet", default=None,
                    help="Sonuç videosunu kaydetmek için dosya adı (ör. sonuc.mp4)")
    ap.add_argument("--genislik", type=int, default=640,
                    help="İşleme genişliği (küçük = daha hızlı)")
    ap.add_argument("--cizgi", choices=["yatay", "dikey"], default="dikey",
                    help="Sayım çizgisinin yönü")
    ap.add_argument("--cizgi-konum", type=float, default=0.5,
                    help="Çizginin konumu (0-1 arası oran)")
    ap.add_argument("--goster", action="store_true", default=True)
    ap.add_argument("--gosterme", dest="goster", action="store_false",
                    help="Pencere açmadan çalış (sadece kaydet)")
    args = ap.parse_args()

    kaynak = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(kaynak)
    if not cap.isOpened():
        raise SystemExit(f"Video açılamadı: {args.video}")

    hog = hog_dedektor_olustur()
    takipci = MerkezTakipci(max_kayip=15, max_mesafe=args.genislik // 8)
    sayac = None
    yazici = None
    duraklat = False
    fps = 0.0
    onceki_zaman = time.time()

    while True:
        if not duraklat:
            ok, kare = cap.read()
            if not ok:
                break

            # Hız için yeniden boyutlandır
            oran = args.genislik / kare.shape[1]
            kare = cv2.resize(kare, (args.genislik, int(kare.shape[0] * oran)))
            h, w = kare.shape[:2]

            if sayac is None:
                uzunluk = h if args.cizgi == "yatay" else w
                sayac = CizgiSayaci(args.cizgi, int(uzunluk * args.cizgi_konum))

            kutular = yayalari_bul(hog, kare)
            takipci.guncelle(kutular)
            sayac.kontrol_et(takipci)

            simdi = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(simdi - onceki_zaman, 1e-6))
            onceki_zaman = simdi

            kare = ciz(kare, takipci, sayac, fps, len(kutular))

            if args.kaydet:
                if yazici is None:
                    kaynak_fps = cap.get(cv2.CAP_PROP_FPS) or 20
                    yazici = cv2.VideoWriter(
                        args.kaydet, cv2.VideoWriter_fourcc(*"mp4v"),
                        kaynak_fps, (w, h))
                yazici.write(kare)

        if args.goster:
            cv2.imshow("HOG Yaya Sayaci", kare)
            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), 27):
                break
            if tus == ord("p"):
                duraklat = not duraklat

    cap.release()
    if yazici:
        yazici.release()
    cv2.destroyAllWindows()

    if sayac:
        print("\n===== SONUÇ =====")
        print(f"Toplam geçen yaya : {sayac.toplam}")
        print(f"İleri yönde       : {sayac.ileri}")
        print(f"Geri yönde        : {sayac.geri}")


if __name__ == "__main__":
    main()
