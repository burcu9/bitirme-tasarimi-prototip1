
from pathlib import Path
import csv
import numpy as np


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

PROJE = Path(__file__).resolve().parents[1]

SONUCLAR = PROJE / "sonuclar"

GIRDI = SONUCLAR / "derin_ozellikler.npz"

CIKTI = SONUCLAR / "bozulma_skorlari_val.csv"

PROTOTIP_YOLU = (
    PROJE / "modeller" /
    "tazelik_prototipleri.npz"
)


# ==========================================
# 2. DERIN OZNITELIKLERI YUKLE
# ==========================================

with np.load(GIRDI) as veri:

    X = veri["X1280"].astype(np.float64)

    y = veri["sinif"]
    bolme = veri["bolme"]
    grup = veri["grup"]
    dosya = veri["dosya"]

    model_epoch = veri["model_epoch"]
    split_hash = veri["split_sha256"]


# ==========================================
# 3. SINIF MERKEZLERINI HESAPLA
# ==========================================

# Her cekim grubuna esit agirlik ver.
# Sadece egitim goruntulerini kullan.

def merkez_hesapla(sinif):

    maske = (
        (bolme == "train")
        & (y == sinif)
    )

    if not np.any(maske):
        raise RuntimeError(
            f"Egitim verisi bulunamadi: {sinif}"
        )

    grup_merkezleri = []

    for g in np.unique(grup[maske]):

        grup_maske = maske & (grup == g)

        grup_merkezleri.append(
            X[grup_maske].mean(axis=0)
        )

    return np.mean(
        grup_merkezleri,
        axis=0
    )


mu_F = merkez_hesapla("Fresh")
mu_R = merkez_hesapla("Rotten")

eksen = mu_R - mu_F

eksen_kare = np.dot(eksen, eksen)

if eksen_kare <= 1e-12:
    raise RuntimeError(
        "Prototipler arasinda yeterli fark yok."
    )

eksen_uzunlugu = np.sqrt(eksen_kare)

print("=" * 60)
print("BOZULMAYA YAKINLIK SKORU")
print("=" * 60)

print("Oznitelik boyutu:", len(mu_F))

print(
    "Prototipler arasi uzaklik:",
    round(eksen_uzunlugu, 4)
)


# ==========================================
# 4. SKOR HESAPLAMA FONKSIYONU
# ==========================================

def skor_hesapla(z):

    # Prototip eksenine izdüşüm

    ham_skor = (
        np.dot(z - mu_F, eksen)
        / eksen_kare
    )

    skor = np.clip(
        ham_skor, 0.0, 1.0
    )

    # Eksene dik uzaklik

    izdusum = (
        mu_F + ham_skor * eksen
    )

    dik_uzaklik = np.linalg.norm(
        z - izdusum
    )

    # Merkezler arasi uzakliga gore normalize et

    goreli_uzaklik = (
        dik_uzaklik / eksen_uzunlugu
    )

    return (
        float(ham_skor),
        float(skor),
        float(goreli_uzaklik)
    )


# ==========================================
# 5. DOGRULAMA GORUNTULERINI DEGERLENDIR
# ==========================================

kayitlar = []

for i in np.where(bolme == "val")[0]:

    ham, skor, uzaklik = skor_hesapla(X[i])

    kayitlar.append({

        "dosya": dosya[i],

        "sinif": y[i],

        "grup": grup[i],

        "ham_skor": ham,

        "bozulma_skoru": skor,

        "goreli_eksen_uzakligi": uzaklik
    })


# ==========================================
# 6. SONUCLARI KAYDET
# ==========================================

with open(
    CIKTI,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(kayitlar[0].keys())
    )

    writer.writeheader()

    writer.writerows(kayitlar)


np.savez_compressed(

    PROTOTIP_YOLU,

    mu_F=mu_F,
    mu_R=mu_R,

    model_epoch=model_epoch,

    split_sha256=split_hash
)


# ==========================================
# 7. SINIF BAZLI SKOR ISTATISTIKLERI
# ==========================================

print("\nDOGRULAMA KUMESI SKORLARI")

for sinif in ["Fresh", "Semi-Fresh", "Rotten"]:

    alt = [
        k for k in kayitlar
        if k["sinif"] == sinif
    ]

    skorlar = np.array([
        k["bozulma_skoru"] for k in alt
    ])

    ham_skorlar = np.array([
        k["ham_skor"] for k in alt
    ])

    uzakliklar = np.array([
        k["goreli_eksen_uzakligi"]
        for k in alt
    ])

    print("\nSinif:", sinif)

    print("Goruntu sayisi:", len(alt))

    print(
        "Ortalama skor:",
        round(skorlar.mean(), 4)
    )

    print(
        "Medyan skor:",
        round(np.median(skorlar), 4)
    )

    print(
        "Minimum skor:",
        round(skorlar.min(), 4)
    )

    print(
        "Maksimum skor:",
        round(skorlar.max(), 4)
    )

    print(
        "Ortalama ham skor:",
        round(ham_skorlar.mean(), 4)
    )

    print(
        "Ortalama goreli eksen uzakligi:",
        round(uzakliklar.mean(), 4)
    )

    print(
        "0-1 araliginda kalan ham skor:",
        int(np.sum(
            (ham_skorlar >= 0)
            & (ham_skorlar <= 1)
        ))
    )


print("\nSkorlar kaydedildi:", CIKTI)

print("Prototipler kaydedildi:", PROTOTIP_YOLU)

print("Test kumesi henuz kullanilmadi.")

print("\nIslem tamamlandi.")
