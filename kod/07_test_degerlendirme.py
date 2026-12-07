
from pathlib import Path
from PIL import Image
import csv
import hashlib

import numpy as np
import torch
from torch import nn
from torchvision import models
import matplotlib.pyplot as plt

# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

from proje_yollari import proje_yolu

PROJE = Path(__file__).resolve().parents[1]

SONUCLAR = PROJE / "sonuclar"
MODELLER = PROJE / "modeller"

SPLIT = SONUCLAR / "cucumber_split_v2.csv"
OZNITELIK = SONUCLAR / "derin_ozellikler.npz"

MODEL = MODELLER / "mobilenetv3_2_sinif.pth"

PROTOTIP = MODELLER / "nihai_prototipler_960.npz"

TEST_CSV = SONUCLAR / "nihai_test_skorlari.csv"
OZET_CSV = SONUCLAR / "nihai_test_ozet.csv"

SINIFLAR = ["Fresh", "Semi-Fresh", "Rotten"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

split_hash = hashlib.sha256(
    SPLIT.read_bytes()
).hexdigest()

# ==========================================
# 2. EGITIM OZNITELIKLERINI YUKLE
# ==========================================

with np.load(OZNITELIK) as veri:

    X = veri["X960"].astype(np.float64)
    y = veri["sinif"]
    bolme = veri["bolme"]
    grup = veri["grup"]

    if veri["split_sha256"].item() != split_hash:
        raise RuntimeError(
            "Veri bolmesi uyusmuyor."
        )

    model_epoch = int(veri["model_epoch"])

if np.any(bolme == "test"):
    raise RuntimeError(
        "Prototip verisinde test bulunmamali."
    )

if not np.isfinite(X).all():
    raise RuntimeError(
        "Gecersiz oznitelik bulundu."
    )

# ==========================================
# 3. NIHAI PROTOTIPLER
# ==========================================

def merkez_hesapla(sinif):

    maske = (
        (bolme == "train")
        & (y == sinif)
    )

    if not np.any(maske):
        raise RuntimeError(
            "Egitim sinifi bulunamadi."
        )

    merkezler = []

    for g in np.unique(grup[maske]):

        alt = maske & (grup == g)

        merkezler.append(
            X[alt].mean(axis=0)
        )

    return np.mean(
        merkezler, axis=0
    )

mu_F = merkez_hesapla("Fresh")
mu_R = merkez_hesapla("Rotten")

eksen = mu_R - mu_F
eksen_kare = np.dot(eksen, eksen)

if eksen_kare <= 1e-12:
    raise RuntimeError(
        "Prototipler birbirine cok yakin."
    )

eksen_uzunlugu = np.sqrt(eksen_kare)

# ==========================================
# 4. EGITILMIS MODELI YUKLE
# ==========================================

checkpoint = torch.load(
    MODEL,
    map_location="cpu",
    weights_only=True
)

assert checkpoint["split_sha256"] == split_hash
assert checkpoint["classes"] == ["Fresh", "Rotten"]
assert checkpoint["epoch"] == model_epoch

model = models.mobilenet_v3_large(
    weights=None
)

model.classifier[-1] = nn.Linear(
    model.classifier[-1].in_features,
    2
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

transform = (
    models.MobileNet_V3_Large_Weights
    .IMAGENET1K_V2.transforms()
)

# Nihai yontemi testten once kaydet

np.savez_compressed(
    PROTOTIP,
    mu_F=mu_F,
    mu_R=mu_R,
    ozellik_boyutu=960,
    yontem="izdusum",
    model_epoch=model_epoch,
    split_sha256=split_hash,
    model_sha256=hashlib.sha256(
        MODEL.read_bytes()
    ).hexdigest()
)

# ==========================================
# 5. TEST VERISINI OKU
# ==========================================

with open(SPLIT, encoding="utf-8-sig") as f:

    tum_veri = list(csv.DictReader(f))

test_veri = [
    v for v in tum_veri
    if v["bolme"] == "test"
]

test_gruplari = {
    v["guvenli_grup"]
    for v in test_veri
}

assert test_gruplari.isdisjoint(
    set(grup)
), "Ortak grup bulundu!"

print("=" * 60)
print("NIHAI TEST DEGERLENDIRMESI")
print("=" * 60)

print("Cihaz:", DEVICE)
print("Test goruntu sayisi:", len(test_veri))
print("Test grup sayisi:", len(test_gruplari))

print(
    "Prototipler arasi uzaklik:",
    round(eksen_uzunlugu, 4)
)

# ==========================================
# 6. DERIN OZNITELIK CIKARIMI
# ==========================================

def ozellik_cikar(yol):

    with Image.open(proje_yolu(yol)) as img:

        img = img.convert("RGB")

        x = transform(img)

    x = x.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        x = model.features(x)
        x = model.avgpool(x)
        x = torch.flatten(x, 1)

    return (
        x.cpu().numpy()[0]
        .astype(np.float64)
    )

# ==========================================
# 7. BOZULMA SKORU
# ==========================================

def skor_hesapla(z):

    ham = (
        np.dot(z - mu_F, eksen)
        / eksen_kare
    )

    skor = np.clip(
        ham, 0, 1
    )

    izdusum = (
        mu_F + ham * eksen
    )

    uzaklik = (
        np.linalg.norm(z - izdusum)
        / eksen_uzunlugu
    )

    return (
        float(ham),
        float(skor),
        float(uzaklik)
    )

# ==========================================
# 8. TEST GORUNTULERINI DEGERLENDIR
# ==========================================

kayitlar = []
test_ozellikleri = []

for i, v in enumerate(test_veri, 1):

    z = ozellik_cikar(
        v["dosya_yolu"]
    )

    ham, skor, uzaklik = skor_hesapla(z)

    test_ozellikleri.append(z)

    kayitlar.append({

        "dosya": v["dosya_yolu"],
        "sinif": v["sinif"],
        "grup": v["guvenli_grup"],

        "ham_skor": ham,
        "bozulma_skoru": skor,
        "eksen_uzakligi": uzaklik
    })

    if i % 10 == 0 or i == len(test_veri):

        print(
            f"Islenen: {i}/{len(test_veri)}"
        )

# ==========================================
# 9. GRUP AGIRLIKLI DEGERLENDIRME
# ==========================================

etiketler = np.array([
    k["sinif"] for k in kayitlar
])

gruplar = np.array([
    k["grup"] for k in kayitlar
])

skorlar = np.array([
    k["bozulma_skoru"]
    for k in kayitlar
])

ham_skorlar = np.array([
    k["ham_skor"]
    for k in kayitlar
])

uzakliklar = np.array([
    k["eksen_uzakligi"]
    for k in kayitlar
])

def agirlik_hesapla(g):

    w = np.zeros(len(g))

    benzersiz = np.unique(g)

    for grup_adi in benzersiz:

        m = g == grup_adi

        w[m] = 1 / (
            len(benzersiz) * m.sum()
        )

    return w

def siralama_basari(dusuk, yuksek):

    a = etiketler == dusuk
    b = etiketler == yuksek

    wa = agirlik_hesapla(gruplar[a])
    wb = agirlik_hesapla(gruplar[b])

    fark = (
        skorlar[b][None, :]
        - skorlar[a][:, None]
    )

    sonuc = (
        (fark > 0).astype(float)
        + 0.5 * (fark == 0)
    )

    return float(np.sum(
        sonuc * wa[:, None] * wb[None, :]
    ))

# ==========================================
# 10. SINIF BAZLI SONUCLAR
# ==========================================

ozet = []

print("\nSINIF BAZLI TEST SONUCLARI")

for sinif in SINIFLAR:

    m = etiketler == sinif

    s = skorlar[m]
    w = agirlik_hesapla(gruplar[m])

    k = {

        "sinif": sinif,

        "goruntu_sayisi": int(m.sum()),

        "grup_sayisi": len(
            np.unique(gruplar[m])
        ),

        "ortalama": float(s.mean()),

        "grup_ortalama": float(
            np.sum(s * w)
        ),

        "medyan": float(np.median(s)),

        "min": float(s.min()),
        "max": float(s.max()),

        "ortalama_ham_skor": float(
            ham_skorlar[m].mean()
        ),

        "ortalama_eksen_uzakligi": float(
            uzakliklar[m].mean()
        ),

        "kirpilan_skor_sayisi": int(
            np.sum(
                (ham_skorlar[m] < 0)
                | (ham_skorlar[m] > 1)
            )
        )
    }

    ozet.append(k)

    print("\n", sinif)

    for anahtar, deger in k.items():

        if isinstance(deger, float):
            deger = round(deger, 4)

        print(anahtar, ":", deger)

# ==========================================
# 11. SIRALAMA BASARISI
# ==========================================

fs = siralama_basari(
    "Fresh", "Semi-Fresh"
)

sr = siralama_basari(
    "Semi-Fresh", "Rotten"
)

fr = siralama_basari(
    "Fresh", "Rotten"
)

print("\nGRUP AGIRLIKLI SIRALAMA BASARISI")

print("Fresh - Semi-Fresh:", round(fs, 4))
print("Semi-Fresh - Rotten:", round(sr, 4))
print("Fresh - Rotten:", round(fr, 4))

# ==========================================
# 12. SONUCLARI KAYDET
# ==========================================

def csv_kaydet(yol, satirlar):

    with open(
        yol,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(satirlar[0].keys())
        )

        writer.writeheader()
        writer.writerows(satirlar)

csv_kaydet(TEST_CSV, kayitlar)
csv_kaydet(OZET_CSV, ozet)

csv_kaydet(
    SONUCLAR / "nihai_test_siralama.csv",
    [{
        "fresh_semi": fs,
        "semi_rotten": sr,
        "fresh_rotten": fr
    }]
)

np.savez_compressed(
    SONUCLAR / "nihai_test_ozellikleri.npz",
    X960=np.stack(test_ozellikleri),
    sinif=etiketler,
    grup=gruplar,
    skor=skorlar,
    ham_skor=ham_skorlar,
    eksen_uzakligi=uzakliklar,
    dosya=np.array([
        k["dosya"] for k in kayitlar
    ]),
    split_sha256=split_hash
)

# ==========================================
# 13. TEST SKOR GRAFIGI
# ==========================================

renkler = [
    "#409762",
    "#d49b37",
    "#c45b57"
]

dagilimlar = [
    skorlar[etiketler == s]
    for s in SINIFLAR
]

fig, ax = plt.subplots(
    figsize=(9, 6)
)

kutular = ax.boxplot(
    dagilimlar,
    patch_artist=True,
    showmeans=True,
    showfliers=False
)

rng = np.random.default_rng(42)

for i, (kutu, renk, degerler) in enumerate(
    zip(
        kutular["boxes"],
        renkler,
        dagilimlar
    ),
    1
):

    kutu.set_facecolor(renk)
    kutu.set_alpha(0.25)

    jitter = rng.uniform(
        -0.08,
        0.08,
        len(degerler)
    )

    ax.scatter(
        i + jitter,
        degerler,
        color=renk,
        alpha=0.7,
        s=25
    )

ax.set_xticks([1, 2, 3])
ax.set_xticklabels(SINIFLAR)

ax.set_ylabel("Bozulmaya yakinlik skoru")

ax.set_title(
    "Nihai Yontem - Test Kumesi Skor Dagilimlari"
)

ax.set_ylim(-0.05, 1.05)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    SONUCLAR / "nihai_test_skor_dagilimi.png",
    dpi=300
)

# ==========================================
# 14. SKOR VE EKSEN UZAKLIGI
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 6)
)

for sinif, renk in zip(
    SINIFLAR, renkler
):

    m = etiketler == sinif

    ax.scatter(
        skorlar[m],
        uzakliklar[m],
        color=renk,
        label=sinif,
        alpha=0.75
    )

ax.set_xlabel(
    "Bozulmaya yakinlik skoru"
)

ax.set_ylabel(
    "Goreli eksen uzakligi"
)

ax.set_title(
    "Test Kumesi - Skor ve Eksen Uzakligi"
)

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    SONUCLAR / "nihai_test_eksen_uzakligi.png",
    dpi=300
)

print("\nNihai prototipler:", PROTOTIP)
print("Test skor dosyasi:", TEST_CSV)
print("Test ozet dosyasi:", OZET_CSV)

print("\nTEST DEGERLENDIRMESI TAMAMLANDI.")

plt.show()