
from pathlib import Path
from PIL import Image
from collections import defaultdict

import csv
import re
import hashlib
import numpy as np
import torch
from torch import nn
from torchvision import models
import matplotlib.pyplot as plt


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

PROJE = Path(__file__).resolve().parents[1]

ANA_KLASOR = PROJE

SONUCLAR = PROJE / "sonuclar"
MODELLER = PROJE / "modeller"

KENDI_VERIM = (
    ANA_KLASOR / "kendi_verim" / "cucumber_01"
)

MODEL_YOLU = (
    MODELLER / "mobilenetv3_2_sinif.pth"
)

PROTOTIP_YOLU = (
    MODELLER / "nihai_prototipler_960.npz"
)

PCA_YOLU = (
    MODELLER / "derin_pca_960.npz"
)

SPLIT_YOLU = SONUCLAR / "cucumber_split_v2.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

if not KENDI_VERIM.is_dir():

    raise FileNotFoundError(
        f"Kendi veri klasoru bulunamadi: {KENDI_VERIM}"
    )


# ==========================================
# 2. EGITILMIS MODELI YUKLE
# ==========================================

checkpoint = torch.load(
    MODEL_YOLU,
    map_location="cpu",
    weights_only=True
)

split_hash = hashlib.sha256(
    SPLIT_YOLU.read_bytes()
).hexdigest()

model_hash = hashlib.sha256(
    MODEL_YOLU.read_bytes()
).hexdigest()

assert checkpoint["split_sha256"] == split_hash

assert set(checkpoint["classes"]) == {
    "Fresh", "Rotten"
}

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


# ==========================================
# 3. NIHAI PROTOTIPLERI YUKLE
# ==========================================

with np.load(PROTOTIP_YOLU) as veri:

    mu_F = veri["mu_F"].astype(
        np.float64
    ).reshape(-1)

    mu_R = veri["mu_R"].astype(
        np.float64
    ).reshape(-1)

    assert veri["split_sha256"].item() == split_hash

    assert veri["model_sha256"].item() == model_hash

    assert int(
        veri["model_epoch"].item()
    ) == int(checkpoint["epoch"])


assert mu_F.shape == (960,)
assert mu_R.shape == (960,)

eksen = mu_R - mu_F

eksen_norm = np.linalg.norm(eksen)

if eksen_norm <= 1e-12:

    raise ValueError(
        "Prototipler arasinda yeterli uzaklik yok."
    )


# ==========================================
# 4. PCA DONUSUMUNU YUKLE
# ==========================================

with np.load(PCA_YOLU) as veri:

    pca_ortalama = veri["ortalama"]

    pca_bilesenler = veri["bilesenler"]

    pca_varyans = veri["varyans_orani"]

    assert veri["split_sha256"].item() == split_hash


def pca_transform(z):

    return (
        z - pca_ortalama
    ) @ pca_bilesenler.T


# ==========================================
# 5. DERIN OZNITELIK CIKARIMI
# ==========================================

def ozellik_cikar(dosya):

    with Image.open(dosya) as img:

        img = img.convert("RGB")

        x = transform(img)

    x = x.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        x = model.features(x)

        x = model.avgpool(x)

        x = torch.flatten(x, 1)

    z = x[0].cpu().numpy().astype(
        np.float64
    )

    assert z.shape == (960,)
    assert np.isfinite(z).all()

    return z


# Onceki oznitelik cikarimiyla uyum kontrolu

with np.load(
    SONUCLAR / "derin_ozellikler.npz"
) as veri:

    referans_dosya = str(veri["dosya"][0])

    referans_ozellik = veri["X960"][0]

kontrol_ozellik = ozellik_cikar(
    referans_dosya
)

if not np.allclose(
    kontrol_ozellik,
    referans_ozellik,
    atol=1e-3,
    rtol=1e-3
):

    raise RuntimeError(
        "Oznitelik cikarimi onceki deneyle uyusmuyor."
    )

print("Oznitelik uyum kontrolu basarili.")


# ==========================================
# 6. BOZULMA SKORU HESAPLAMA
# ==========================================

def skor_hesapla(z):

    fark = z - mu_F

    # Prototip eksenine izdusum

    ham_skor = float(
        np.dot(fark, eksen)
        / np.dot(eksen, eksen)
    )

    # Skoru 0-1 araliginda tut

    skor = float(
        np.clip(ham_skor, 0, 1)
    )

    # Eksen uzerindeki izd usum noktasi

    izd_usum = mu_F + ham_skor * eksen

    # Eksene dik uzaklik

    dik_uzaklik = np.linalg.norm(
        z - izd_usum
    )

    goreli_uzaklik = float(
        dik_uzaklik / eksen_norm
    )

    return ham_skor, skor, goreli_uzaklik


# ==========================================
# 7. KENDI GORUNTULERIMIZI BUL
# ==========================================

uzantilar = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}

goruntuler = []

for dosya in KENDI_VERIM.rglob("*"):

    if not dosya.is_file():
        continue

    if dosya.suffix.lower() not in uzantilar:
        continue

    eslesme = re.search(
        r"day[_ -]?(\d+)",
        str(dosya.relative_to(KENDI_VERIM)),
        re.IGNORECASE
    )

    if eslesme is None:

        print("Gun bilgisi bulunamadi:", dosya)
        continue

    gun = int(eslesme.group(1))

    goruntuler.append(
        (gun, dosya)
    )

goruntuler.sort(
    key=lambda v: (v[0], str(v[1]))
)

if not goruntuler:

    raise RuntimeError(
        "Analiz edilecek goruntu bulunamadi."
    )

print("\n" + "=" * 60)
print("KENDI VERIM - ZAMANSAL DERIN OZNITELIK ANALIZI")
print("=" * 60)

print("Cihaz:", DEVICE)
print("Model epoch:", checkpoint["epoch"])
print("Goruntu sayisi:", len(goruntuler))
print("Prototipler arasi uzaklik:", eksen_norm)

beklenen_gunler = {1, 2, 4, 5, 6, 8, 12}

bulunan_gunler = {
    gun for gun, _ in goruntuler
}

print("Bulunan gunler:", sorted(bulunan_gunler))

if bulunan_gunler != beklenen_gunler:

    print(
        "UYARI: Gunler beklenen listeyle ayni degil."
    )


# ==========================================
# 8. TUM GORUNTULERI ANALIZ ET
# ==========================================

kayitlar = []

gunluk = defaultdict(list)

for gun, dosya in goruntuler:

    z = ozellik_cikar(dosya)

    ham, skor, uzaklik = skor_hesapla(z)

    pc = pca_transform(z)

    kayit = {
        "gun": gun,
        "dosya": str(dosya),
        "ham_skor": ham,
        "bozulma_skoru": skor,
        "goreli_eksen_uzakligi": uzaklik,
        "PC1": float(pc[0]),
        "PC2": float(pc[1])
    }

    kayitlar.append(kayit)

    gunluk[gun].append(kayit)

    print(
        f"Gun {gun:2} | "
        f"Skor: {skor:.4f} | "
        f"Eksen uzakligi: {uzaklik:.4f}"
    )


# ==========================================
# 9. GUN BAZLI ORTALAMALAR
# ==========================================

ozet = []

for gun in sorted(gunluk):

    satirlar = gunluk[gun]

    skorlar = np.array([
        v["bozulma_skoru"]
        for v in satirlar
    ])

    ozet.append({
        "gun": gun,
        "goruntu_sayisi": len(satirlar),
        "ortalama_skor": float(
            skorlar.mean()
        ),
        "ortalama_ham_skor": float(
            np.mean([
                v["ham_skor"]
                for v in satirlar
            ])
        ),
        "skor_std": float(skorlar.std()),
        "min_skor": float(skorlar.min()),
        "max_skor": float(skorlar.max()),
        "ortalama_eksen_uzakligi": float(
            np.mean([
                v["goreli_eksen_uzakligi"]
                for v in satirlar
            ])
        ),
        "PC1": float(
            np.mean([v["PC1"] for v in satirlar])
        ),
        "PC2": float(
            np.mean([v["PC2"] for v in satirlar])
        )
    })


# ==========================================
# 10. CSV DOSYALARINI KAYDET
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


csv_kaydet(
    SONUCLAR / "kendi_verim_derin_skorlar.csv",
    kayitlar
)

csv_kaydet(
    SONUCLAR / "kendi_verim_gunluk_ozet.csv",
    ozet
)


# ==========================================
# 11. SPEARMAN KORELASYONU
# ==========================================

# Esit degerlere ortalama sira ver

def sirala(x):

    x = np.asarray(x)

    siralar = np.zeros(
        len(x),
        dtype=float
    )

    for deger in np.unique(x):

        maske = x == deger

        kucuk = np.sum(x < deger)

        esit = np.sum(maske)

        siralar[maske] = (
            kucuk + (esit + 1) / 2
        )

    return siralar


def spearman(x, y):

    rx = sirala(x)

    ry = sirala(y)

    if (
        len(rx) < 2
        or np.std(rx) == 0
        or np.std(ry) == 0
    ):

        return float("nan")

    return float(
        np.corrcoef(rx, ry)[0, 1]
    )


gunler = np.array([
    v["gun"] for v in ozet
])

skorlar = np.array([
    v["ortalama_skor"]
    for v in ozet
])

uzakliklar = np.array([
    v["ortalama_eksen_uzakligi"]
    for v in ozet
])

ham_skorlar = np.array([
    v["ortalama_ham_skor"]
    for v in ozet
])

rho_skor = spearman(gunler, skorlar)

rho_ham = spearman(gunler, ham_skorlar)

rho_uzaklik = spearman(gunler, uzakliklar)

print("\nGUNLUK SONUCLAR")
print("-" * 60)

for v in ozet:

    print(
        f'Gun {v["gun"]:2} | '
        f'n={v["goruntu_sayisi"]} | '
        f'Skor: {v["ortalama_skor"]:.4f} | '
        f'Uzaklik: '
        f'{v["ortalama_eksen_uzakligi"]:.4f}'
    )

print("\nSPEARMAN KORELASYONLARI")

print("Gun - Skor:", round(rho_skor, 4))

print("Gun - Ham skor:", round(rho_ham, 4))

print("Gun - Uzaklik:", round(rho_uzaklik, 4))

csv_kaydet(
    SONUCLAR / "kendi_verim_korelasyon.csv",
    [{
        "gun_sayisi": len(gunler),
        "rho_skor": rho_skor,
        "rho_ham_skor": rho_ham,
        "rho_eksen_uzakligi": rho_uzaklik
    }]
)


# ==========================================
# 12. ZAMANSAL SKOR GRAFIGI
# ==========================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

# Tek tek goruntu skorlari

ax.scatter(
    [v["gun"] for v in kayitlar],
    [v["bozulma_skoru"] for v in kayitlar],
    alpha=0.4,
    color="steelblue",
    label="Tekil goruntuler"
)

# Gunluk ortalama

ax.plot(
    gunler,
    skorlar,
    marker="o",
    linewidth=2,
    color="darkblue",
    label="Gunluk ortalama skor"
)

ax.set_xticks(gunler)

ax.set_ylim(-0.05, 1.05)

ax.set_xlabel("Gun")

ax.set_ylabel(
    "Bozulmaya yakinlik skoru"
)

ax.set_title(
    "Kendi Verim - Zamansal Bozulma Skoru"
)

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    SONUCLAR / "kendi_verim_zamansal_skor.png",
    dpi=300
)


# ==========================================
# 13. EKSEN UZAKLIGI GRAFIGI
# ==========================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

ax.scatter(
    [v["gun"] for v in kayitlar],
    [
        v["goreli_eksen_uzakligi"]
        for v in kayitlar
    ],
    color="darkorange",
    alpha=0.4,
    label="Tekil goruntuler"
)

ax.plot(
    gunler,
    uzakliklar,
    marker="o",
    color="darkorange",
    linewidth=2,
    label="Gunluk ortalama"
)

ax.set_xticks(gunler)
ax.set_xlabel("Gun")
ax.set_ylabel("Goreli eksen uzakligi")

ax.set_title(
    "Kendi Verim - Zamansal Eksen Uzakligi"
)

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    SONUCLAR / "kendi_verim_eksen_uzakligi.png",
    dpi=300
)


# ==========================================
# 14. PCA UZAYINDA ZAMANSAL DEGISIM
# ==========================================

with np.load(
    SONUCLAR / "derin_ozellikler.npz"
) as veri:

    mask = veri["bolme"] == "train"

    X_train = veri["X960"][mask]

    y_train = veri["sinif"][mask]

Z_train = pca_transform(X_train)

Z_F = pca_transform(mu_F)

Z_R = pca_transform(mu_R)

fig, ax = plt.subplots(
    figsize=(11, 7)
)

renkler = {
    "Fresh": "#409762",
    "Rotten": "#c45b57"
}

for sinif in ["Fresh", "Rotten"]:

    mask = y_train == sinif

    ax.scatter(
        Z_train[mask, 0],
        Z_train[mask, 1],
        color=renkler[sinif],
        alpha=0.4,
        label=f"Egitim - {sinif}"
    )

ax.plot(
    [Z_F[0], Z_R[0]],
    [Z_F[1], Z_R[1]],
    "--",
    color="gray",
    label="Prototip ekseni"
)

ax.scatter(
    Z_F[0], Z_F[1],
    marker="*",
    color=renkler["Fresh"],
    edgecolor="black",
    s=220,
    zorder=5
)

ax.scatter(
    Z_R[0], Z_R[1],
    marker="*",
    color=renkler["Rotten"],
    edgecolor="black",
    s=220,
    zorder=5
)

pc1 = [
    v["PC1"] for v in ozet
]

pc2 = [
    v["PC2"] for v in ozet
]

ax.plot(
    pc1,
    pc2,
    marker="o",
    color="purple",
    linewidth=2,
    label="Kendi verim - gunluk ortalama"
)

for v in ozet:

    ax.annotate(
        f'Gun {v["gun"]}',
        (v["PC1"], v["PC2"]),
        xytext=(5, 7),
        textcoords="offset points"
    )

ax.set_xlabel(
    f"PC1 (%{pca_varyans[0] * 100:.2f})"
)

ax.set_ylabel(
    f"PC2 (%{pca_varyans[1] * 100:.2f})"
)

ax.set_title(
    "Kendi Verim - Derin Oznitelik Uzayinda "
    "Zamansal Degisim"
)

ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    SONUCLAR / "kendi_verim_derin_PCA.png",
    dpi=300
)

print("\n" + "=" * 60)
print("ZAMANSAL ANALIZ TAMAMLANDI.")
print("Sonuc klasoru:", SONUCLAR)
print("Model ve prototipler degistirilmedi.")
print("=" * 60)

plt.show()
