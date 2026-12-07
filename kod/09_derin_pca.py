
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

PROJE = Path(__file__).resolve().parents[1]

SONUCLAR = PROJE / "sonuclar"
MODELLER = PROJE / "modeller"

GIRDI = SONUCLAR / "derin_ozellikler.npz"

TEST_GIRDI = SONUCLAR / "nihai_test_ozellikleri.npz"

PROTOTIP = MODELLER / "nihai_prototipler_960.npz"

GRAFIK = SONUCLAR / "derin_ozellik_PCA.png"

CSV_YOLU = SONUCLAR / "derin_pca_koordinatlari.csv"

SINIFLAR = ["Fresh", "Semi-Fresh", "Rotten"]

RENKLER = {
    "Fresh": "#409762",
    "Semi-Fresh": "#d49b37",
    "Rotten": "#c45b57"
}


# ==========================================
# 2. DERIN OZNITELIKLERI YUKLE
# ==========================================

with np.load(GIRDI) as veri:

    X = veri["X960"].astype(np.float64)

    y = veri["sinif"]
    bolme = veri["bolme"]
    grup = veri["grup"]
    dosya = veri["dosya"]

    split_hash = veri["split_sha256"].item()


with np.load(TEST_GIRDI) as veri:

    X_test = veri["X960"].astype(np.float64)

    y_test = veri["sinif"]
    grup_test = veri["grup"]
    dosya_test = veri["dosya"]

    assert veri["split_sha256"].item() == split_hash


with np.load(PROTOTIP) as veri:

    mu_F = veri["mu_F"].astype(np.float64)
    mu_R = veri["mu_R"].astype(np.float64)

    assert veri["split_sha256"].item() == split_hash


assert X.shape[1] == 960
assert X_test.shape[1] == 960

assert np.isfinite(X).all()
assert np.isfinite(X_test).all()

assert not np.any(bolme == "test")

assert set(grup).isdisjoint(set(grup_test))


# ==========================================
# 3. EGITIM VE DOGRULAMA MASKELERI
# ==========================================

train_mask = bolme == "train"
val_mask = bolme == "val"

X_train = X[train_mask]

print("=" * 60)
print("DERIN OZNITELIK - PCA ANALIZI")
print("=" * 60)

print("Oznitelik boyutu:", X.shape[1])
print("Egitim:", train_mask.sum())
print("Dogrulama:", val_mask.sum())
print("Test:", len(X_test))


# ==========================================
# 4. PCA'YI YALNIZCA EGITIMDE OGREN
# ==========================================

# Egitim ozniteliklerinin ortalamasi

ortalama = X_train.mean(axis=0)

# Veriyi merkezle

X_merkezli = X_train - ortalama

# Tekil deger ayrisimi ile PCA

U, S, Vt = np.linalg.svd(
    X_merkezli,
    full_matrices=False
)

# Ilk iki temel bilesen

bilesenler = Vt[:2]

# Aciklanan varyans oranlari

varyans_orani = S**2 / np.sum(S**2)

pc1 = varyans_orani[0] * 100
pc2 = varyans_orani[1] * 100

print("\nPCA SONUCLARI")

print(f"PC1: %{pc1:.2f}")
print(f"PC2: %{pc2:.2f}")
print(f"Toplam: %{pc1 + pc2:.2f}")


# ==========================================
# 5. AYNI PCA UZAYINA DONUSTUR
# ==========================================

def pca_transform(ozellikler):

    return (
        ozellikler - ortalama
    ) @ bilesenler.T


Z = pca_transform(X)

Z_test = pca_transform(X_test)

Z_F = pca_transform(mu_F)

Z_R = pca_transform(mu_R)

print("\nTaze prototipi PCA:", Z_F)
print("Bozuk prototipi PCA:", Z_R)


# ==========================================
# 6. PCA KOORDINATLARINI KAYDET
# ==========================================

kayitlar = []

for i in range(len(Z)):

    kayitlar.append({
        "dosya": dosya[i],
        "sinif": y[i],
        "bolme": bolme[i],
        "grup": grup[i],
        "PC1": float(Z[i, 0]),
        "PC2": float(Z[i, 1])
    })


for i in range(len(Z_test)):

    kayitlar.append({
        "dosya": dosya_test[i],
        "sinif": y_test[i],
        "bolme": "test",
        "grup": grup_test[i],
        "PC1": float(Z_test[i, 0]),
        "PC2": float(Z_test[i, 1])
    })


with open(
    CSV_YOLU,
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


# PCA donusumunu daha sonra kullanmak icin sakla

np.savez_compressed(
    MODELLER / "derin_pca_960.npz",
    ortalama=ortalama,
    bilesenler=bilesenler,
    varyans_orani=varyans_orani[:2],
    split_sha256=split_hash
)


# ==========================================
# 7. PCA GRAFIKLERI
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(17, 5.5),
    sharex=True,
    sharey=True
)

veri_kumeleri = [

    (
        "Egitim Kumesi",
        Z[train_mask],
        y[train_mask]
    ),

    (
        "Dogrulama Kumesi",
        Z[val_mask],
        y[val_mask]
    ),

    (
        "Test Kumesi",
        Z_test,
        y_test
    )
]


for ax, (baslik, koordinatlar, etiketler) in zip(
    axes,
    veri_kumeleri
):

    # Siniflara gore goruntuleri goster

    for sinif in SINIFLAR:

        maske = etiketler == sinif

        if not np.any(maske):
            continue

        ax.scatter(
            koordinatlar[maske, 0],
            koordinatlar[maske, 1],
            color=RENKLER[sinif],
            label=sinif,
            alpha=0.75,
            s=30
        )


    # Prototip ekseninin PCA gorunumu

    ax.plot(
        [Z_F[0], Z_R[0]],
        [Z_F[1], Z_R[1]],
        linestyle="--",
        color="gray",
        linewidth=1.5
    )


    # Taze prototipi

    ax.scatter(
        Z_F[0],
        Z_F[1],
        marker="*",
        s=230,
        color=RENKLER["Fresh"],
        edgecolor="black",
        label="Fresh prototipi",
        zorder=5
    )


    # Bozuk prototipi

    ax.scatter(
        Z_R[0],
        Z_R[1],
        marker="*",
        s=230,
        color=RENKLER["Rotten"],
        edgecolor="black",
        label="Rotten prototipi",
        zorder=5
    )

    ax.set_title(
        f"{baslik} (n={len(etiketler)})"
    )

    ax.set_xlabel(
        f"PC1 (%{pc1:.2f})"
    )

    ax.grid(alpha=0.25)


axes[0].set_ylabel(
    f"PC2 (%{pc2:.2f})"
)

# Ortak grafik aciklamasi

handles, labels = axes[1].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=5
)

fig.suptitle(
    "MobileNetV3-Large - 960 Boyutlu "
    "Derin Oznitelik Uzayi",
    fontsize=15
)

plt.tight_layout(
    rect=[0, 0.09, 1, 0.93]
)

plt.savefig(
    GRAFIK,
    dpi=300,
    bbox_inches="tight"
)

print("\nPCA grafigi:", GRAFIK)
print("PCA koordinatlari:", CSV_YOLU)

print("\nPCA ANALIZI TAMAMLANDI.")

plt.show()
