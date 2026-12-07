
from pathlib import Path
import csv
import numpy as np


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

PROJE = Path(__file__).resolve().parents[1]
SONUCLAR = PROJE / "sonuclar"

GIRDI = SONUCLAR / "derin_ozellikler.npz"

OZET_CSV = SONUCLAR / "skor_yontemleri_ozet.csv"

DETAY_CSV = SONUCLAR / "skor_yontemleri_detay.csv"

GRAFIK = SONUCLAR / "skor_yontemleri_karsilastirma.png"

SINIFLAR = ["Fresh", "Semi-Fresh", "Rotten"]


# ==========================================
# 2. DERIN OZNITELIKLERI YUKLE
# ==========================================

with np.load(GIRDI) as veri:

    X960 = veri["X960"].astype(np.float64)
    X1280 = veri["X1280"].astype(np.float64)

    y = veri["sinif"]
    bolme = veri["bolme"]
    grup = veri["grup"]
    dosya = veri["dosya"]

train_mask = bolme == "train"
val_mask = bolme == "val"

if np.any(bolme == "test"):
    raise RuntimeError("Test verisi kullanilmamali.")

print("=" * 65)
print("SKOR YONTEMLERININ KARSILASTIRILMASI")
print("=" * 65)

print("Egitim goruntusu:", train_mask.sum())
print("Dogrulama goruntusu:", val_mask.sum())


# ==========================================
# 3. PROTOTIP MERKEZLERI
# ==========================================

def merkez_hesapla(X, sinif):

    maske = train_mask & (y == sinif)

    grup_merkezleri = []

    for g in np.unique(grup[maske]):

        alt = maske & (grup == g)

        grup_merkezleri.append(
            X[alt].mean(axis=0)
        )

    return np.mean(grup_merkezleri, axis=0)


# ==========================================
# 4. GRUP AGIRLIKLI ISTATISTIKLER
# ==========================================

def grup_agirliklari(gruplar):

    agirliklar = np.zeros(len(gruplar))

    benzersiz = np.unique(gruplar)

    for g in benzersiz:

        maske = gruplar == g

        agirliklar[maske] = (
            1.0 /
            (len(benzersiz) * maske.sum())
        )

    return agirliklar


def grup_agirlikli_ortalama(skorlar, gruplar):

    w = grup_agirliklari(gruplar)

    return float(np.sum(skorlar * w))


# Dusuk bozulma sinifinin, yuksek bozulma
# sinifindan daha dusuk skor alma egilimi

def siralama_basari(
    skorlar,
    etiketler,
    gruplar,
    dusuk_sinif,
    yuksek_sinif
):

    a = etiketler == dusuk_sinif
    b = etiketler == yuksek_sinif

    dusuk = skorlar[a]
    yuksek = skorlar[b]

    wa = grup_agirliklari(gruplar[a])
    wb = grup_agirliklari(gruplar[b])

    fark = yuksek[None, :] - dusuk[:, None]

    sonuc = (
        (fark > 0).astype(float)
        + 0.5 * (fark == 0)
    )

    cift_agirliklari = (
        wa[:, None] * wb[None, :]
    )

    return float(
        np.sum(sonuc * cift_agirliklari)
    )


# ==========================================
# 5. SKOR YONTEMLERI
# ==========================================

def skor_hesapla(X, mu_F, mu_R):

    eksen = mu_R - mu_F

    eksen_kare = np.dot(eksen, eksen)

    if eksen_kare <= 1e-12:
        raise RuntimeError(
            "Prototipler birbirine cok yakin."
        )

    eksen_uzunlugu = np.sqrt(eksen_kare)

    # Yontem 1: eksene izdusum

    ham_skor = (
        (X - mu_F) @ eksen
    ) / eksen_kare

    izdusum_skoru = np.clip(
        ham_skor, 0, 1
    )

    # Yontem 2: goreli prototip uzakligi

    d_F = np.linalg.norm(
        X - mu_F, axis=1
    )

    d_R = np.linalg.norm(
        X - mu_R, axis=1
    )

    uzaklik_skoru = d_F / (
        d_F + d_R + 1e-12
    )

    # Eksene dik uzaklik

    izdusum_noktasi = (
        mu_F
        + ham_skor[:, None] * eksen
    )

    dik_uzaklik = np.linalg.norm(
        X - izdusum_noktasi,
        axis=1
    )

    goreli_eksen_uzakligi = (
        dik_uzaklik / eksen_uzunlugu
    )

    return (
        izdusum_skoru,
        uzaklik_skoru,
        ham_skor,
        goreli_eksen_uzakligi,
        d_F,
        d_R
    )


# ==========================================
# 6. DENEYLERI GERCEKLESTIR
# ==========================================

deneyler = [
    ("A_1280_izdusum", X1280, "izdusum"),
    ("B_960_izdusum", X960, "izdusum"),
    ("C_1280_uzaklik", X1280, "uzaklik"),
    ("D_960_uzaklik", X960, "uzaklik")
]

ozetler = []
detaylar = []
grafik_verileri = []

y_val = y[val_mask]
grup_val = grup[val_mask]
dosya_val = dosya[val_mask]

for deney_adi, X, yontem in deneyler:

    if not np.isfinite(X).all():
        raise RuntimeError(
            "Gecersiz oznitelik bulundu."
        )

    mu_F = merkez_hesapla(X, "Fresh")
    mu_R = merkez_hesapla(X, "Rotten")

    (
        s_izdusum,
        s_uzaklik,
        ham,
        eksen_uzakligi,
        d_F,
        d_R

    ) = skor_hesapla(
        X[val_mask],
        mu_F,
        mu_R
    )

    if yontem == "izdusum":
        skorlar = s_izdusum
    else:
        skorlar = s_uzaklik

    grafik_verileri.append(
        (deney_adi, skorlar)
    )

    print("\n" + "=" * 65)
    print("DENEY:", deney_adi)
    print("=" * 65)

    ortalamalar = {}
    grup_ortalamalari = {}

    for sinif in SINIFLAR:

        maske = y_val == sinif

        alt = skorlar[maske]

        ortalamalar[sinif] = float(
            alt.mean()
        )

        grup_ortalamalari[sinif] = (
            grup_agirlikli_ortalama(
                alt,
                grup_val[maske]
            )
        )

        print(
            f"{sinif:12} | "
            f"Ort: {alt.mean():.4f} | "
            f"Grup ort: "
            f"{grup_ortalamalari[sinif]:.4f} | "
            f"Min: {alt.min():.4f} | "
            f"Max: {alt.max():.4f}"
        )

    fs = siralama_basari(
        skorlar,
        y_val,
        grup_val,
        "Fresh",
        "Semi-Fresh"
    )

    sr = siralama_basari(
        skorlar,
        y_val,
        grup_val,
        "Semi-Fresh",
        "Rotten"
    )

    fr = siralama_basari(
        skorlar,
        y_val,
        grup_val,
        "Fresh",
        "Rotten"
    )

    print("\nGrup agirlikli siralama basarisi:")

    print(f"Fresh - Semi-Fresh : {fs:.4f}")
    print(f"Semi-Fresh - Rotten: {sr:.4f}")
    print(f"Fresh - Rotten     : {fr:.4f}")

    en_zayif_gecis = min(fs, sr)

    print(
        "En zayif komsu sinif gecisi:",
        round(en_zayif_gecis, 4)
    )

    ozetler.append({

        "deney": deney_adi,

        "fresh_ortalama":
            ortalamalar["Fresh"],

        "semi_ortalama":
            ortalamalar["Semi-Fresh"],

        "rotten_ortalama":
            ortalamalar["Rotten"],

        "fresh_grup_ortalama":
            grup_ortalamalari["Fresh"],

        "semi_grup_ortalama":
            grup_ortalamalari["Semi-Fresh"],

        "rotten_grup_ortalama":
            grup_ortalamalari["Rotten"],

        "fresh_semi_siralama": fs,

        "semi_rotten_siralama": sr,

        "fresh_rotten_siralama": fr,

        "en_zayif_gecis":
            en_zayif_gecis
    })

    for i in range(len(skorlar)):

        detaylar.append({

            "deney": deney_adi,

            "dosya": dosya_val[i],

            "sinif": y_val[i],

            "grup": grup_val[i],

            "skor": float(skorlar[i]),

            "ham_izdusum": float(ham[i]),

            "eksen_uzakligi":
                float(eksen_uzakligi[i]),

            "fresh_uzaklik":
                float(d_F[i]),

            "rotten_uzaklik":
                float(d_R[i])
        })


# ==========================================
# 7. CSV DOSYALARINI KAYDET
# ==========================================

def csv_kaydet(yol, kayitlar):

    with open(
        yol,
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


csv_kaydet(OZET_CSV, ozetler)
csv_kaydet(DETAY_CSV, detaylar)


# ==========================================
# 8. KARSILASTIRMA OZETI
# ==========================================

print("\n" + "=" * 65)
print("TUM DENEYLERIN OZETI")
print("=" * 65)

for k in ozetler:

    print("\n", k["deney"])

    print(
        "Fresh - Semi:",
        round(k["fresh_semi_siralama"], 4)
    )

    print(
        "Semi - Rotten:",
        round(k["semi_rotten_siralama"], 4)
    )

    print(
        "En zayif gecis:",
        round(k["en_zayif_gecis"], 4)
    )

print("\nOzet CSV:", OZET_CSV)
print("Detay CSV:", DETAY_CSV)


# ==========================================
# 9. GORSELLESTIRME
# ==========================================

try:

    import matplotlib.pyplot as plt

except ImportError:

    plt = None

    print(
        "\nMatplotlib kurulu degil. "
        "CSV sonuclari basariyla kaydedildi."
    )


if plt is not None:

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        sharey=True
    )

    renkler = [
        "#409762",
        "#d49b37",
        "#c45b57"
    ]

    rng = np.random.default_rng(42)

    for ax, (ad, skorlar) in zip(
        axes.flat,
        grafik_verileri
    ):

        dagilimlar = [

            skorlar[y_val == s]

            for s in SINIFLAR
        ]

        kutular = ax.boxplot(
            dagilimlar,
            positions=[1, 2, 3],
            patch_artist=True,
            showmeans=True,
            showfliers=False
        )

        for kutu, renk in zip(
            kutular["boxes"],
            renkler
        ):

            kutu.set_facecolor(renk)
            kutu.set_alpha(0.25)

        for i, (alt, renk) in enumerate(
            zip(dagilimlar, renkler),
            start=1
        ):

            jitter = rng.uniform(
                -0.07,
                0.07,
                len(alt)
            )

            ax.scatter(
                i + jitter,
                alt,
                color=renk,
                alpha=0.75,
                s=24
            )

        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(SINIFLAR)

        ax.set_title(ad)
        ax.set_ylim(-0.05, 1.05)

        ax.set_ylabel(
            "Bozulmaya yakinlik skoru"
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

    fig.suptitle(
        "Derin Oznitelik ve Skor Yontemlerinin "
        "Karsilastirilmasi",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        GRAFIK,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nGrafik:", GRAFIK)

    plt.show()


print("\nTest kumesi kullanilmadi.")
print("Karsilastirma tamamlandi.")
