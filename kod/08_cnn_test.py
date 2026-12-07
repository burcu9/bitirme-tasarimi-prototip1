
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
# 1. DOSYA YOLLARI VE AYARLAR
# ==========================================

from proje_yollari import proje_yolu

PROJE = Path(__file__).resolve().parents[1]

SONUCLAR = PROJE / "sonuclar"
MODELLER = PROJE / "modeller"

SPLIT = SONUCLAR / "cucumber_split_v2.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

split_hash = hashlib.sha256(
    SPLIT.read_bytes()
).hexdigest()

transform = (
    models.MobileNet_V3_Large_Weights
    .IMAGENET1K_V2.transforms()
)


# ==========================================
# 2. TEST VERISINI OKU
# ==========================================

with open(SPLIT, encoding="utf-8-sig") as f:

    tum_veri = list(csv.DictReader(f))

test_veri = [
    v for v in tum_veri
    if v["bolme"] == "test"
]


# ==========================================
# 3. CSV KAYDETME FONKSIYONU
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


# ==========================================
# 4. MODELI TEST ET
# ==========================================

def model_test_et(sinif_sayisi):

    deney = f"mobilenetv3_{sinif_sayisi}_sinif"

    model_yolu = MODELLER / f"{deney}.pth"

    checkpoint = torch.load(
        model_yolu,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["split_sha256"] != split_hash:

        raise RuntimeError(
            "Model ve veri bolmesi uyusmuyor."
        )

    siniflar = list(checkpoint["classes"])

    assert len(siniflar) == sinif_sayisi

    beklenen = (
        {"Fresh", "Rotten"}
        if sinif_sayisi == 2
        else {"Fresh", "Semi-Fresh", "Rotten"}
    )

    assert set(siniflar) == beklenen

    model = models.mobilenet_v3_large(
        weights=None
    )

    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        sinif_sayisi
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    veriler = [
        v for v in test_veri
        if v["sinif"] in siniflar
    ]

    cm = np.zeros(
        (sinif_sayisi, sinif_sayisi),
        dtype=int
    )

    kayitlar = []

    print("\n" + "=" * 60)
    print("MODEL:", deney)
    print("=" * 60)

    print("Cihaz:", DEVICE)
    print("Model epoch:", checkpoint["epoch"])
    print("Test goruntu sayisi:", len(veriler))

    # Her goruntu icin tahmin yap

    for v in veriler:

        with Image.open(proje_yolu(v["dosya_yolu"])) as img:

            x = transform(
                img.convert("RGB")
            )

        x = x.unsqueeze(0).to(DEVICE)

        with torch.inference_mode():

            logits = model(x)

            olasiliklar = torch.softmax(
                logits, dim=1
            )[0].cpu().numpy()

        tahmin = int(np.argmax(olasiliklar))

        gercek = siniflar.index(v["sinif"])

        cm[gercek, tahmin] += 1

        kayit = {
            "dosya": v["dosya_yolu"],
            "grup": v["guvenli_grup"],
            "gercek": siniflar[gercek],
            "tahmin": siniflar[tahmin],
            "dogru": int(gercek == tahmin),
            "maks_softmax": float(
                olasiliklar[tahmin]
            )
        }

        for i, sinif in enumerate(siniflar):

            kayit[f"p_{sinif}"] = float(
                olasiliklar[i]
            )

        kayitlar.append(kayit)


    # ======================================
    # 5. PERFORMANS METRIKLERI
    # ======================================

    accuracy = np.trace(cm) / cm.sum()

    metrikler = []

    for i, sinif in enumerate(siniflar):

        tp = cm[i, i]

        fp = cm[:, i].sum() - tp

        fn = cm[i, :].sum() - tp

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        metrikler.append({
            "sinif": sinif,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(cm[i, :].sum())
        })

    macro_f1 = np.mean([
        m["f1"] for m in metrikler
    ])

    macro_precision = np.mean([
        m["precision"] for m in metrikler
    ])

    macro_recall = np.mean([
        m["recall"] for m in metrikler
    ])

    print("\nCONFUSION MATRIX:")
    print(siniflar)
    print(cm)

    print("\nSINIF BAZLI METRIKLER")

    for m in metrikler:

        print(
            f'{m["sinif"]:12} | '
            f'Precision: {m["precision"]:.4f} | '
            f'Recall: {m["recall"]:.4f} | '
            f'F1: {m["f1"]:.4f} | '
            f'Sayi: {m["support"]}'
        )

    print("\nGENEL TEST SONUCLARI")

    print("Accuracy:", round(accuracy, 4))

    print(
        "Macro Precision:",
        round(macro_precision, 4)
    )

    print(
        "Macro Recall:",
        round(macro_recall, 4)
    )

    print("Macro F1:", round(macro_f1, 4))


    # ======================================
    # 6. SONUCLARI KAYDET
    # ======================================

    csv_kaydet(
        SONUCLAR / f"{deney}_test_tahminleri.csv",
        kayitlar
    )

    csv_kaydet(
        SONUCLAR / f"{deney}_test_metrikleri.csv",
        metrikler
    )


    # ======================================
    # 7. CONFUSION MATRIX GRAFIGI
    # ======================================

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    im = ax.imshow(
        cm,
        cmap="Blues"
    )

    for i in range(sinif_sayisi):

        for j in range(sinif_sayisi):

            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=14,
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                )
            )

    ax.set_xticks(range(sinif_sayisi))
    ax.set_yticks(range(sinif_sayisi))

    ax.set_xticklabels(siniflar)
    ax.set_yticklabels(siniflar)

    ax.set_xlabel("Tahmin edilen sinif")
    ax.set_ylabel("Gercek sinif")

    ax.set_title(
        f"MobileNetV3 - {sinif_sayisi} Sinif\n"
        f"Test Accuracy: {accuracy:.4f} | "
        f"Macro F1: {macro_f1:.4f}"
    )

    fig.colorbar(im, ax=ax)

    plt.tight_layout()

    plt.savefig(
        SONUCLAR / f"{deney}_confusion_matrix.png",
        dpi=300
    )

    return {
        "model": deney,
        "epoch": int(checkpoint["epoch"]),
        "test_goruntu_sayisi": len(veriler),
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1)
    }


# ==========================================
# 8. IKI MODELI DE TEST ET
# ==========================================

sonuclar = []

sonuclar.append(model_test_et(3))

sonuclar.append(model_test_et(2))

csv_kaydet(
    SONUCLAR / "cnn_test_karsilastirma.csv",
    sonuclar
)

print("\n" + "=" * 60)
print("CNN TEST DEGERLENDIRMESI TAMAMLANDI.")
print("=" * 60)

plt.show()
