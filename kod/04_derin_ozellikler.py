
from pathlib import Path
from collections import Counter
from PIL import Image

import csv
import hashlib
import numpy as np
import torch

from torch import nn
from torchvision import models


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

from proje_yollari import proje_yolu

PROJE = Path(__file__).resolve().parents[1]

SPLIT_CSV = (
    PROJE / "sonuclar" /
    "cucumber_split_v2.csv"
)

MODEL_YOLU = (
    PROJE / "modeller" /
    "mobilenetv3_2_sinif.pth"
)

CIKTI = (
    PROJE / "sonuclar" /
    "derin_ozellikler.npz"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==========================================
# 2. EGITILMIS MODELI YUKLE
# ==========================================

checkpoint = torch.load(
    MODEL_YOLU,
    map_location="cpu",
    weights_only=True
)

# Model ile veri bolmesinin uyumunu kontrol et

split_hash = hashlib.sha256(
    SPLIT_CSV.read_bytes()
).hexdigest()

if split_hash != checkpoint["split_sha256"]:
    raise RuntimeError(
        "Model ve veri bolmesi uyusmuyor."
    )

if checkpoint["classes"] != ["Fresh", "Rotten"]:
    raise RuntimeError(
        "Iki sinifli model bulunamadi."
    )

model = models.mobilenet_v3_large(
    weights=None
)

in_features = model.classifier[-1].in_features

model.classifier[-1] = nn.Linear(
    in_features,
    2
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

# Dropout ve BatchNorm degerlerini sabitle

model.eval()

print("=" * 60)
print("DERIN OZNITELIK CIKARIMI")
print("=" * 60)

print("Cihaz:", DEVICE)
print("Model epoch:", checkpoint["epoch"])

print(
    "Model Validation F1:",
    checkpoint["val_macro_f1"]
)


# ==========================================
# 3. GORUNTU ON ISLEME
# ==========================================

weights = (
    models.MobileNet_V3_Large_Weights
    .IMAGENET1K_V2
)

transform = weights.transforms()


# ==========================================
# 4. VERILERI OKU
# ==========================================

with open(
    SPLIT_CSV,
    encoding="utf-8-sig"
) as f:

    tum_veri = list(csv.DictReader(f))

# Egitim: sadece Fresh ve Rotten
# Dogrulama: uc sinifin tamami
# Test: henuz kullanilmiyor

veriler = [

    v for v in tum_veri

    if (
        v["bolme"] == "train"
        and v["sinif"] in ["Fresh", "Rotten"]
    )

    or v["bolme"] == "val"
]

print("\nToplam analiz edilecek:", len(veriler))

print(
    Counter(
        (v["bolme"], v["sinif"])
        for v in veriler
    )
)


# ==========================================
# 5. DERIN OZNITELIK FONKSIYONU
# ==========================================

def ozellik_cikar(dosya_yolu):

    with Image.open(proje_yolu(dosya_yolu)) as img:

        img = img.convert("RGB")

        x = transform(img)

    x = x.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        # CNN ozellik haritalari
        x = model.features(x)

        # Global average pooling
        x = model.avgpool(x)

        # 960 boyutlu vektor
        x = torch.flatten(x, 1)

        ozellik_960 = x.cpu().numpy()[0]

        # Son siniflandirma katmani haric
        # 1280 boyutlu ara temsil
        x = model.classifier[:-1](x)

        ozellik_1280 = x.cpu().numpy()[0]

    return ozellik_960, ozellik_1280


# ==========================================
# 6. TUM OZNITELIKLERI CIKAR
# ==========================================

X960 = []
X1280 = []

siniflar = []
bolmeler = []
gruplar = []
dosyalar = []

for i, v in enumerate(veriler, start=1):

    f960, f1280 = ozellik_cikar(
        v["dosya_yolu"]
    )

    X960.append(f960)
    X1280.append(f1280)

    siniflar.append(v["sinif"])
    bolmeler.append(v["bolme"])
    gruplar.append(v["guvenli_grup"])
    dosyalar.append(v["dosya_yolu"])

    if i % 20 == 0 or i == len(veriler):

        print(
            f"Islenen: {i}/{len(veriler)}"
        )


X960 = np.stack(X960)
X1280 = np.stack(X1280)

if not np.isfinite(X1280).all():
    raise RuntimeError(
        "Gecersiz oznitelik degeri bulundu."
    )


# ==========================================
# 7. SONUCLARI KAYDET
# ==========================================

np.savez_compressed(

    CIKTI,

    X960=X960,
    X1280=X1280,

    sinif=np.array(siniflar),
    bolme=np.array(bolmeler),
    grup=np.array(gruplar),
    dosya=np.array(dosyalar),

    model_epoch=checkpoint["epoch"],
    split_sha256=split_hash
)

print("\n960 boyutlu matris:", X960.shape)

print("1280 boyutlu matris:", X1280.shape)

print("\nIlk oznitelik vektorunun ilk 10 degeri:")

print(np.round(X1280[0][:10], 4))

print("\nKaydedildi:", CIKTI)

print("Derin oznitelik cikarimi tamamlandi.")

print("Test kumesi kullanilmadi.")
