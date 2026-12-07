
from pathlib import Path
from collections import Counter
from PIL import Image
import argparse
import csv
import random
import hashlib

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# ==========================================
# 1. AYARLAR
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--sinif",
    type=int,
    choices=[2, 3],
    default=3
)

args = parser.parse_args()

from proje_yollari import proje_yolu

PROJE = Path(__file__).resolve().parents[1]

SPLIT_CSV = PROJE / "sonuclar" / "cucumber_split_v2.csv"

MOD_SAYISI = args.sinif
DENEY = f"mobilenetv3_{MOD_SAYISI}_sinif"

MODEL_YOLU = PROJE / "modeller" / f"{DENEY}.pth"

GECMIS_CSV = (
    PROJE / "sonuclar" /
    f"{DENEY}_egitim_gecmisi.csv"
)

SEED = 42
BATCH_SIZE = 8
EPOCH = 15

if MOD_SAYISI == 3:
    SINIFLAR = ["Fresh", "Semi-Fresh", "Rotten"]
else:
    SINIFLAR = ["Fresh", "Rotten"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA kullanilamiyor.")

torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device("cuda")


# ==========================================
# 2. VERI LISTESI
# ==========================================

with open(SPLIT_CSV, encoding="utf-8-sig") as f:
    veriler = list(csv.DictReader(f))

train_veri = [
    v for v in veriler
    if v["bolme"] == "train"
    and v["sinif"] in SINIFLAR
]

val_veri = [
    v for v in veriler
    if v["bolme"] == "val"
    and v["sinif"] in SINIFLAR
]

print("Deney:", DENEY)
print("Cihaz:", torch.cuda.get_device_name(0))

print("Egitim:", len(train_veri))
print("Dogrulama:", len(val_veri))

print("Egitim sinif dagilimi:")
print(Counter(v["sinif"] for v in train_veri))

print("Dogrulama sinif dagilimi:")
print(Counter(v["sinif"] for v in val_veri))


# ==========================================
# 3. GORUNTU DONUSUMLERI
# ==========================================

weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2

val_transform = weights.transforms()

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    weights.transforms()
])


# ==========================================
# 4. DATASET VE DATALOADER
# ==========================================

class FreshnessDataset(Dataset):

    def __init__(self, records, transform):

        self.records = records
        self.transform = transform

        self.class_to_idx = {
            s: i for i, s in enumerate(SINIFLAR)
        }

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        kayit = self.records[index]

        with Image.open(proje_yolu(kayit["dosya_yolu"])) as img:
            img = img.convert("RGB")
            img = self.transform(img)

        label = self.class_to_idx[kayit["sinif"]]

        return img, label


train_dataset = FreshnessDataset(
    train_veri,
    train_transform
)

val_dataset = FreshnessDataset(
    val_veri,
    val_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


# ==========================================
# 5. SINIF AGIRLIKLARI
# ==========================================

counts = Counter(
    v["sinif"] for v in train_veri
)

class_weights = torch.tensor([

    len(train_veri) /
    (len(SINIFLAR) * counts[s])

    for s in SINIFLAR

], dtype=torch.float32, device=DEVICE)

print("\nSinif agirliklari:")

for s, w in zip(SINIFLAR, class_weights):
    print(s, ":", round(w.item(), 4))

train_criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

val_criterion = nn.CrossEntropyLoss()


# ==========================================
# 6. MOBILENETV3 MODEL
# ==========================================

model = models.mobilenet_v3_large(
    weights=weights
)

# Ozellik katmanlarini ilk asamada dondur
for param in model.features.parameters():
    param.requires_grad = False

# Son katmani sinif sayisina uyarla
in_features = model.classifier[-1].in_features

model.classifier[-1] = nn.Linear(
    in_features,
    len(SINIFLAR)
)

model = model.to(DEVICE)

optimizer = torch.optim.AdamW(
    model.classifier.parameters(),
    lr=0.001,
    weight_decay=0.0001
)


# ==========================================
# 7. METRIKLER
# ==========================================

def macro_f1(cm):

    skorlar = []

    for i in range(len(SINIFLAR)):

        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        payda = 2 * tp + fp + fn

        f1 = (
            2 * tp / payda
            if payda > 0 else 0
        )

        skorlar.append(f1)

    return float(np.mean(skorlar))


def validate():

    model.eval()

    total_loss = 0
    total = 0

    cm = np.zeros(
        (len(SINIFLAR), len(SINIFLAR)),
        dtype=int
    )

    with torch.inference_mode():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = val_criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * len(labels)
            total += len(labels)

            for y, p in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy()
            ):
                cm[y, p] += 1

    accuracy = np.trace(cm) / total

    return (
        total_loss / total,
        float(accuracy),
        macro_f1(cm),
        cm
    )


# ==========================================
# 8. MODEL EGITIMI
# ==========================================

best_f1 = -1.0
best_loss = float("inf")
history = []

for epoch in range(1, EPOCH + 1):

    # 6. epoch: son iki özellik bloğunu aç
    if epoch == 6:

        print("\nInce ayar asamasina geciliyor.")

        for param in model.features[-2:].parameters():
            param.requires_grad = True

        optimizer = torch.optim.AdamW(
            filter(
                lambda p: p.requires_grad,
                model.parameters()
            ),
            lr=0.0001,
            weight_decay=0.0001
        )

    model.train()

    # Dondurulmus bloklarin BatchNorm
    # istatistiklerini de sabit tut
    model.features.eval()

    if epoch >= 6:
        model.features[-2:].train()

    train_loss = 0
    train_weight_sum = 0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        loss = train_criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        batch_weight = class_weights[labels].sum().item()

        train_loss += loss.item() * batch_weight
        train_weight_sum += batch_weight

        train_correct += (
            predictions == labels
        ).sum().item()

        train_total += len(labels)

    train_loss /= train_weight_sum
    train_acc = train_correct / train_total

    val_loss, val_acc, val_f1, cm = validate()

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1
    })

    print(
        f"Epoch {epoch:02d}/{EPOCH} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Val F1: {val_f1:.4f}"
    )

    # En iyi modeli doğrulama F1'e göre sakla
    if (
        val_f1 > best_f1
        or (
            val_f1 == best_f1
            and val_loss < best_loss
        )
    ):

        best_f1 = val_f1
        best_loss = val_loss

        torch.save({

            "architecture": "mobilenet_v3_large",

            "model_state_dict": {
                k: v.detach().cpu()
                for k, v in model.state_dict().items()
            },

            "classes": SINIFLAR,
            "epoch": epoch,
            "val_macro_f1": val_f1,
            "val_loss": val_loss,
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "weights": "IMAGENET1K_V2",

            "split_sha256": hashlib.sha256(
                SPLIT_CSV.read_bytes()
            ).hexdigest()

        }, MODEL_YOLU)

        print("En iyi model kaydedildi.")

    # Eğitim geçmişini her epoch sonunda kaydet
    with open(
        GECMIS_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)


# ==========================================
# 9. SONUCLAR
# ==========================================

print("\nEGITIM TAMAMLANDI")
print("En iyi Validation Macro F1:", best_f1)
print("Model dosyasi:", MODEL_YOLU)
print("Egitim gecmisi:", GECMIS_CSV)

print("\nTest kumesi henuz kullanilmadi.")
