
from pathlib import Path
from collections import defaultdict
import csv
import numpy as np

# Dosya yolları
SONUCLAR = Path(__file__).resolve().parents[1] / "sonuclar"

GIRDI = SONUCLAR / "cucumber_split.csv"
CIKTI = SONUCLAR / "cucumber_split_v2.csv"

SINIFLAR = ["Fresh", "Semi-Fresh", "Rotten"]
BOLMELER = ["train", "val", "test"]
ORANLAR = np.array([0.70, 0.15, 0.15])

rng = np.random.default_rng(42)

# Mevcut veri listesini oku
with open(GIRDI, encoding="utf-8-sig") as f:
    veriler = list(csv.DictReader(f))

# Önceden oluşturulan grupları koru
gruplar = defaultdict(list)

for v in veriler:
    gruplar[v["guvenli_grup"]].append(v)

grup_listesi = sorted(gruplar)

# Her gruptaki sınıf sayılarını hesapla
matris = np.array([
    [
        sum(v["sinif"] == s for v in gruplar[g])
        for s in SINIFLAR
    ]
    for g in grup_listesi
])

toplam = matris.sum(axis=0)
hedef = ORANLAR[:, None] * toplam[None, :]

en_iyi_hata = float("inf")
en_iyi_atama = None

# Alternatif grup dağılımlarını değerlendir
for _ in range(100000):

    atama = rng.choice(
        3,
        size=len(grup_listesi),
        p=ORANLAR
    )

    sayilar = np.array([
        matris[atama == b].sum(axis=0)
        for b in range(3)
    ])

    grup_sayilari = np.array([
        (matris[atama == b] > 0).sum(axis=0)
        for b in range(3)
    ])

    # Eğitimde her sınıftan en az 3 grup
    if np.any(grup_sayilari[0] < 3):
        continue

    # Doğrulama ve testte en az 2 grup
    if np.any(grup_sayilari[1:] < 2):
        continue

    # Minimum görüntü sayıları
    if np.any(sayilar[0] < 5):
        continue

    if np.any(sayilar[1:] < 3):
        continue

    hata = np.mean(
        ((sayilar - hedef) / toplam) ** 2
    )

    if hata < en_iyi_hata:
        en_iyi_hata = hata
        en_iyi_atama = atama.copy()

if en_iyi_atama is None:
    raise RuntimeError(
        "Uygun grup dagilimi bulunamadi."
    )

# Yeni bölmeleri ata
for g, b in zip(grup_listesi, en_iyi_atama):
    for v in gruplar[g]:
        v["bolme"] = BOLMELER[b]

# Grup sızıntısı kontrolü
for g, kayitlar in gruplar.items():
    assert len({
        v["bolme"] for v in kayitlar
    }) == 1

# Yeni veri listesini kaydet
with open(
    CIKTI,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(veriler[0].keys())
    )

    writer.writeheader()
    writer.writerows(veriler)

# Sonuçları göster
for b in BOLMELER:

    secilen = [
        v for v in veriler
        if v["bolme"] == b
    ]

    print("\nBOLME:", b)
    print("Toplam goruntu:", len(secilen))

    for s in SINIFLAR:

        alt = [
            v for v in secilen
            if v["sinif"] == s
        ]

        grup_sayisi = len({
            v["guvenli_grup"] for v in alt
        })

        print(
            s,
            "- Goruntu:", len(alt),
            "- Grup:", grup_sayisi
        )

print("\nBolmeler arasi ortak grup: 0")
print("Kaydedildi:", CIKTI)
print("Veri hazirlama tamamlandi.")
