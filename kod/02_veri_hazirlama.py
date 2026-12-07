
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import numpy as np
import csv
import re
import random


# ==========================================
# 1. DOSYA YOLLARI VE AYARLAR
# ==========================================

from proje_yollari import proje_yolu

PROJE = Path(__file__).resolve().parents[1]
SONUCLAR = PROJE / "sonuclar"

ENVANTER = SONUCLAR / "veri_envanteri.csv"
CIKTI = SONUCLAR / "cucumber_split.csv"

SINIFLAR = ["Fresh", "Semi-Fresh", "Rotten"]
BOLMELER = ["train", "val", "test"]

HEDEF_ORANLAR = np.array([0.70, 0.15, 0.15])

SEED = 42

# pHash benzerlik esigi
HASH_ESIGI = 4

random.seed(SEED)


# ==========================================
# 2. ENVANTERI OKU
# ==========================================

with open(
    ENVANTER,
    encoding="utf-8-sig"
) as f:

    tum_veri = list(csv.DictReader(f))


# Yalnizca salatalik ve aug on eksiz dosyalar

veriler = [
    satir for satir in tum_veri

    if satir["urun"].strip().lower() == "cucumber"

    and satir["aug_on_eki_var"].strip().lower() == "false"
]

print("=" * 60)
print("SALATALIK VERI HAZIRLAMA")
print("=" * 60)

print("\nSecilen goruntu sayisi:", len(veriler))

if not veriler:
    raise RuntimeError("Uygun goruntu bulunamadi.")

for sinif in SINIFLAR:

    sayi = sum(
        v["sinif"] == sinif
        for v in veriler
    )

    print(sinif, ":", sayi)


# ==========================================
# 3. GORUNTU BENZERLIGI - pHash
# ==========================================

# DCT donusumu icin kullanilan matris

N = 32

x = np.arange(N)
u = np.arange(N).reshape(-1, 1)

DCT = np.cos(
    np.pi * (2 * x + 1) * u / (2 * N)
)

DCT[0] *= np.sqrt(1 / N)
DCT[1:] *= np.sqrt(2 / N)


def phash(dosya_yolu):

    with Image.open(dosya_yolu) as img:

        img = img.convert("L")

        img = img.resize(
            (32, 32),
            Image.Resampling.LANCZOS
        )

        piksel = np.asarray(
            img,
            dtype=np.float64
        )

    katsayilar = DCT @ piksel @ DCT.T

    dusuk_frekans = katsayilar[:8, :8].flatten()[1:]

    medyan = np.median(dusuk_frekans)

    bitler = dusuk_frekans > medyan

    sonuc = 0

    for bit in bitler:

        sonuc = (sonuc << 1) | int(bit)

    return sonuc


# ==========================================
# 4. GORUNTULERI VE TARIHLERI KONTROL ET
# ==========================================

gecerli_veriler = []
hashler = []
bozuk_dosyalar = []

for v in veriler:

    yol = proje_yolu(v["dosya_yolu"])

    try:

        h = phash(yol)

    except Exception:

        bozuk_dosyalar.append(str(yol))
        continue

    tarih = re.search(
        r"IMG_(\d{8})",
        v["dosya_adi"],
        re.IGNORECASE
    )

    v["cekim_tarihi"] = (
        tarih.group(1) if tarih else ""
    )

    gecerli_veriler.append(v)
    hashler.append(h)

veriler = gecerli_veriler

print("\nOkunabilir goruntu:", len(veriler))

print("Bozuk veya okunamayan:", len(bozuk_dosyalar))

for yol in bozuk_dosyalar:
    print("Okunamadi:", yol)

if not veriler:
    raise RuntimeError("Okunabilir goruntu bulunamadi.")


# ==========================================
# 5. BAGLANTILI GORUNTULERI GRUPLANDIR
# ==========================================

parent = list(range(len(veriler)))


def find(i):

    while parent[i] != i:

        parent[i] = parent[parent[i]]
        i = parent[i]

    return i


def union(a, b):

    a = find(a)
    b = find(b)

    if a != b:
        parent[b] = a


# Ayni kaynak veya tarihteki goruntuleri birlestir

kaynaklar = {}
tarihler = {}

for i, v in enumerate(veriler):

    kaynak = v["olasi_kaynak_grubu"]

    if kaynak in kaynaklar:

        union(i, kaynaklar[kaynak])

    else:

        kaynaklar[kaynak] = i

    # Tarihi bilinmeyenleri ihtiyatli olarak
    # ortak bir grupta tutuyoruz.

    tarih = v["cekim_tarihi"] or "bilinmiyor"

    if tarih in tarihler:

        union(i, tarihler[tarih])

    else:

        tarihler[tarih] = i


# Cok benzer goruntuleri de ayni gruba al

benzer_cift = 0

for i in range(len(veriler)):

    for j in range(i + 1, len(veriler)):

        uzaklik = (
            hashler[i] ^ hashler[j]
        ).bit_count()

        if uzaklik <= HASH_ESIGI:

            union(i, j)

            benzer_cift += 1


# ==========================================
# 6. GRUP ISTATISTIKLERI
# ==========================================

gruplar = defaultdict(list)

for i, v in enumerate(veriler):

    grup = find(i)

    v["guvenli_grup"] = f"grup_{grup}"

    gruplar[grup].append(i)


print("\nFarkli tarih grubu:", len(tarihler))

print(
    "Tarihi belirlenemeyen goruntu:",
    sum(not v["cekim_tarihi"] for v in veriler)
)

print("Benzer goruntu cifti:", benzer_cift)

print("Birlestirme sonrasi grup:", len(gruplar))

print("\nGRUPLAR VE SINIF DAGILIMLARI")

for grup, indeksler in sorted(gruplar.items()):

    dagilim = Counter(
        veriler[i]["sinif"]
        for i in indeksler
    )

    print(
        f"Grup {grup}:",
        len(indeksler),
        "goruntu",
        dict(dagilim)
    )


# ==========================================
# 7. GRUPLU TRAIN / VAL / TEST AYRIMI
# ==========================================

grup_listesi = list(gruplar.keys())

grup_matrisi = np.array([

    [
        sum(
            veriler[i]["sinif"] == sinif

            for i in gruplar[g]
        )

        for sinif in SINIFLAR
    ]

    for g in grup_listesi

])

sinif_toplamlari = grup_matrisi.sum(axis=0)

if np.any(sinif_toplamlari == 0):
    raise RuntimeError("Eksik tazelik sinifi var.")

hedef = (
    HEDEF_ORANLAR[:, None]
    * sinif_toplamlari[None, :]
)

rng = np.random.default_rng(SEED)

en_iyi_hata = float("inf")
en_iyi_atama = None

# Farkli grup dagilimlari dene.
# Goruntu benzerligi olan gruplari bolme.

for _ in range(20000):

    atama = rng.choice(
        3,
        size=len(grup_listesi),
        p=HEDEF_ORANLAR
    )

    sayilar = np.array([

        grup_matrisi[atama == b].sum(axis=0)

        for b in range(3)

    ])

    # Her sinifta en az 5 egitim,
    # 3 dogrulama ve 3 test goruntusu olsun.

    if np.any(sayilar[0] < 5):
        continue

    if np.any(sayilar[1:] < 3):
        continue

    hata = np.mean(
        (
            (sayilar - hedef)
            / sinif_toplamlari
        ) ** 2
    )

    if hata < en_iyi_hata:

        en_iyi_hata = hata

        en_iyi_atama = atama.copy()


if en_iyi_atama is None:

    print("\nUYARI:")

    print(
        "Mevcut gruplarla uygun veri "
        "bolmesi bulunamadi."
    )

    print(
        "Gruplari incelemeden rastgele "
        "goruntu bazli bolme yapilmadi."
    )

    raise SystemExit(1)


# ==========================================
# 8. BOLMELERI KAYDET
# ==========================================

for grup, atama in zip(
    grup_listesi,
    en_iyi_atama
):

    bolme = BOLMELER[atama]

    for i in gruplar[grup]:

        veriler[i]["bolme"] = bolme


# Ayni grubun farkli bolmelere gitmedigini kontrol et

grup_bolmeleri = defaultdict(set)

for v in veriler:

    grup_bolmeleri[
        v["guvenli_grup"]
    ].add(v["bolme"])


sizinti = sum(

    len(bolmeler) > 1

    for bolmeler in grup_bolmeleri.values()

)

assert sizinti == 0, "Grup sizintisi bulundu!"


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


# ==========================================
# 9. SONUCLARI YAZDIR
# ==========================================

print("\n" + "=" * 60)
print("VERI BOLME SONUCLARI")
print("=" * 60)

for bolme in BOLMELER:

    secilen = [
        v for v in veriler

        if v["bolme"] == bolme
    ]

    dagilim = Counter(
        v["sinif"] for v in secilen
    )

    grup_sayisi = len({
        v["guvenli_grup"]
        for v in secilen
    })

    print("\nBolme:", bolme)

    print("Toplam:", len(secilen))

    print(
        "Oran:",
        round(
            100 * len(secilen) / len(veriler),
            2
        ),
        "%"
    )

    print("Grup sayisi:", grup_sayisi)

    for sinif in SINIFLAR:

        print(
            sinif,
            ":",
            dagilim[sinif]
        )


print("\nBolmeler arasi ortak grup:", sizinti)

print("Kaydedildi:", CIKTI)

print("\nVeri hazirlama tamamlandi.")
