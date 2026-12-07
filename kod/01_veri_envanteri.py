
from pathlib import Path
from collections import Counter, defaultdict
import csv
import re


# ==================================================
# 1. DOSYA YOLLARI
# ==================================================

PROJE = Path(__file__).resolve().parents[1]

VERI_SETI = PROJE / "dataset" / "Processed Data"

SONUC_KLASORU = PROJE / "sonuclar"

SONUC_KLASORU.mkdir(
    parents=True,
    exist_ok=True
)

ENVANTER_CSV = SONUC_KLASORU / "veri_envanteri.csv"

OZET_CSV = SONUC_KLASORU / "veri_envanteri_ozet.csv"


# ==================================================
# 2. VERI SETI KONTROLU
# ==================================================

if not VERI_SETI.is_dir():
    raise FileNotFoundError(
        f"Veri seti bulunamadi: {VERI_SETI}"
    )

print("=" * 65)
print("AGRIFRESHNET - VERI SETI ENVANTERI")
print("=" * 65)

print("\nVeri seti:", VERI_SETI)


# Desteklenen goruntu uzantilari
UZANTILAR = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
}


# ==================================================
# 3. KLASOR ADINDAN URUN VE SINIF BILGISINI AL
# ==================================================

def klasor_bilgisi(klasor_adi):

    desen = (
        r"(Semi[\s_-]*Fresh|Fresh|Rotten)"
        r"\s+(.+?)"
        r"(?:\s*\(([^()]*)\))?"
    )

    eslesme = re.fullmatch(
        desen,
        klasor_adi,
        flags=re.IGNORECASE
    )

    if eslesme is None:
        return None

    sinif, urun, gun_araligi = eslesme.groups()

    sinif = sinif.lower()

    if sinif.startswith("semi"):
        sinif = "Semi-Fresh"

    elif sinif == "fresh":
        sinif = "Fresh"

    else:
        sinif = "Rotten"

    return (
        urun.strip(),
        sinif,
        gun_araligi or ""
    )


# ==================================================
# 4. OLASI KAYNAK GORUNTU KIMLIGINI BELIRLE
# ==================================================

def kaynak_bilgisi(dosya):

    isim = dosya.stem

    # aug_0_, aug_1_ gibi on ekleri kontrol et
    eslesme = re.match(
        r"^aug_\d+_",
        isim,
        flags=re.IGNORECASE
    )

    if eslesme:

        kaynak = isim[eslesme.end():]

        return True, kaynak.lower()

    return False, isim.lower()


# ==================================================
# 5. TUM GORUNTULERI INCELE
# ==================================================

kayitlar = []

istatistik = defaultdict(
    lambda: {
        "toplam": 0,
        "aug": 0,
        "aug_olmayan": 0,
        "kaynaklar": set()
    }
)

eslesmeyen_klasorler = set()

ek_dosyalar = []

for dosya in sorted(VERI_SETI.rglob("*")):

    if not dosya.is_file():
        continue

    # Etiket veya metadata icerebilecek dosyalari bul
    if dosya.suffix.lower() in {
        ".csv", ".xlsx", ".json",
        ".txt", ".xml", ".yaml", ".xls"
    }:
        ek_dosyalar.append(str(dosya))

    if dosya.suffix.lower() not in UZANTILAR:
        continue

    bilgi = None
    sinif_klasoru = None

    # Goruntunun ait oldugu sinif klasorunu bul
    for ust in dosya.parents:

        if ust == VERI_SETI:
            break

        bilgi = klasor_bilgisi(ust.name)

        if bilgi is not None:
            sinif_klasoru = ust.name
            break

    if bilgi is None:

        eslesmeyen_klasorler.add(
            str(dosya.parent)
        )

        continue

    urun, sinif, gun_araligi = bilgi

    artirilmis, kaynak = kaynak_bilgisi(dosya)

    # Ayni urundeki olasi kaynak goruntuleri gruplandir
    kaynak_grubu = f"{urun.lower()}|{kaynak}"

    kayitlar.append({
        "dosya_yolu": str(dosya),
        "dosya_adi": dosya.name,
        "urun": urun,
        "sinif": sinif,
        "sinif_klasoru": sinif_klasoru,
        "klasor_gun_araligi": gun_araligi,
        "aug_on_eki_var": artirilmis,
        "olasi_kaynak_grubu": kaynak_grubu
    })

    anahtar = (urun, sinif)

    istatistik[anahtar]["toplam"] += 1

    istatistik[anahtar]["kaynaklar"].add(
        kaynak_grubu
    )

    if artirilmis:
        istatistik[anahtar]["aug"] += 1
    else:
        istatistik[anahtar]["aug_olmayan"] += 1


if not kayitlar:
    raise RuntimeError(
        "Siniflandirilabilir goruntu bulunamadi."
    )


# ==================================================
# 6. AYRINTILI ENVANTERI KAYDET
# ==================================================

with open(
    ENVANTER_CSV,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    yazici = csv.DictWriter(
        f,
        fieldnames=list(kayitlar[0].keys())
    )

    yazici.writeheader()
    yazici.writerows(kayitlar)


# ==================================================
# 7. SINIF BAZLI OZET OLUSTUR
# ==================================================

ozet = []

sinif_sirasi = {
    "Fresh": 0,
    "Semi-Fresh": 1,
    "Rotten": 2
}

print("\nURUN VE SINIF DAGILIMI")
print("-" * 65)

for (urun, sinif), veri in sorted(
    istatistik.items(),
    key=lambda x: (
        x[0][0],
        sinif_sirasi[x[0][1]]
    )
):

    kaynak_sayisi = len(veri["kaynaklar"])

    ozet.append({
        "urun": urun,
        "sinif": sinif,
        "toplam_goruntu": veri["toplam"],
        "aug_on_ekli": veri["aug"],
        "aug_on_eksiz": veri["aug_olmayan"],
        "olasi_kaynak_sayisi": kaynak_sayisi
    })

    print(
        f"{urun:15} "
        f"{sinif:12} "
        f"Toplam: {veri['toplam']:5} "
        f"Aug: {veri['aug']:5} "
        f"Kaynak: {kaynak_sayisi:5}"
    )


with open(
    OZET_CSV,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    yazici = csv.DictWriter(
        f,
        fieldnames=list(ozet[0].keys())
    )

    yazici.writeheader()
    yazici.writerows(ozet)


# ==================================================
# 8. SALATALIK GORUNTULERINI AYRINTILI INCELE
# ==================================================

salatalik = [
    k for k in kayitlar
    if k["urun"].lower() == "cucumber"
]

print("\n")
print("=" * 65)
print("SALATALIK - AYRINTILI INCELEME")
print("=" * 65)

print("\nToplam salatalik goruntusu:", len(salatalik))

for sinif in ["Fresh", "Semi-Fresh", "Rotten"]:

    sinif_kayitlari = [
        k for k in salatalik
        if k["sinif"] == sinif
    ]

    gruplar = Counter(
        k["olasi_kaynak_grubu"]
        for k in sinif_kayitlari
    )

    print("\nSinif:", sinif)

    print("Toplam goruntu:", len(sinif_kayitlari))

    print("Olası kaynak sayisi:", len(gruplar))

    print(
        "Aug on ekli goruntu:",
        sum(k["aug_on_eki_var"] for k in sinif_kayitlari)
    )

    print(
        "Birden fazla goruntu iceren grup:",
        sum(sayi > 1 for sayi in gruplar.values())
    )

    print("\nOrnek dosya adlari:")

    for k in sinif_kayitlari[:8]:
        print(" -", k["dosya_adi"])

    print("\nEn buyuk 5 olasi kaynak grubu:")

    for grup, sayi in gruplar.most_common(5):
        print(f" - {grup}: {sayi} goruntu")


# ==================================================
# 9. SINIFLAR ARASINDA ORTAK KAYNAK KONTROLU
# ==================================================

kaynak_siniflari = defaultdict(set)

for k in kayitlar:

    kaynak_siniflari[
        k["olasi_kaynak_grubu"]
    ].add(k["sinif"])

ortak_gruplar = {
    grup: siniflar

    for grup, siniflar in kaynak_siniflari.items()

    if len(siniflar) > 1
}

print("\n")
print("=" * 65)
print("SINIFLAR ARASI OLASI KAYNAK ORTAKLIGI")
print("=" * 65)

print("Ortak kaynak grubu sayisi:", len(ortak_gruplar))

for grup, siniflar in list(ortak_gruplar.items())[:10]:

    print(grup, ":", sorted(siniflar))


# ==================================================
# 10. RAF OMRU VE METADATA KONTROLU
# ==================================================

print("\n")
print("=" * 65)
print("RAF OMRU VE METADATA KONTROLU")
print("=" * 65)

gun_araliklari = sorted({
    (k["sinif_klasoru"], k["klasor_gun_araligi"])
    for k in salatalik
})

for klasor, aralik in gun_araliklari:

    print(
        klasor,
        "-> Klasor gun bilgisi:",
        aralik or "Bulunamadi"
    )

print("\nOlası metadata dosyalari:")

if ek_dosyalar:

    for dosya in ek_dosyalar[:20]:
        print(" -", dosya)

else:

    print("Ek metadata dosyasi bulunamadi.")


# ==================================================
# 11. GENEL SONUCLAR
# ==================================================

print("\n")
print("=" * 65)
print("GENEL SONUCLAR")
print("=" * 65)

print(
    "Toplam urun cesidi:",
    len({k["urun"] for k in kayitlar})
)

print("Toplam kayitli goruntu:", len(kayitlar))

print(
    "Toplam aug on ekli goruntu:",
    sum(k["aug_on_eki_var"] for k in kayitlar)
)

print(
    "Toplam olasi kaynak grubu:",
    len(kaynak_siniflari)
)

print(
    "Eslesmeyen klasor sayisi:",
    len(eslesmeyen_klasorler)
)

for klasor in sorted(eslesmeyen_klasorler)[:10]:
    print(" -", klasor)

print("\nEnvanter dosyasi:", ENVANTER_CSV)
print("Ozet dosyasi:", OZET_CSV)

print("\nVeri envanteri tamamlandi.")
