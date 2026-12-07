
from pathlib import Path
import csv
import math


# ==========================================
# 1. DOSYA YOLLARI
# ==========================================

PROJE = Path(__file__).resolve().parents[1]
SONUCLAR = PROJE / "sonuclar"

GIRDI_CSV = (
    SONUCLAR / "kendi_verim_derin_skorlar.csv"
)

CIKTI_CSV = (
    SONUCLAR / "kendi_verim_karar_destek.csv"
)


# ==========================================
# 2. DENEYSEL PARAMETRELER
# ==========================================

# Bu esikler bilimsel olarak dogrulanmis
# satis uygunlugu sinirlari degildir.

TAZE_ESIK = 0.30
BOZUK_ESIK = 0.80
UZAKLIK_ESIK = 1.00

MAKSIMUM_INDIRIM = 0.20


# ==========================================
# 3. KARAR DESTEK ALGORITMASI
# ==========================================

def karar_ver(skor, uzaklik, ham_skor):

    skor = float(skor)
    uzaklik = float(uzaklik)
    ham_skor = float(ham_skor)

    if not all(
        math.isfinite(v)
        for v in [skor, uzaklik, ham_skor]
    ):
        raise ValueError("Gecersiz model ciktisi.")

    if not 0 <= skor <= 1 or uzaklik < 0:
        raise ValueError("Gecersiz skor veya uzaklik.")

    nedenler = []

    if uzaklik > UZAKLIK_ESIK:
        nedenler.append("Prototip ekseninden uzak")

    if ham_skor < 0 or ham_skor > 1:
        nedenler.append("Ham skor sinir disinda")

    if skor >= BOZUK_ESIK:
        nedenler.append("Bozuk referansina yakin")

    if nedenler:

        return {
            "durum": "Manuel kontrol",
            "aciklama": "; ".join(nedenler),
            "fiyat_senaryosu_mumkun": False
        }

    if skor < TAZE_ESIK:

        return {
            "durum": "Tazeye yakin gorunum",
            "aciklama": "Dusuk bozulma skoru",
            "fiyat_senaryosu_mumkun": True
        }

    return {
        "durum": "Gecis bolgesi",
        "aciklama": "Manuel uygunluk incelemesi gerekli",
        "fiyat_senaryosu_mumkun": True
    }


# ==========================================
# 4. DENEYSEL FIYAT HESAPLAMA
# ==========================================

def fiyat_senaryosu(
    skor,
    uzaklik,
    ham_skor,
    mevcut_fiyat,
    varsayimsal_uygunluk=False
):

    karar = karar_ver(
        skor, uzaklik, ham_skor
    )

    mevcut_fiyat = float(mevcut_fiyat)

    if (
        not math.isfinite(mevcut_fiyat)
        or mevcut_fiyat <= 0
    ):
        raise ValueError("Gecersiz fiyat.")

    # Gercek satis karari verilmez.
    # Yalnizca varsayimsal fiyat simulasyonu.

    if not varsayimsal_uygunluk:
        return None

    if not karar["fiyat_senaryosu_mumkun"]:
        return None

    if skor < TAZE_ESIK:

        indirim = 0.0

    else:

        indirim = MAKSIMUM_INDIRIM * (
            (skor - TAZE_ESIK)
            / (BOZUK_ESIK - TAZE_ESIK)
        )

    yeni_fiyat = mevcut_fiyat * (
        1 - indirim
    )

    return {
        "senaryo_indirim_yuzdesi": round(
            indirim * 100, 2
        ),
        "senaryo_fiyati": round(
            yeni_fiyat, 2
        )
    }


# ==========================================
# 5. KENDI VERIMIZDE KARAR ANALIZI
# ==========================================

def kendi_verimi_degerlendir():

    kayitlar = []

    with open(
        GIRDI_CSV,
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for satir in reader:

            skor = float(
                satir["bozulma_skoru"]
            )

            ham_skor = float(
                satir["ham_skor"]
            )

            uzaklik = float(
                satir["goreli_eksen_uzakligi"]
            )

            karar = karar_ver(
                skor,
                uzaklik,
                ham_skor
            )

            kayit = {
                "gun": satir["gun"],
                "dosya": satir["dosya"],
                "ham_skor": ham_skor,
                "bozulma_skoru": skor,
                "eksen_uzakligi": uzaklik,
                "durum": karar["durum"],
                "aciklama": karar["aciklama"],
                "gercek_fiyat_onerisi": "Yok"
            }

            kayitlar.append(kayit)

            print(
                f'Gun {satir["gun"]:>2} | '
                f'Skor: {skor:.4f} | '
                f'Uzaklik: {uzaklik:.4f} | '
                f'{karar["durum"]}'
            )

    if not kayitlar:
        raise RuntimeError("Veri bulunamadi.")

    with open(
        CIKTI_CSV,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(kayitlar[0].keys())
        )

        writer.writeheader()
        writer.writerows(kayitlar)

    print("\nKaydedildi:", CIKTI_CSV)


# ==========================================
# 6. VARSAYIMSAL FIYAT SENARYOLARI
# ==========================================

def senaryolari_goster():

    print("\n" + "=" * 60)
    print("DENEYSEL FIYAT SENARYOLARI")
    print("=" * 60)

    # Tamamen temsili degerler

    senaryolar = [
        ("A", 0.15, 0.40),
        ("B", 0.40, 0.50),
        ("C", 0.55, 0.60),
        ("D", 0.70, 0.70),
        ("E", 0.90, 0.50),
        ("F", 0.55, 1.80)
    ]

    for isim, skor, uzaklik in senaryolar:

        karar = karar_ver(
            skor, uzaklik, skor
        )

        fiyat = fiyat_senaryosu(
            skor,
            uzaklik,
            skor,
            mevcut_fiyat=100,
            varsayimsal_uygunluk=True
        )

        print(f"\nSenaryo {isim}")
        print("Skor:", skor)
        print("Eksen uzakligi:", uzaklik)
        print("Karar:", karar["durum"])
        print("Aciklama:", karar["aciklama"])

        if fiyat is None:

            print("Fiyat senaryosu olusturulmadi.")

        else:

            print(
                "Indirim (%):",
                fiyat["senaryo_indirim_yuzdesi"]
            )

            print(
                "Senaryo fiyati:",
                fiyat["senaryo_fiyati"],
                "TL"
            )


# ==========================================
# 7. PROGRAMI CALISTIR
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("BOZULMA TEMELLI KARAR DESTEK SISTEMI")
    print("=" * 60)

    kendi_verimi_degerlendir()

    senaryolari_goster()

    print("\nIslem tamamlandi.")
    print("Model ve prototipler degistirilmedi.")
    print("Gercek satis karari verilmedi.")
