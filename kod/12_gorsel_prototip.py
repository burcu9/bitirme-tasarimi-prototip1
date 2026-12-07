"""Salatalık için deneysel görsel bozulma ve fiyatlama prototipi.

Mevcut model, prototipler ve 11_karar_destek.py salt okunur kullanılır.
Gerçek satış veya gıda güvenliği kararı vermez.
"""
from pathlib import Path
import csv
import hashlib
import importlib
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import torch
from torchvision import models
from PIL import Image, ImageTk

from proje_yollari import proje_yolu

PROJE = Path(__file__).resolve().parents[1]
MODEL = PROJE / "modeller" / "mobilenetv3_2_sinif.pth"
PROTOTIP = PROJE / "modeller" / "nihai_prototipler_960.npz"
REFERANS = PROJE / "sonuclar" / "kendi_verim_derin_skorlar.csv"
SPLIT = PROJE / "sonuclar" / "cucumber_split_v2.csv"

# Sayı ile başlayan dosyayı importlib üzerinden içe aktarır.
karar_modulu = importlib.import_module("11_karar_destek")


def sha256(dosya):
    h = hashlib.sha256()
    with dosya.open("rb") as f:
        for parca in iter(lambda: f.read(1024 * 1024), b""):
            h.update(parca)
    return h.hexdigest()


class AnalizMotoru:
    def __init__(self):
        self.cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for dosya in (MODEL, PROTOTIP):
            if not dosya.is_file():
                raise FileNotFoundError(dosya)

        # Önceden eğitilmiş yerel model; yeniden ağırlık indirilmez.
        checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
        self.model = models.mobilenet_v3_large(weights=None)
        giris = self.model.classifier[-1].in_features
        self.model.classifier[-1] = torch.nn.Linear(giris, 2)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.cihaz).eval()
        self.transform = models.MobileNet_V3_Large_Weights.DEFAULT.transforms()

        with np.load(PROTOTIP, allow_pickle=False) as p:
            self.mu_F = np.asarray(p["mu_F"], dtype=np.float64).reshape(-1)
            self.mu_R = np.asarray(p["mu_R"], dtype=np.float64).reshape(-1)
            # Kaydedilmiş dosya kimlikleri varsa aynı deney olduğunu doğrula.
            for anahtar, dosya in (("model_sha256", MODEL), ("split_sha256", SPLIT)):
                if anahtar in p.files:
                    beklenen = p[anahtar].item()
                    if isinstance(beklenen, bytes):
                        beklenen = beklenen.decode("ascii")
                    if sha256(dosya) != str(beklenen).strip().lower():
                        raise ValueError(f"Dosya kimliği eşleşmiyor: {dosya.name}")

        if self.mu_F.shape != (960,) or self.mu_R.shape != (960,):
            raise ValueError("Prototip boyutu 960 olmalı.")
        if not (np.isfinite(self.mu_F).all() and np.isfinite(self.mu_R).all()):
            raise ValueError("Prototip değerleri geçersiz.")
        self.eksen = self.mu_R - self.mu_F
        self.eksen_norm = float(np.linalg.norm(self.eksen))
        if self.eksen_norm <= 0:
            raise ValueError("Prototip ekseni geçersiz.")

    def analiz(self, resim):
        x = self.transform(resim.convert("RGB")).unsqueeze(0).to(self.cihaz)
        with torch.inference_mode():
            z = self.model.features(x)
            z = self.model.avgpool(z)
            z = torch.flatten(z, 1).cpu().numpy()[0].astype(np.float64)
        if z.shape != (960,) or not np.isfinite(z).all():
            raise ValueError("Derin öznitelik vektörü geçersiz.")

        # 07 ve 10 numaralı deneylerdeki 960 boyutlu izdüşüm hesabı.
        ham = float(np.dot(z - self.mu_F, self.eksen) / np.dot(self.eksen, self.eksen))
        skor = float(np.clip(ham, 0, 1))
        izdusum = self.mu_F + ham * self.eksen
        uzaklik = float(np.linalg.norm(z - izdusum) / self.eksen_norm)
        return skor, uzaklik, ham

    def referans_kontrolu(self):
        # Yeni arayüzün önceki deneyle aynı sayıları ürettiğini sınar.
        # Bu kontrol yeniden eğitim veya yeni bağımsız test değildir.
        with REFERANS.open(encoding="utf-8-sig", newline="") as f:
            satirlar = list(csv.DictReader(f))
        if not satirlar:
            raise ValueError("Referans CSV boş.")
        kontrol = 0
        for i in sorted({0, len(satirlar) // 2, len(satirlar) - 1}):
            satir = satirlar[i]
            yol = proje_yolu(satir["dosya"])
            if not yol.is_file():
                raise FileNotFoundError(f"Referans görüntüsü bulunamadı: {yol}")
            with Image.open(yol) as im:
                gercek = self.analiz(im)
            beklenen = tuple(float(satir[k]) for k in (
                "bozulma_skoru", "goreli_eksen_uzakligi", "ham_skor"))
            if not all(math.isclose(a, b, rel_tol=0, abs_tol=0.002)
                       for a, b in zip(gercek, beklenen)):
                raise ValueError(f"Önceki deneyle sayısal uyumsuzluk: {yol.name}\n"
                                 f"Yeni: {gercek}\nÖnceki: {beklenen}")
            kontrol += 1
        return kontrol


SENARYOLAR = {
    "A — Tazeye yakın": (0.15, 0.40),
    "B — Geçiş bölgesi": (0.40, 0.50),
    "C — Geçiş bölgesi": (0.55, 0.60),
    "D — Geçiş bölgesi": (0.70, 0.70),
    "E — Yüksek skor": (0.90, 0.50),
    "F — Yüksek eksen uzaklığı": (0.55, 1.80),
}


def fiyat_metni(degerler, fiyat, varsayim):
    if degerler is None:
        return "Önce bir görüntü analiz et."
    if not varsayim:
        return "Fiyat senaryosu için varsayımsal uygunluk kutusunu işaretle."
    try:
        sonuc = karar_modulu.fiyat_senaryosu(
            *degerler, mevcut_fiyat=float(fiyat.replace(",", ".")),
            varsayimsal_uygunluk=True)
    except (ValueError, TypeError):
        return "Geçerli ve pozitif bir fiyat gir."
    if sonuc is None:
        return "Manuel kontrol — fiyat senaryosu oluşturulmadı."
    return (f"Deneysel indirim: %{sonuc['senaryo_indirim_yuzdesi']:.2f}\n"
            f"Senaryo fiyatı: {sonuc['senaryo_fiyati']:.2f} TL")


class Uygulama:
    def __init__(self, root, motor, kontrol):
        self.root, self.motor = root, motor
        self.degerler = None
        self.onizleme = None
        root.title("Tazelik Analizi | Bitirme Tasarımı Prototipi")
        root.geometry("1000x680")
        root.minsize(850, 620)
        ana = ttk.Frame(root, padding=18)
        ana.pack(fill="both", expand=True)
        ttk.Label(ana, text="Görsel tazelik ve fiyatlama karar desteği",
                  font=("Segoe UI", 19, "bold")).pack(anchor="w")
        ttk.Label(ana, text=f"Salatalık pilotu  •  MobileNetV3-Large  •  960 öznitelik  •  {motor.cihaz}",
                  font=("Segoe UI", 10)).pack(anchor="w", pady=(3, 4))
        ttk.Label(ana, text=f"Önceki deneyle sayısal uyum: {kontrol}/{kontrol} referans görüntüsü").pack(anchor="w")
        ttk.Separator(ana).pack(fill="x", pady=10)

        sekmeler = ttk.Notebook(ana)
        sekmeler.pack(fill="both", expand=True)
        goruntu = ttk.Frame(sekmeler, padding=14)
        senaryo = ttk.Frame(sekmeler, padding=18)
        sekmeler.add(goruntu, text="Görüntü analizi")
        sekmeler.add(senaryo, text="Temsili fiyat senaryoları")
        goruntu.columnconfigure(0, weight=1)
        goruntu.columnconfigure(1, weight=1)
        goruntu.rowconfigure(0, weight=1)
        sol = ttk.Frame(goruntu, padding=8)
        sol.grid(row=0, column=0, sticky="nsew")
        sag = ttk.Frame(goruntu, padding=8)
        sag.grid(row=0, column=1, sticky="nsew")
        ttk.Button(sol, text="Salatalık görüntüsü seç ve analiz et", command=self.sec).pack(fill="x")
        self.resim = ttk.Label(sol, text="Henüz görüntü seçilmedi.", anchor="center")
        self.resim.pack(fill="both", expand=True, pady=10)
        self.dosya_adi = ttk.Label(sol, text="", wraplength=350)
        self.dosya_adi.pack(anchor="w")

        ttk.Label(sag, text="Model çıktıları", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        self.skor = tk.StringVar(value="—")
        ttk.Label(sag, text="Bozulmaya yakınlık skoru (0–1)").pack(anchor="w", pady=(8, 0))
        ttk.Label(sag, textvariable=self.skor, font=("Segoe UI", 27, "bold")).pack(anchor="w")
        self.cubuk = ttk.Progressbar(sag, maximum=1, mode="determinate")
        self.cubuk.pack(fill="x", pady=(0, 6))
        self.detay = tk.StringVar(value="Ham skor: —\nGöreli eksen uzaklığı: —")
        ttk.Label(sag, textvariable=self.detay, justify="left").pack(anchor="w")
        self.karar = tk.StringVar(value="Karar: —")
        ttk.Label(sag, textvariable=self.karar, font=("Segoe UI", 12, "bold"), wraplength=350).pack(anchor="w", pady=(9, 4))
        self.aciklama = tk.StringVar(value="")
        ttk.Label(sag, textvariable=self.aciklama, wraplength=350).pack(anchor="w")
        ttk.Separator(sag).pack(fill="x", pady=9)
        self.goruntu_fiyat_metni = self.fiyat_paneli(sag, lambda: self.degerler)

        ttk.Label(senaryo, text="Deneysel fiyatlama algoritması", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(senaryo, text="Buradaki skorlar görüntüden üretilmez; altı temsili senaryo kullanılır.", wraplength=730).pack(anchor="w", pady=6)
        self.senaryo = tk.StringVar(value=list(SENARYOLAR)[2])
        ttk.Combobox(senaryo, textvariable=self.senaryo, values=list(SENARYOLAR), state="readonly", width=35).pack(anchor="w", pady=5)
        self.senaryo_detay = tk.StringVar()
        ttk.Label(senaryo, textvariable=self.senaryo_detay, justify="left", wraplength=730).pack(anchor="w", pady=8)
        self.senaryo.trace_add("write", lambda *_: self.senaryo_guncelle())
        self.senaryo_guncelle()
        ttk.Separator(senaryo).pack(fill="x", pady=10)
        self.senaryo_fiyat_metni = self.fiyat_paneli(senaryo, self.senaryo_degerleri)

        ttk.Label(ana, text="Araştırma prototipidir. Skor, gıda güvenliği veya kalan raf ömrü ölçümü değildir. Gerçek satış kararı verilmez.",
                  wraplength=900, justify="left").pack(anchor="w", pady=(10, 0))

    def fiyat_paneli(self, parent, deger_al):
        ttk.Label(parent, text="Varsayımsal fiyat hesabı", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        satir = ttk.Frame(parent)
        satir.pack(anchor="w", pady=4)
        ttk.Label(satir, text="Mevcut fiyat (TL): ").pack(side="left")
        fiyat = tk.StringVar(value="100")
        ttk.Entry(satir, textvariable=fiyat, width=12).pack(side="left")
        varsayim = tk.BooleanVar(value=False)
        ttk.Checkbutton(parent, variable=varsayim, text="Bağımsız uygunluk onayını yalnızca varsay.").pack(anchor="w", pady=2)
        metin = tk.StringVar(value="Henüz hesaplanmadı.")
        ttk.Button(parent, text="Deneysel fiyatı hesapla", command=lambda: metin.set(fiyat_metni(deger_al(), fiyat.get(), varsayim.get()))).pack(anchor="w", pady=5)
        ttk.Label(parent, textvariable=metin, wraplength=350, justify="left").pack(anchor="w")
        # Girdi değişince eski sonuç ekranda kalmasın.
        fiyat.trace_add("write", lambda *_: metin.set("Yeniden hesapla."))
        varsayim.trace_add("write", lambda *_: metin.set("Yeniden hesapla."))
        return metin

    def senaryo_degerleri(self):
        s, u = SENARYOLAR[self.senaryo.get()]
        return s, u, s

    def senaryo_guncelle(self):
        s, u, h = self.senaryo_degerleri()
        k = karar_modulu.karar_ver(s, u, h)
        self.senaryo_detay.set(f"Skor: {s:.2f}   |   Eksen uzaklığı: {u:.2f}\nKarar: {k['durum']}\n{k['aciklama']}")
        if hasattr(self, "senaryo_fiyat_metni"):
            self.senaryo_fiyat_metni.set("Yeniden hesapla.")

    def sec(self):
        yol = filedialog.askopenfilename(title="Salatalık görüntüsü seç",
                                        filetypes=[("Görüntüler", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tüm dosyalar", "*.*")])
        if not yol:
            return
        # Yeni görüntü seçilince önceki analiz ve fiyat çıktıları temizlenir.
        self.degerler = None
        self.skor.set("—")
        self.cubuk["value"] = 0
        self.detay.set("Ham skor: —\nGöreli eksen uzaklığı: —")
        self.karar.set("Karar: —")
        self.aciklama.set("")
        self.goruntu_fiyat_metni.set("Yeniden hesapla.")
        self.resim.configure(image="", text="Görüntü analiz ediliyor…")
        self.dosya_adi.configure(text=Path(yol).name)
        try:
            with Image.open(yol) as im:
                rgb = im.convert("RGB")
            goster = rgb.copy()
            goster.thumbnail((370, 360))
            self.onizleme = ImageTk.PhotoImage(goster)
            self.resim.configure(image=self.onizleme, text="")
            skor, uzaklik, ham = self.motor.analiz(rgb)
            sonuc = karar_modulu.karar_ver(skor, uzaklik, ham)
            self.degerler = (skor, uzaklik, ham)
            self.skor.set(f"{skor:.4f}")
            self.cubuk["value"] = skor
            self.detay.set(f"Ham skor: {ham:.4f}\nGöreli eksen uzaklığı: {uzaklik:.4f}")
            self.karar.set(f"Karar: {sonuc['durum']}")
            self.aciklama.set(sonuc["aciklama"])
        except Exception as e:
            self.resim.configure(image="", text="Analiz başarısız.")
            messagebox.showerror("Analiz hatası", str(e))


def main():
    root = tk.Tk()
    root.withdraw()
    try:
        motor = AnalizMotoru()
        kontrol = motor.referans_kontrolu()
        Uygulama(root, motor, kontrol)
    except Exception as e:
        messagebox.showerror("Prototip başlatılamadı", str(e))
        root.destroy()
        raise
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
