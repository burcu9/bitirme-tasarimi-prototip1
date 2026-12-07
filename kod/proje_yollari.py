from pathlib import Path, PureWindowsPath

PROJE = Path(__file__).resolve().parents[1]

def proje_yolu(yol):
    yol = str(yol)
    eski = PureWindowsPath(yol)
    eski_kok = PureWindowsPath(r"C:\Bitirme")

    if eski.is_relative_to(eski_kok):
        parcalar = eski.relative_to(eski_kok).parts
        if parcalar and parcalar[0] in ("dataset", "kendi_verim"):
            return PROJE.joinpath(*parcalar)

    return PROJE / Path(yol)
