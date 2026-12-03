import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

proje_klasoru = Path(__file__).resolve().parent
veriler_klasoru = proje_klasoru / "veriler"

eksenler = [
    "Acceleration x (m/s^2)",
    "Acceleration y (m/s^2)",
    "Acceleration z (m/s^2)",
]

pencere_suresi = 1.0
baslangiclar = np.arange(5, 25, pencere_suresi)
tum_satirlar = []

def baskin_frekans_bul(sinyal_serisi, tipik_aralik):
    sinyal = sinyal_serisi.to_numpy()
    donusum = np.fft.rfft(sinyal)
    frekanslar = np.fft.rfftfreq(len(sinyal), d=tipik_aralik)
    buyuklukler = np.abs(donusum) / len(sinyal)
    
    gecerli = frekanslar >= 2.0
    return frekanslar[gecerli][np.argmax(buyuklukler[gecerli])]

for zip_yolu in sorted(veriler_klasoru.glob("*.zip")):
    dosya_adi = zip_yolu.stem

    if dosya_adi.startswith("konum2"):
        konum = "konum2"
        kademe = int(dosya_adi.split("kademe")[1])
    else:
        konum = "konum1"
        kademe = int(dosya_adi.split("_")[0].replace("kademe", ""))

    with zipfile.ZipFile(zip_yolu) as arsiv:
        with arsiv.open("Raw Data.csv") as dosya:
            veri = pd.read_csv(dosya)

    zaman = veri["Time (s)"]
    tipik_aralik = zaman.diff().median()

    for baslangic in baslangiclar:
        bitis = baslangic + pencere_suresi
        secim = (zaman >= baslangic) & (zaman < bitis)
        bolum = veri.loc[secim, eksenler]

        degisim = bolum - bolum.mean()
        rms = ((degisim ** 2).sum(axis=1).mean()) ** 0.5

        frekans_x = baskin_frekans_bul(degisim["Acceleration x (m/s^2)"], tipik_aralik)
        frekans_y = baskin_frekans_bul(degisim["Acceleration y (m/s^2)"], tipik_aralik)
        frekans_z = baskin_frekans_bul(degisim["Acceleration z (m/s^2)"], tipik_aralik)

        tum_satirlar.append({
            "kayit_adi": dosya_adi,
            "konum": konum,
            "kademe": kademe,
            "pencere_baslangic": baslangic,
            "rms": rms,
            "frekans_x": frekans_x,
            "frekans_y": frekans_y,
            "frekans_z": frekans_z,
        })

veri_seti = pd.DataFrame(tum_satirlar)
veri_seti.to_csv(proje_klasoru / "veri_seti.csv", index=False, encoding="utf-8-sig")
print("Güncel veri seti oluşturuldu! Boyut:", veri_seti.shape)
print(veri_seti.head())