from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

proje_klasoru = Path(__file__).resolve().parent
veri_seti = pd.read_csv(proje_klasoru / "veri_seti.csv")

# 1. Ortalama değerler tablosu
print("--- KONUM VE KADEMELERE GÖRE ORTALAMA DEĞERLER ---")
ozet = veri_seti.groupby(["konum", "kademe"])[["rms", "frekans_x", "frekans_y", "frekans_z"]].mean()
print(ozet.round(2))

# Senaryo A için veri bölme (konum1 içinde: _01 ve _02 eğitim -> _03 test)
konum1_veri = veri_seti[veri_seti["konum"] == "konum1"]
test_maskesi = konum1_veri["kayit_adi"].str.endswith("_03")
egitim_a = konum1_veri[~test_maskesi]
test_a = konum1_veri[test_maskesi]

# Senaryo B için veri bölme (konum1 eğitim -> konum2 test)
egitim_b = veri_seti[veri_seti["konum"] == "konum1"]
test_b = veri_seti[veri_seti["konum"] == "konum2"]

deneyler = {
    "1. Sadece RMS": ["rms"],
    "2. RMS + Frekanslar (X,Y,Z)": ["rms", "frekans_x", "frekans_y", "frekans_z"],
    "3. Sadece Frekanslar (X,Y,Z)": ["frekans_x", "frekans_y", "frekans_z"],
}

print("\n--- SENARYO A: AYNI KONUMDA YENİ KAYIT TESTİ ---")
for deney_adi, sutunlar in deneyler.items():
    model = RandomForestClassifier(random_state=42)
    model.fit(egitim_a[sutunlar], egitim_a["kademe"])
    tahmin = model.predict(test_a[sutunlar])
    print(f"{deney_adi:<30} -> Doğruluk: %{accuracy_score(test_a['kademe'], tahmin) * 100:.1f}")

print("\n--- SENARYO B: FARKLI KONUM TESTİ (ARAŞTIRMA SORUSU) ---")
for deney_adi, sutunlar in deneyler.items():
    model = RandomForestClassifier(random_state=42)
    model.fit(egitim_b[sutunlar], egitim_b["kademe"])
    tahmin = model.predict(test_b[sutunlar])
    print(f"{deney_adi:<30} -> Doğruluk: %{accuracy_score(test_b['kademe'], tahmin) * 100:.1f}")