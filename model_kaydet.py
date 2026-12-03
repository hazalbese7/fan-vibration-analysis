from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

proje_klasoru = Path(__file__).resolve().parent
veri_seti = pd.read_csv(proje_klasoru / "veri_seti.csv")

# Deneylerimizde %100 başarı veren en iyi özellik setini seçiyoruz
ozellikler = ["frekans_x", "frekans_y", "frekans_z"]
X = veri_seti[ozellikler]
y = veri_seti["kademe"]

# Tüm veri setiyle (240 satır) final modelimizi eğitiyoruz
final_model = RandomForestClassifier(random_state=42)
final_model.fit(X, y)

# Modeli ve kullandığı sütun isimlerini tek bir paket halinde kaydediyoruz
model_paketi = {
    "model": final_model,
    "ozellikler": ozellikler,
}

kayit_yolu = proje_klasoru / "vantilator_modeli.joblib"
joblib.dump(model_paketi, kayit_yolu)

print(f"Final model başarıyla kaydedildi: {kayit_yolu.name}")
print(f"Eğitilen toplam örnek sayısı: {len(veri_seti)}")
print(f"Kullanılan özellikler: {ozellikler}")