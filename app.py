import zipfile
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Vantilatör Hız Kademesi Tahmini", layout="centered")
st.title("Vantilatör Titreşim Analizi ve Hız Tahmini")
st.write("Phyphox uygulamasından aldığınız `.zip` veya `Raw Data.csv` dosyasını yükleyin; sistem frekans analizini (FFT) yapıp vantilatörün hangi hız kademesinde çalıştığını tahmin etsin.")

# 1. Eğitilmiş model paketini yüklüyoruz (cache ile her tıklamada tekrar okumasını önlüyoruz)
@st.cache_resource
def modeli_yukle():
    proje_klasoru = Path(__file__).resolve().parent
    return joblib.load(proje_klasoru / "vantilator_modeli.joblib")

paket = modeli_yukle()
model = paket["model"]
ozellikler = paket["ozellikler"]

# 2. Baskın frekans hesaplama fonksiyonu (veri_seti_olustur.py ile birebir aynı mantık)
def baskin_frekans_bul(sinyal_serisi, tipik_aralik):
    sinyal = sinyal_serisi.to_numpy()
    donusum = np.fft.rfft(sinyal)
    frekanslar = np.fft.rfftfreq(len(sinyal), d=tipik_aralik)
    buyuklukler = np.abs(donusum) / len(sinyal)

    gecerli = frekanslar >= 2.0
    return frekanslar[gecerli][np.argmax(buyuklukler[gecerli])]

# 3. Kullanıcıdan dosya yüklemesini istiyoruz
yuklenen_dosya = st.file_uploader("Sensör verisini yükleyin (.zip veya .csv)", type=["zip", "csv"])

if yuklenen_dosya is not None:
    # Dosya ZIP ise içindeki Raw Data.csv'yi aç, doğrudan CSV ise direkt oku
    if yuklenen_dosya.name.endswith(".zip"):
        with zipfile.ZipFile(yuklenen_dosya) as arsiv:
            with arsiv.open("Raw Data.csv") as f:
                veri = pd.read_csv(f)
    else:
        veri = pd.read_csv(yuklenen_dosya)

    eksenler = [
        "Acceleration x (m/s^2)",
        "Acceleration y (m/s^2)",
        "Acceleration z (m/s^2)",
    ]
    zaman = veri["Time (s)"]
    tipik_aralik = zaman.diff().median()
    maks_zaman = zaman.max()

    # Kayıt 6 saniyeden uzunsa ilk 5 saniyeyi (el dokunmasını) atla, kısaysa baştan al
    baslangic_noktasi = 5.0 if maks_zaman > 6.0 else 0.0
    bitis_noktasi = min(25.0, maks_zaman) if maks_zaman > 6.0 else maks_zaman
    baslangiclar = np.arange(baslangic_noktasi, bitis_noktasi - 1.0, 1.0)

    if len(baslangiclar) == 0:
        st.error("Yüklenen kayıt analiz için çok kısa. Lütfen en az 2-3 saniyelik bir kayıt yükleyin.")
    else:
        pencere_sonuclari = []

        for baslangic in baslangiclar:
            secim = (zaman >= baslangic) & (zaman < baslangic + 1.0)
            bolum = veri.loc[secim, eksenler]
            degisim = bolum - bolum.mean()

            pencere_sonuclari.append({
                "Saniye": f"{baslangic:.0f}-{baslangic + 1:.0f} sn",
                "frekans_x": baskin_frekans_bul(degisim["Acceleration x (m/s^2)"], tipik_aralik),
                "frekans_y": baskin_frekans_bul(degisim["Acceleration y (m/s^2)"], tipik_aralik),
                "frekans_z": baskin_frekans_bul(degisim["Acceleration z (m/s^2)"], tipik_aralik),
            })

        analiz_tablosu = pd.DataFrame(pencere_sonuclari)

        # 4. Kayıtlı model ile saniye saniye tahmin yapıyoruz
        tahminler = model.predict(analiz_tablosu[ozellikler])
        analiz_tablosu["Tahmin Edilen Kademe"] = tahminler

        # En sık tahmin edilen kademeyi (çoğunluk oyunu) ve güven oranını buluyoruz
        en_cok_tahmin = pd.Series(tahminler).mode()[0]
        guven_orani = (tahminler == en_cok_tahmin).mean() * 100

        # 5. Sonuçları ekranda gösteriyoruz
        st.divider()
        col1, col2, col3 = st.columns(3)
        col1.metric("Tahmin Edilen Hız", f"{en_cok_tahmin}. Kademe")
        col2.metric("Model Güveni", f"%{guven_orani:.1f}")
        col3.metric("Ortalama X Frekansı", f"{analiz_tablosu['frekans_x'].mean():.2f} Hz")

        # 6. X Ekseni Frekans Spektrumu (FFT) Grafiği
        st.subheader("X Ekseni Frekans Spektrumu (FFT)")
        tum_temiz = veri.loc[(zaman >= baslangic_noktasi) & (zaman < bitis_noktasi), "Acceleration x (m/s^2)"]
        sinyal_tam = (tum_temiz - tum_temiz.mean()).to_numpy()
        fft_deger = np.abs(np.fft.rfft(sinyal_tam)) / len(sinyal_tam)
        fft_frekans = np.fft.rfftfreq(len(sinyal_tam), d=tipik_aralik)

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(fft_frekans[fft_frekans >= 2.0], fft_deger[fft_frekans >= 2.0], color="#1f77b4")
        ax.set_xlabel("Frekans (Hz)")
        ax.set_ylabel("Titreşim Genliği")
        ax.set_xlim(2, 40)
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        # 7. Detaylı Saniye Bazlı Tablo
        with st.expander("Saniye saniye frekans ve tahmin tablosunu gör"):
            st.dataframe(analiz_tablosu.round(2), use_container_width=True)