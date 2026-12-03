# 🌀 Vantilatör Titreşim Analizi ve Konumdan Bağımsız Hız Kademesi Tahmini

Akıllı telefon ivmeölçer (accelerometer) sensör verileri ve sinyal işleme (FFT) teknikleri kullanılarak, sensörün cihaz üzerindeki konumu değişse bile vantilatörün çalışma hız kademesini (1, 2 veya 3) **%100 doğrulukla** tahmin eden uçtan uca makine öğrenmesi projesi.

---

## 🎯 Proje Amacı ve Araştırma Sorusu

Endüstriyel kestirimci bakım (predictive maintenance) ve durum izleme sistemlerinde en temel sorunlardan biri, sensörün makine üzerindeki montaj noktası değiştiğinde titreşim genliğinin (şiddetinin) de değişmesidir.

Bu projede şu araştırma sorusuna yanıt aranmıştır:
> *"Sensörün cihaz üzerindeki fiziksel konumu değiştiğinde ve titreşim şiddeti (RMS) yanıltıcı hale geldiğinde, frekans uzayı (FFT) özellikleri kullanılarak hız kademesi hatasız tahmin edilebilir mi?"*

---

## 📊 Veri Toplama ve Deney Düzeneği

Veriler, **phyphox** mobil uygulaması aracılığıyla ~100 Hz örnekleme hızında 3 eksenli ivmeölçer (`Acceleration x, y, z`) kullanılarak toplanmıştır:

* **Konum 1 (`konum1` — 9 Kayıt):** Telefon alt ön gövdeye sabitlenerek 1., 2. ve 3. kademeler için üçer tekrar (`_01`, `_02`, `_03`) ölçüm alınmıştır.
* **Konum 2 (`konum2` — 3 Kayıt):** Telefon gövdenin üst bölümüne taşınarak her kademe için yeni ölçümler alınmıştır.
* **Sinyal Ön İşleme:** Kayıt başı ve sonundaki mekanik dokunma gürültülerini temizlemek için 5–25. saniyeler arasındaki 20 saniyelik temiz aralık 1'er saniyelik pencerelere bölünmüştür (**Toplam 240 pencere**).

---

## 🔬 Sinyal İşleme ve Özellik Mühendisliği (Feature Engineering)

1. **Zaman Uzayı (RMS):** Üç eksendeki toplam titreşim şiddeti hesaplanmıştır. Ancak telefon üst konuma taşındığında 3. kademe şiddetinin (`0.09 g`) 2. kademe seviyesine düştüğü ve konum bağımlılığı yarattığı gözlemlenmiştir.
2. **Frekans Uzayı (FFT + 2 Hz Yüksek Geçiren Filtre):** Hızlı Fourier Dönüşümü (Fast Fourier Transform) uygulanarak gövdenin düşük frekanslı mekanik sallanması (`< 2 Hz`) filtrelenmiş ve her eksenin baskın motor dönüş frekansı (`frekans_x`, `frekans_y`, `frekans_z`) çıkarılmıştır:
   * **1. Kademe:** ~16.0 Hz
   * **2. Kademe:** ~19.0 Hz
   * **3. Kademe:** ~22.0 Hz

---

## 📈 Deney Sonuçları (`RandomForestClassifier`)

Veri sızıntısını (data leakage) önlemek amacıyla eğitim ve test ayrımları pencere bazlı değil, **kayıt ve konum blokları** bazında yapılmıştır:

| Özellik Seti | Senaryo A: Aynı Konum Testi (`konum1` içi) | Senaryo B: Farklı Konum Testi (`konum1` -> `konum2`) |
| :--- | :---: | :---: |
| **1. Sadece RMS (Şiddet)** | %88.3 | %46.7 |
| **2. RMS + Frekanslar (X, Y, Z)** | %100.0 | %66.7 |
| **3. Sadece Frekanslar (X, Y, Z)** | **%100.0** | **%100.0** |

**Temel Bulgu:** Yanıltıcı konum bağımlılığı taşıyan `RMS` özelliğinin modelden çıkarılması (Feature Ablation), hiç görülmemiş yeni bir sensör konumunda doğruluk oranını **%46.7'den %100.0'a** yükseltmiştir.

---

## 📁 Proje Dosya Yapısı

* `veriler/` — Phyphox ham sensör kayıtları (.zip)
* `veri_seti_olustur.py` — Ham sinyallerden FFT ve RMS özellikleri çıkaran ETL boru hattı
* `veri_seti.csv` — 240 pencerelik işlenmiş özellik veri seti
* `model_karsilastirma.py` — Senaryo A ve Senaryo B deneylerini yürüten karşılaştırma betiği
* `model_kaydet.py` — Final Random Forest modelini paketleyen betik
* `vantilator_modeli.joblib` — Eğitilmiş final model paketi
* `app.py` — Streamlit tabanlı etkileşimli web uygulaması
* `requirements.txt` — Gerekli Python kütüphaneleri
* `README.md` — Proje dokümantasyonu

---

## 🚀 Kurulum ve Çalıştırma

1. Depoyu indirin ve proje klasörüne girin:
   `git clone https://github.com/hazalbese7/vantilator-titresim-analizi.git`
   `cd vantilator-titresim-analizi`
2. Gerekli kütüphaneleri yükleyin:
   `pip install -r requirements.txt`
3. Web arayüzünü başlatın:
   `streamlit run app.py`