# 🌀 Location-Invariant Fan Speed Classification via Vibration Analysis

An end-to-end machine learning and signal processing project that classifies electric fan operating speeds (Level 1, 2, or 3) with **100% accuracy** using smartphone accelerometer data and Fast Fourier Transform (FFT)—even when the sensor's physical mounting location on the device changes.

---

## 🎯 Project Motivation & Research Question

In industrial predictive maintenance and condition monitoring, a common challenge is that vibration amplitude (intensity) changes significantly depending on where a sensor is mounted on a machine.

This project investigates the following research question:
> *"When a sensor is relocated to a different physical position on a device and vibration intensity (RMS) becomes misleading, can frequency-domain (FFT) features reliably classify the operating speed without accuracy loss?"*

---

## 📊 Data Collection & Experimental Setup

Three-axis accelerometer data (`Acceleration x, y, z`) was recorded at ~100 Hz using the **phyphox** mobile application:

* **Location 1 (`konum1` — 9 Recordings):** Smartphone mounted on the lower front body of the fan, recording three trials (`_01`, `_02`, `_03`) for each speed level (1, 2, and 3).
* **Location 2 (`konum2` — 3 Recordings):** Smartphone relocated to the upper body of the fan, recording unseen test measurements across all three speed levels.
* **Signal Preprocessing:** To eliminate mechanical handling noise at the start and end of recordings, the clean 20-second window between seconds 5 and 25 was segmented into 1-second non-overlapping windows (**240 windows in total**).

---

## 🔬 Signal Processing & Feature Engineering

1. **Time Domain (RMS):** Root Mean Square vibration intensity was computed across all three axes. However, relocating the sensor to the upper body caused Level 3 intensity (`0.09 g`) to drop down to Level 2 levels, introducing strong location dependency.
2. **Frequency Domain (FFT + 2 Hz High-Pass Filter):** Fast Fourier Transform (FFT) was applied to each 1-second window. Low-frequency structural swaying (`< 2 Hz`) was filtered out to isolate the dominant motor rotation frequency across each axis (`frekans_x`, `frekans_y`, `frekans_z`):
   * **Speed Level 1:** ~16.0 Hz
   * **Speed Level 2:** ~19.0 Hz
   * **Speed Level 3:** ~22.0 Hz

---

## 📈 Experimental Results (`RandomForestClassifier`)

To prevent data leakage, train/test splits were performed strictly at the **recording and location block level** rather than random window splitting:

| Feature Set | Scenario A: Same-Location Test (`konum1` split) | Scenario B: Cross-Location Test (`konum1` -> `konum2`) |
| :--- | :---: | :---: |
| **1. RMS Only (Intensity)** | 88.3% | 46.7% |
| **2. RMS + Dominant Frequencies (X, Y, Z)** | 100.0% | 66.7% |
| **3. Dominant Frequencies Only (X, Y, Z)** | **100.0%** | **100.0%** |

**Key Finding:** Removing the location-dependent `RMS` feature (Feature Ablation) improved cross-location generalization on completely unseen sensor positions from **46.7% to 100.0%**.

---

## 📁 Repository Structure

* `veriler/` — Raw smartphone accelerometer recordings exported from phyphox (`.zip`)
* `veri_seti_olustur.py` — ETL and feature extraction pipeline computing FFT and RMS features
* `veri_seti.csv` — Processed dataset containing 240 labeled 1-second windows
* `model_karsilastirma.py` — Experimental evaluation script comparing Scenario A and Scenario B
* `model_kaydet.py` — Script for training and serializing the final Random Forest model
* `vantilator_modeli.joblib` — Serialized production model artifact
* `app.py` — Interactive Streamlit web application for live frequency spectrum analysis and speed prediction
* `requirements.txt` — Python package dependencies
* `README.md` — Project documentation

---

## 🚀 Installation & Usage

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone [https://github.com/hazalbese7/fan-vibration-analysis.git](https://github.com/hazalbese7/fan-vibration-analysis.git)
   cd fan-vibration-analysis
