<div align="center">

# FUSI DATA PENGINDERAAN JAUH DAN PARAMETER CUACA IN SITU UNTUK PREDIKSI KERENTANAN PANGAN TERHADAP ANOMALI IKLIM

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Scikit--Learn%20%7C%20PyTorch-orange)](https://pytorch.org/)
[![SDG 2](https://img.shields.io/badge/SDG-2%3A%20Zero%20Hunger-D39F2A)](https://sdgs.un.org/goals/goal2)
[![SDG 13](https://img.shields.io/badge/SDG-13%3A%20Climate%20Action-48783E)](https://sdgs.un.org/goals/goal13)

</div>


**Demo Online:** [https://agroclimate-yield-predictor-production.up.railway.app](https://agroclimate-yield-predictor-production.up.railway.app)  
**SDG Fokus:** SDG 2 (*Zero Hunger* — Target 2.4) & SDG 13 (*Climate Action* — Target 13.1)

Repositori ini memuat rangkaian eksperimen *machine learning* dan prototipe aplikasi web prediksi hasil panen (`tons/ha`) serta simulasi kerentanan terhadap anomali iklim. Seluruh pengembangan disusun mengikuti siklus **L-M-O-P** (*Learning Problem, Model Design, Optimization, Predict & Evaluate*).

**Tim Penyusun (Teknologi Rekayasa Perangkat Lunak — Politeknik Negeri Madiun):**
* Dheandra Khairunnisa Pambudi (`244311009`)
* Dzakwan Daris Fakhruddin (`244311011`)

---

## RINGKASAN HASIL EVALUASI (TEST SET)

Tiga keluarga model (**Baseline Ridge Regression**, **Advanced XGBoost Regressor**, dan **Deep Learning MLP**) dievaluasi secara independen pada tiga dataset agroklimat dengan target terstandardisasi dalam satuan **ton/ha**:

| Dataset | Sumber & Ukuran Bersih | Model Terpilih | Test RMSE | Test MAE | Test R² |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Dataset 1** (Makro Nasional) | `yield_df.csv` (25.932 baris) | **XGBoost (Tuned)** | `1,2390` | `0,6319` | `0,9799` |
| **Dataset 2** (Manajemen Lahan) | `crop_yield.csv` (999.769 baris) | **Ridge Regression (Tuned)** | `0,5005` | `0,3994` | `0,9128` |
| **Dataset 3** (Sensor Presisi) | `crop_yield_dataset.csv` (10.000 baris) | **Ridge Regression (Tuned)** | `5,0142` | `4,0359` | `0,9826` |

---

## STRUKTUR REPOSITORI

```text
DataScience-ProjectUAS/
├── backend/                     # API inferensi FastAPI & auto-routing skema
│   ├── main.py
│   └── predictor.py
├── frontend/                    # Antarmuka web (HTML/CSS/JS + Driver.js tour)
│   ├── css/styles.css
│   ├── js/app.js
│   └── index.html
├── data/
│   ├── raw/                     # Dataset mentah dari Kaggle
│   ├── processed_data/          # Fitted ColumnTransformer (*.pkl)
│   └── test-app/                # Contoh CSV skenario (normal, rainy, drought, extreme_temp)
├── models/                      # Artefak model pemenang (*.pkl)
├── docs/
│   ├── eda_plots/               # Visualisasi EDA, tuning, dan evaluasi Test Set
│   ├── eval_results/            # Rekapitulasi metrik evaluasi (CSV)
│   ├── 09_LAMPIRAN_B.md         # Formulir pengajuan ide Checkpoint 1
│   ├── 09_minggu9.md            # Panduan capaian awal
│   └── Laporan_Proyek_ML_LMOP.md # Laporan lengkap proyek (Bab 0–10)
├── notebook/                    # Seluruh notebook eksperimen L-M-O-P
├── Dockerfile                   # Konfigurasi container deployment (port 7860)
├── requirements.txt             # Dependensi backend & inferensi
└── readme.md
```

---

## NOTEBOOK EKSPERIMEN (SIKLUS L-M-O-P)

* [notebook/01_learning_problem_eda.ipynb](notebook/01_learning_problem_eda.ipynb) — Audit kualitas data awal, statistik deskriptif, distribusi target, dan korelasi fitur agroklimat.
* [notebook/02_data_preparation.ipynb](notebook/02_data_preparation.ipynb) — Pembersihan data, rekayasa fitur `Rainfall_Temp_Interaction`, transformasi (`StandardScaler` & `OneHotEncoder`), serta pembagian 70:15:15 (`random_state=42`).
* [notebook/03_model_design_baseline_ml.ipynb](notebook/03_model_design_baseline_ml.ipynb) — Perancangan dan evaluasi awal model baseline (*Linear Regression*).
* [notebook/03_model_design_advanced_ml.ipynb](notebook/03_model_design_advanced_ml.ipynb) — Perancangan dan evaluasi awal model *XGBoost Regressor*.
* [notebook/04_deep_learning_design.ipynb](notebook/04_deep_learning_design.ipynb) — Perancangan arsitektur *Multilayer Perceptron* (Dense 128–64, BatchNorm, ReLU, Dropout).
* [notebook/04_tuning_baseline_ml.ipynb](notebook/04_tuning_baseline_ml.ipynb) — Optimasi *GridSearchCV* 5-fold untuk *Linear Regression* vs *Ridge Regression*.
* [notebook/04_tuning_advanced_ml.ipynb](notebook/04_tuning_advanced_ml.ipynb) — Optimasi *RandomizedSearchCV* dan *early stopping* untuk *XGBoost Regressor*.
* [notebook/05_deep_learning_optimization.ipynb](notebook/05_deep_learning_optimization.ipynb) — Perbandingan 3 konfigurasi pelatihan MLP dengan *target scaling*, `EarlyStopping`, dan `ReduceLROnPlateau`.
* [notebook/06_predict_evaluate.ipynb](notebook/06_predict_evaluate.ipynb) — Evaluasi akhir 9 kombinasi model-dataset pada *Test Set*, analisis residual, serta pemilihan model terbaik.

---

## MENJALANKAN APLIKASI DEMO SECARA LOKAL

1. **Instal dependensi backend:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Jalankan server FastAPI:**
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

3. **Buka di browser:**
   * Aplikasi Web: `http://localhost:8000`
   * Dokumentasi Interaktif API (Swagger): `http://localhost:8000/docs`
   * Pengujian Batch CSV: unggah berkas contoh dari folder `data/test-app/` pada tab **02 Batch CSV (Auto-Detect)**.
