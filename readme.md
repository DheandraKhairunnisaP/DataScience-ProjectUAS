<div align="center">

# FUSI DATA PENGINDERAAN JAUH DAN PARAMETER CUACA IN SITU UNTUK PREDIKSI KERENTANAN PANGAN TERHADAP ANOMALI IKLIM

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Scikit--Learn%20%7C%20PyTorch-orange)](https://pytorch.org/)
[![SDG 2](https://img.shields.io/badge/SDG-2%3A%20Zero%20Hunger-D39F2A)](https://sdgs.un.org/goals/goal2)
[![SDG 13](https://img.shields.io/badge/SDG-13%3A%20Climate%20Action-48783E)](https://sdgs.un.org/goals/goal13)


<p><a href="https://agroclimate-yield-predictor-production.up.railway.app" target="_blank">Demo Online</a></p>

</div>

**Tim Penyusun (Teknologi Rekayasa Perangkat Lunak, Politeknik Negeri Madiun)**
*Dheandra Khairunnisa Pambudi (244311009) dan Dzakwan Daris Fakhruddin (244311011)*

Repositori ini memuat eksperimen machine learning dan prototipe aplikasi web prediksi hasil panen dalam satuan ton/ha. Seluruh pengembangan mengikuti siklus L-M-O-P mulai dari perumusan masalah hingga evaluasi pada test set.

---

## RINGKASAN HASIL EVALUASI

Tiga keluarga model telah diuji secara terpisah pada tiga dataset agroklimat dengan target terstandardisasi:

| Dataset | Sumber dan Ukuran Bersih | Model Terpilih | Test RMSE | Test MAE | Test R² |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Dataset 1 (Makro Nasional)** | `yield_df.csv` (25.932 baris) | **XGBoost (Tuned)** | `1,2390` | `0,6319` | `0,9799` |
| **Dataset 2 (Manajemen Lahan)** | `crop_yield.csv` (999.769 baris) | **Ridge Regression (Tuned)** | `0,5005` | `0,3994` | `0,9128` |
| **Dataset 3 (Sensor Presisi)** | `crop_yield_dataset.csv` (10.000 baris) | **Ridge Regression (Tuned)** | `5,0142` | `4,0359` | `0,9826` |

---

## STRUKTUR REPOSITORI

```text
DataScience-ProjectUAS/
├── backend/
│   ├── main.py
│   └── predictor.py
├── frontend/
│   ├── css/styles.css
│   ├── js/app.js
│   └── index.html
├── data/
│   ├── raw/
│   ├── processed_data/
│   └── test-app/
├── models/
├── docs/
│   ├── eda_plots/
│   ├── eval_results/
│   ├── 09_LAMPIRAN_B.md
│   ├── 09_minggu9.md
│   └── Laporan_Proyek_ML_LMOP.md
├── notebook/
├── Dockerfile
├── requirements.txt
└── readme.md
```

---

## NOTEBOOK EKSPERIMEN

* [notebook/01_learning_problem_eda.ipynb](notebook/01_learning_problem_eda.ipynb)
  *Eksplorasi data awal, sebaran target, dan korelasi fitur.*
* [notebook/02_data_preparation.ipynb](notebook/02_data_preparation.ipynb)
  *Pembersihan data, fitur interaksi cuaca, transformasi, dan split 70:15:15.*
* [notebook/03_model_design_baseline_ml.ipynb](notebook/03_model_design_baseline_ml.ipynb)
  *Perancangan dan pengujian model baseline Linear Regression.*
* [notebook/03_model_design_advanced_ml.ipynb](notebook/03_model_design_advanced_ml.ipynb)
  *Perancangan dan pengujian model XGBoost Regressor.*
* [notebook/04_deep_learning_design.ipynb](notebook/04_deep_learning_design.ipynb)
  *Perancangan arsitektur Multilayer Perceptron.*
* [notebook/04_tuning_baseline_ml.ipynb](notebook/04_tuning_baseline_ml.ipynb)
  *Hyperparameter tuning GridSearchCV untuk Ridge Regression.*
* [notebook/04_tuning_advanced_ml.ipynb](notebook/04_tuning_advanced_ml.ipynb)
  *Hyperparameter tuning RandomizedSearchCV untuk XGBoost.*
* [notebook/05_deep_learning_optimization.ipynb](notebook/05_deep_learning_optimization.ipynb)
  *Perbandingan konfigurasi training MLP dan target scaling.*
* [notebook/06_predict_evaluate.ipynb](notebook/06_predict_evaluate.ipynb)
  *Evaluasi akhir sembilan model pada test set dan analisis residual.*

---

## CARA MENJALANKAN APLIKASI SECARA LOKAL

1. Pasang seluruh pustaka pada berkas dependensi:
   ```bash
   pip install -r requirements.txt
   ```

2. Jalankan layanan backend FastAPI:
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

3. Buka antarmuka web pada alamat `http://localhost:8000` atau dokumentasi API di `http://localhost:8000/docs`. Berkas contoh pengujian unggah massal tersedia pada folder `data/test-app/`.