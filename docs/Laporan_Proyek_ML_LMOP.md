## INFORMASI PROYEK

- **Judul Proyek:**  Fusi Data Penginderaan Jauh dan Parameter Cuaca In Situ untuk Prediksi Kerentanan Pangan Terhadap Anomali Iklim
- **Nama Mahasiswa:** Dheandra Khairunnisa Pambudi & Dzakwan Daris Fakhruddin
- **NIM:** 244311009 & 244311011
- **Program Studi:** Teknologi Rekayasa Perangkat Lunak
- **Mata Kuliah:** Data Science
- **Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.
- **Tahun Akademik:** 2026, Semester 5
- **Link GitHub Repository:** (https://github.com/DheandraKhairunnisaP/DataScience-ProjectUAS.git)
- **Link Video Pembahasan:** (https://drive.google.com/file/d/1xX98Mqd5jFKrd3nWhAd4-_jfU-PThgSg/view?usp=drivesdk)
- **SDG yang Dipilih:** Goal 2 Zero Hunger dengan , didukung oleh Goal 13 Climate Action
- **Target SDG yang Relevan:** Target 2.4 (Pertanian Berkelanjutan) dan Target 13.1 (Ketahanan terhadap Dampak Perubahan Iklim).

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW [L]

### 2.1 Latar Belakang

Pertanian merupakan salah satu sektor yang berpengaruh terhadap ketersediaan pangan. Produktivitas tanaman dapat berubah karena berbagai faktor, seperti jenis komoditas, karakteristik wilayah, curah hujan, suhu, penggunaan pupuk, irigasi, dan pengelolaan lahan. Perubahan pola hujan, kekeringan, dan suhu ekstrem juga dapat meningkatkan ketidakpastian hasil panen.

Dalam kondisi tersebut, informasi mengenai perkiraan hasil panen dapat membantu memberikan gambaran awal tentang produktivitas pertanian. Machine learning dapat digunakan untuk mempelajari hubungan antara data historis pertanian dan variabel lingkungan, kemudian memperkirakan nilai hasil panen berdasarkan karakteristik yang diberikan.

Proyek ini membandingkan beberapa pendekatan regresi agar dapat diketahui model yang paling sesuai untuk masing-masing dataset. Model yang telah dilatih kemudian dihubungkan dengan prototipe aplikasi berbasis web. Pengguna dapat memasukkan parameter pertanian secara langsung atau mengunggah data CSV untuk memperoleh estimasi hasil panen.

Namun, cakupan implementasi perlu dibedakan dari judul proyek. Walaupun judul menyebut data penginderaan jauh dan parameter cuaca *in situ*, notebook yang tersedia saat ini menggunakan tiga dataset tabular. Tidak ditemukan pengolahan citra satelit, NDVI/EVI, atau proses fusi antara data satelit dan pengukuran cuaca lapangan. Asal pengukuran variabel cuaca sebagai pengamatan stasiun *in situ* juga tidak dapat dipastikan hanya dari kolom dan kode yang tersedia. Proyek pada tahap ini lebih tepat dijelaskan sebagai eksperimen estimasi hasil panen menggunakan data agroklimat dan variabel pengelolaan pertanian.

### 2.2 Keterkaitan dengan SDGs

| Komponen | Penjelasan |
|---|---|
| **SDG utama** | SDG 2 – Tanpa Kelaparan (*Zero Hunger*) |
| **Target SDG utama** | Target 2.4, yang berkaitan dengan sistem produksi pangan berkelanjutan serta praktik pertanian yang tangguh dan adaptif |
| **SDG pendukung** | SDG 13 – Penanganan Perubahan Iklim (*Climate Action*) |
| **Target SDG pendukung** | Target 13.1, mengenai penguatan ketahanan dan kapasitas adaptasi terhadap bahaya terkait iklim dan bencana alam |
| **Masalah yang diangkat** | Perubahan kondisi cuaca dapat memengaruhi produktivitas tanaman dan menambah ketidakpastian hasil panen |
| **Peran machine learning** | Mengestimasi hasil panen berdasarkan fitur komoditas, wilayah, cuaca, dan pengelolaan pertanian |
| **Indikator kontribusi proyek** | Nilai estimasi hasil panen dan ukuran kesalahan prediksi model pada data test; hasil tersebut dapat menjadi informasi awal untuk analisis produktivitas |
| **Batas kontribusi** | Model belum menghasilkan ukuran ketahanan pangan secara langsung, belum memprediksi risiko gagal panen sebagai kelas, dan belum mengukur dampak nyata terhadap indikator SDG |
| **Pertimbangan etika** | Prediksi dapat bias karena distribusi wilayah dan komoditas tidak merata. Hasil prediksi harus dipakai sebagai informasi pendukung, bukan sebagai satu-satunya dasar keputusan bantuan atau kebijakan pertanian |

Kontribusi proyek terhadap SDG bersifat tidak langsung. Model menghasilkan estimasi produktivitas, bukan sistem pengambilan keputusan ketahanan pangan yang telah diuji di lapangan.

### 2.3 Ringkasan Alur Lifecycle Proyek

Proyek dimulai dengan merumuskan kebutuhan estimasi produktivitas hasil panen dan mengumpulkan tiga dataset tabular. Setelah memahami kondisi data, dilakukan pembersihan, pembentukan fitur interaksi curah hujan dan suhu, encoding, scaling, serta pembagian data. Selanjutnya, tiga keluarga model dirancang dan dilatih. Model baseline dan XGBoost dioptimasi melalui pencarian hyperparameter, sedangkan MLP dibandingkan melalui beberapa konfigurasi pelatihan. Tahap akhir menguji sembilan kombinasi model-dataset pada test set, memilih model terbaik untuk masing-masing dataset, dan menghubungkan model terpilih dengan prototipe aplikasi.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING [L]

### 3.1 Problem Statements

1. Produktivitas hasil panen dipengaruhi oleh beberapa faktor pertanian dan lingkungan, sehingga diperlukan pendekatan yang dapat mempelajari hubungan antarfitur tersebut.
2. Hubungan curah hujan dan suhu dengan hasil panen tidak selalu linear, sehingga model sederhana perlu dibandingkan dengan model yang dapat mempelajari pola non-linear.
3. Tiga dataset memiliki struktur fitur, jumlah data, dan karakteristik target yang berbeda, sehingga performa model perlu dievaluasi secara terpisah.
4. Diperlukan prototipe yang dapat menggunakan model terpilih untuk menghasilkan estimasi dari input pengguna maupun file CSV.

### 3.2 Formulasi Learning Problem

| Komponen | Rumusan |
|---|---|
| **Target** | Nilai produktivitas hasil panen per hektare dalam satuan ton/ha. Nama kolom target setelah persiapan adalah `Yield_tons_per_ha` untuk Dataset 1, `Yield_tons_per_hectare` untuk Dataset 2, dan `Yield_ton_per_ha` untuk Dataset 3. |
| **Jenis tugas** | Supervised learning – regresi (*regression*). |
| **Objective** | Meminimalkan kesalahan prediksi, terutama Root Mean Squared Error (RMSE), melalui pelatihan dan tuning model. |
| **Metrik evaluasi** | RMSE, MAE, dan R² sebagai metrik utama; MAPE dicatat sebagai metrik tambahan dengan interpretasi hati-hati. |
| **Data** | Tiga dataset tabular dari Kaggle yang berisi fitur komoditas, wilayah, cuaca, dan pengelolaan pertanian. Dataset diproses dan dimodelkan secara independen. |
| **Asumsi data** | Pembagian dilakukan secara acak dengan `random_state=42`. Untuk Dataset 1, observasi memiliki informasi tahun dan wilayah sehingga mungkin saling berkaitan; random split tidak sama dengan evaluasi prediksi untuk tahun yang benar-benar akan datang. |

### 3.3 Goals

1. Menyiapkan tiga dataset pertanian agar dapat digunakan dalam eksperimen regresi secara konsisten.
2. Membangun dan membandingkan baseline, model advanced, dan deep learning pada masing-masing dataset.
3. Melakukan optimasi model berdasarkan data training dan validation tanpa menggunakan test set.
4. Menentukan model terbaik untuk setiap dataset berdasarkan performa test set.
5. Mengimplementasikan model terpilih pada prototipe aplikasi yang mendukung prediksi tunggal dan prediksi batch CSV.
6. Mendukung analisis produktivitas pertanian yang relevan dengan SDG 2 dan SDG 13 secara tidak langsung, dengan tetap menjelaskan keterbatasan hasil.

### 3.4 Solution Approach [M]

**Model 1 – Baseline: Linear Regression dan Ridge Regression**

Linear Regression digunakan sebagai pembanding awal karena sederhana dan mudah diinterpretasikan. Setelah itu, GridSearchCV membandingkan Linear Regression dengan Ridge Regression. Ridge dipilih sebagai baseline final ketika hasil pencarian menunjukkan performa validation yang terbaik atau setara pada tiap dataset.

**Model 2 – Advanced: XGBoost Regressor**

XGBoost dipilih karena merupakan metode *gradient boosting* berbasis pohon keputusan yang dapat menangkap pola non-linear dan interaksi antarfitur. Model ini relevan untuk data tabular yang memiliki hubungan lebih kompleks daripada hubungan linear sederhana.

**Model 3 – Deep Learning: Multilayer Perceptron (MLP)**

MLP dipilih karena ketiga sumber data berbentuk tabular. Jaringan memiliki dua hidden layer dengan 128 dan 64 unit pada konfigurasi utama, Batch Normalization, ReLU, Dropout, dan satu output linear untuk menghasilkan nilai regresi.

---

## 4. DATA UNDERSTANDING [L]

### 4.1 Informasi Dataset

| Dataset | Sumber | Jumlah awal | Jumlah setelah cleaning | Bentuk data | Target |
|---|---|---:|---:|---|---|
| **Dataset 1 – Crop Yield Prediction Dataset** | [Kaggle](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) | 28.242 baris pada `yield_df.csv` | 25.932 | Tabular, CSV | Produktivitas hasil panen, dikonversi dari hg/ha menjadi ton/ha |
| **Dataset 2 – Agriculture Crop Yield Dataset** | [Kaggle](https://www.kaggle.com/datasets/samuelotiattakorah/agriculture-crop-yield) | 1.000.000 baris | 999.769 | Tabular, CSV | `Yield_tons_per_hectare` (ton/ha) |
| **Dataset 3 – Smart Crop Yield Prediction Dataset** | [Kaggle](https://www.kaggle.com/datasets/miadul/smart-crop-yield-predication-dataset) | 10.000 baris | 10.000 | Tabular, CSV | `Yield_ton_per_ha` (ton/ha) |

Dataset digunakan secara terpisah karena struktur dan daftar fiturnya tidak sama. Dengan demikian, evaluasi membandingkan model di dalam masing-masing dataset, bukan menggabungkan baris dari ketiga dataset menjadi satu tabel pelatihan.

### 4.2 Deskripsi Fitur

**Dataset 1 – Crop Yield Prediction Dataset**

| Fitur | Keterangan |
|---|---|
| `Area` | Negara atau wilayah tempat tanaman dibudidayakan |
| `Item` | Jenis komoditas atau tanaman |
| `Year` | Tahun pencatatan hasil panen |
| `average_rain_fall_mm_per_year` | Rata-rata curah hujan tahunan (mm/tahun) |
| `pesticides_tonnes` | Jumlah penggunaan pestisida dalam ton |
| `avg_temp` | Suhu rata-rata wilayah dalam °C |
| `Rainfall_Temp_Interaction` | Fitur interaksi hasil perkalian curah hujan dengan suhu |
| **Target** | `Yield_tons_per_ha`, hasil konversi `hg/ha_yield` dengan membagi nilai hg/ha dengan 10.000 |

**Dataset 2 – Agriculture Crop Yield Dataset**

| Fitur | Keterangan |
|---|---|
| `Region` | Wilayah atau kawasan pertanian |
| `Soil_Type` | Jenis tanah |
| `Crop` | Komoditas tanaman |
| `Rainfall_mm` | Curah hujan dalam mm |
| `Temperature_Celsius` | Suhu dalam °C |
| `Fertilizer_Used` | Informasi penggunaan pupuk (boolean) |
| `Irrigation_Used` | Informasi penggunaan irigasi (boolean) |
| `Weather_Condition` | Kategori kondisi cuaca |
| `Days_to_Harvest` | Jumlah hari hingga panen |
| `Rainfall_Temp_Interaction` | Hasil perkalian curah hujan dengan suhu |
| **Target** | `Yield_tons_per_hectare` (ton/ha) |

**Dataset 3 – Smart Crop Yield Prediction Dataset**

| Fitur | Keterangan |
|---|---|
| `Crop` | Jenis komoditas tanaman |
| `Region` | Kategori wilayah |
| `Soil_Type` | Jenis tanah |
| `Soil_pH` | Tingkat keasaman tanah |
| `Rainfall_mm` | Curah hujan dalam mm |
| `Temperature_C` | Suhu dalam °C |
| `Humidity_pct` | Kelembapan udara dalam persen |
| `Fertilizer_Used_kg` | Jumlah pupuk yang digunakan dalam kg |
| `Irrigation` | Jenis atau metode irigasi |
| `Pesticides_Used_kg` | Jumlah pestisida dalam kg |
| `Planting_Density` | Kepadatan penanaman |
| `Previous_Crop` | Tanaman yang dibudidayakan sebelumnya |
| `Rainfall_Temp_Interaction` | Hasil perkalian curah hujan dengan suhu |
| **Target** | `Yield_ton_per_ha` (ton/ha) |

### 4.3 Kondisi Data

| Pemeriksaan | Dataset 1 | Dataset 2 | Dataset 3 |
|---|---|---|---|
| Missing values | 780 pada `rainfall.csv` dan 2.547 pada `temp.csv` | Tidak ditemukan | 2.538 pada `Irrigation` dan 2.031 pada `Previous_Crop` |
| Duplikasi | 2.310 baris pada `yield_df.csv`; 6.958 pada `temp.csv` | Tidak ditemukan | Tidak ditemukan |
| Outlier | Ditemukan pada target, pestisida, dan suhu; sebagian besar dipertahankan karena dapat mewakili kondisi riil | 84 outlier pada target | Tidak terdeteksi pada fitur numerik yang diperiksa dengan IQR |
| Noise | Enam nilai `..` pada curah hujan yang tidak dapat dibaca sebagai angka | 231 target negatif | Tidak ada noise khusus yang dilaporkan; missing kategori ditangani |
| Distribusi kategori | Area dan Item tidak merata | Kategori relatif merata | Kategori relatif merata |

Pada Dataset 1, missing values pada curah hujan dan suhu ditangani dengan imputasi median berdasarkan wilayah/negara. Baris duplikat dihapus. Dataset 2 memiliki 231 nilai target negatif yang dihapus karena nilai produktivitas negatif tidak sesuai dengan makna target. Pada Dataset 3, nilai kosong di fitur `Irrigation` dan `Previous_Crop` diisi dengan kategori `Unknown`.

Outlier tidak langsung dihapus karena nilai ekstrem dapat mencerminkan perbedaan komoditas atau kondisi wilayah. Keputusan ini menjaga agar data ekstrem yang mungkin valid tetap tersedia untuk dipelajari model.

Distribusi kategori Dataset 1 lebih tidak merata. Frekuensi kategori `Area` berkisar antara 24 sampai 4.048 observasi, sedangkan `Item` berkisar antara 556 sampai 4.276 observasi. Sementara itu, frekuensi kategori utama pada Dataset 2 dan Dataset 3 relatif lebih merata.

### 4.4 Exploratory Data Analysis (EDA)

EDA dilakukan untuk memahami sebaran target dan hubungan antarfitur sebelum modeling.

#### 1. Distribusi hasil panen Dataset 1

![Distribusi Hasil Panen](./eda_plots/eda_1_distribusi_yield.png)

Distribusi target awal Dataset 1 miring ke kanan (*right-skewed*). Median produktivitas tercatat sekitar 38.295 hg/ha, sementara nilai ekstrem mencapai sekitar 501.412 hg/ha. Hal ini menunjukkan bahwa skala hasil panen antarobservasi cukup beragam.

#### 2. Rata-rata hasil panen berdasarkan komoditas

![Rata-rata hasil panen per komoditas](./eda_plots/eda_2_yield_per_komoditas.png)

Hasil EDA menunjukkan perbedaan produktivitas antarjenis tanaman. Kentang memiliki rata-rata mendekati 200.000 hg/ha dan singkong sekitar 150.000 hg/ha, sedangkan beberapa komoditas serealia berada di bawah 45.000 hg/ha. Jenis komoditas menjadi pembeda penting untuk mempelajari skala hasil panen.

#### 3. Korelasi antarvariabel agroklimat

![Heatmap korelasi fitur](./eda_plots/eda_3_korelasi_fitur.png)

Korelasi Pearson fitur numerik tunggal terhadap target pada Dataset 1 tergolong lemah: curah hujan 0,00; suhu -0,11; pestisida 0,06; dan tahun 0,09. Hasil ini menunjukkan bahwa hubungan satu fitur numerik dengan hasil panen tidak dapat diringkas melalui korelasi linear sederhana. Hubungan gabungan komoditas, wilayah, dan faktor agroklimat tetap perlu dianalisis oleh model.

#### 4. Tren rata-rata hasil panen per tahun

![Tren hasil panen per tahun](./eda_plots/eda_4_tren_tahunan.png)

Grafik menunjukkan kecenderungan rata-rata hasil panen global meningkat sepanjang periode yang diamati. Meskipun demikian, terdapat beberapa perubahan atau penurunan pada tahun tertentu. Karena pembagian data proyek dilakukan secara acak, grafik ini digunakan sebagai gambaran eksploratif dan bukan sebagai bukti performa model forecasting waktu ke depan.

#### 5. Perbandingan target antardataset

![Perbandingan target](./eda_plots/eda_5_target_comparison.png)

Visualisasi ini membantu melihat bahwa ketiga dataset memiliki skala dan distribusi target yang berbeda. Walaupun target telah diseragamkan ke satuan ton/ha pada proses persiapan, karakteristik sebaran dan konteks pengumpulan data tetap berbeda sehingga skor absolut antardataset tidak boleh diartikan sebagai perbandingan tingkat kesulitan yang sepenuhnya setara.

---

## 5. DATA PREPARATION [L]

### 5.1 Data Cleaning

Proses pembersihan dilakukan sebagai berikut.

1. Menghapus spasi berlebih pada nama kolom dan menghapus kolom indeks tambahan `Unnamed: 0` yang bukan fitur utama.
2. Mengubah kolom numerik ke tipe numerik menggunakan `pd.to_numeric(..., errors='coerce')`. Karakter `..` pada file curah hujan diperlakukan sebagai nilai kosong.
3. Menghapus baris duplikat pada file yang memiliki duplikasi, termasuk 2.310 duplikat pada `yield_df.csv` dan 6.958 duplikat pada `temp.csv`.
4. Mengisi nilai kosong curah hujan dan suhu menggunakan median per wilayah/negara, kemudian median keseluruhan sebagai cadangan apabila median kelompok tidak tersedia.
5. Mengisi nilai kosong kategori `Irrigation` dan `Previous_Crop` pada Dataset 3 menggunakan nilai `Unknown`.
6. Menghapus 231 baris Dataset 2 yang memiliki target `Yield_tons_per_hectare` negatif.
7. Mengubah target Dataset 1 dari hg/ha ke ton/ha dengan membagi `hg/ha_yield` sebesar 10.000. Langkah ini membuat satuan target ketiga dataset konsisten.

Outlier tidak dihapus seluruhnya. Nilai yang terdeteksi sebagai outlier tetap dipertahankan apabila tidak terbukti sebagai kesalahan pencatatan.

### 5.2 Feature Engineering

Pada ketiga dataset dibentuk satu fitur tambahan bernama `Rainfall_Temp_Interaction`, yaitu hasil perkalian curah hujan dengan suhu rata-rata.

- Dataset 1: `average_rain_fall_mm_per_year * avg_temp`
- Dataset 2: `Rainfall_mm * Temperature_Celsius`
- Dataset 3: `Rainfall_mm * Temperature_C`

Fitur ini ditambahkan untuk memberi model informasi mengenai kombinasi curah hujan dan suhu, bukan hanya pengaruh masing-masing variabel secara terpisah. Setelah rekayasa fitur, Dataset 1 memiliki 7 prediktor, Dataset 2 memiliki 10 prediktor, dan Dataset 3 memiliki 13 prediktor sebelum encoding.

### 5.3 Data Transformation

Transformasi dilakukan berdasarkan tipe data dengan `ColumnTransformer`.

| Jenis fitur | Transformasi | Tujuan |
|---|---|---|
| Numerik | `StandardScaler` | Menyamakan skala fitur numerik agar fitur dengan rentang besar tidak mendominasi proses optimasi model berbasis gradien |
| Kategorikal dan boolean | `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` | Mengubah kategori menjadi representasi numerik dan menangani kategori baru yang tidak muncul pada data training |

Preprocessor di-*fit* hanya menggunakan data training. Data validation dan test hanya melalui transformasi menggunakan preprocessor yang sudah di-*fit*. Dengan cara ini, informasi dari validation dan test tidak digunakan untuk mempelajari parameter scaling maupun kategori encoding.

### 5.4 Data Splitting

Setiap dataset dibagi secara terpisah dengan rasio 70% training, 15% validation, dan 15% test. Pemisahan menggunakan `train_test_split` dengan `random_state=42`.

| Dataset | Data bersih | Training (70%) | Validation (15%) | Test (15%) | Fitur setelah encoding |
|---|---:|---:|---:|---:|---:|
| Dataset 1 | 25.932 | 18.152 | 3.890 | 3.890 | 116 |
| Dataset 2 | 999.769 | 699.838 | 149.965 | 149.966 | 27 |
| Dataset 3 | 10.000 | 7.000 | 1.500 | 1.500 | 28 |

Test set disimpan terpisah dan digunakan untuk evaluasi akhir. Tuning baseline dan XGBoost menggunakan training set melalui cross-validation; pemilihan konfigurasi MLP memakai validation set. Test set tidak menjadi bagian dari proses pencarian hyperparameter.

**Catatan keterbatasan split:** Dataset 1 memiliki kolom tahun, tetapi pembagian dilakukan secara acak, bukan berdasarkan urutan waktu. Oleh karena itu, evaluasi ini mengukur generalisasi pada observasi yang diacak dari distribusi dataset, bukan kemampuan model memprediksi tahun yang benar-benar belum pernah diamati. Pengujian berdasarkan waktu menjadi salah satu pengembangan berikutnya.

### 5.5 Data Balancing

Teknik seperti SMOTE atau undersampling tidak diterapkan. Target pada ketiga dataset merupakan nilai produktivitas numerik kontinu, sehingga permasalahannya adalah regresi dan bukan klasifikasi dengan kelas mayoritas-minoritas. Mengubah distribusi target secara sintetis berisiko menghasilkan hubungan yang tidak sesuai dengan karakter data pertanian.

### 5.6 Ringkasan Data Preparation

| Tahapan | Apa yang dilakukan | Mengapa | Bagaimana |
|---|---|---|---|
| Cleaning | Menghapus duplikasi, menangani missing values/noise, menghapus target negatif D2 | Menjaga konsistensi dan validitas data | `drop_duplicates`, konversi numerik, imputasi median per kelompok, pengisian `Unknown`, filter target non-negatif |
| Feature engineering | Menambahkan fitur interaksi curah hujan dan suhu | Memberikan representasi kombinasi faktor cuaca | Mengalikan kolom curah hujan dengan suhu pada setiap dataset |
| Transformation | Scaling fitur numerik dan encoding fitur kategorikal | Menyiapkan data tabular untuk algoritma ML/DL | `StandardScaler`, `OneHotEncoder`, dan `ColumnTransformer` |
| Splitting | Memisahkan data menjadi 70:15:15 | Menyediakan data training, pemilihan model, dan evaluasi akhir secara terpisah | `train_test_split` dengan `random_state=42` |
| Balancing | Tidak melakukan balancing target | Target berupa nilai kontinu | Tidak menggunakan SMOTE/undersampling |

---

## 6. MODELING [M + O]

### 6.1 Model 1 — Baseline: Linear Regression / Ridge Regression

#### 6.1.1 Deskripsi Model [M]

Linear Regression digunakan sebagai model baseline awal. Model mempelajari hubungan antara fitur input dan target dengan kombinasi linear koefisien fitur dan sebuah intercept. Model ini dipilih karena sederhana, cepat dilatih, dan dapat menjadi pembanding awal bagi model yang lebih kompleks.

Pada tahap optimasi, Linear Regression dibandingkan dengan Ridge Regression. Ridge menambahkan regularisasi L2 untuk membatasi besarnya koefisien. Berdasarkan hasil tuning, Ridge menjadi model baseline final untuk ketiga dataset.

#### 6.1.2 Hypothesis Space dan Inductive Bias [M]

- **Model family:** Regresi linear teratur (*regularized linear regression* untuk Ridge).
- **Hypothesis space:** Fungsi prediksi berbentuk kombinasi linear dari fitur hasil preprocessing.
- **Inductive bias/asumsi:** Hubungan fitur-target diasumsikan dapat didekati dengan kombinasi linear. Ridge memberi penalti pada koefisien yang terlalu besar.
- **Implikasi pada data:** Model mudah dijadikan baseline, tetapi tidak secara alami menangkap pola ambang atau interaksi non-linear yang rumit.

#### 6.1.3 Implementasi [M]

Model awal menggunakan `LinearRegression(fit_intercept=True)`. Model dilatih secara terpisah untuk Dataset 1, Dataset 2, dan Dataset 3 menggunakan data training yang sudah di-encoding dan di-scaling.

#### 6.1.4 Optimization: Hyperparameter Tuning [O]

Baseline dituning menggunakan `GridSearchCV` dengan 5-fold `KFold`, `shuffle=True`, dan `random_state=42`. Skor pencarian adalah *negative root mean squared error*.

Ruang pencarian terdiri atas:

- Linear Regression dengan `fit_intercept=True` dan `False`.
- Ridge Regression dengan `alpha` 0,01; 0,1; 1; 10; 100; 500; dan 1.000, masing-masing dengan `fit_intercept=True` dan `False`.

Total terdapat 16 konfigurasi. Konfigurasi terbaik untuk ketiga dataset adalah Ridge dengan `alpha=1.0` dan `fit_intercept=True`.

| Dataset | Best CV RMSE | Validation RMSE setelah tuning | Validation MAE | Validation R² | Durasi tuning (detik) |
|---|---:|---:|---:|---:|---:|
| Dataset 1 | 4,2060 | 4,3527 | 3,0215 | 0,7472 | 3,7126 |
| Dataset 2 | 0,5001 | 0,4999 | 0,3989 | 0,9130 | 23,9342 |
| Dataset 3 | 5,0196 | 5,0935 | 4,0597 | 0,9822 | 0,8079 |

Tuning baseline hanya mengubah performa dalam jumlah kecil. Pada Dataset 1, validation RMSE berubah sangat tipis dan sedikit lebih besar dibanding Linear Regression awal. Pada Dataset 2 dan Dataset 3, hasilnya hampir sama. Dengan demikian, Ridge dipertahankan sebagai variasi baseline teratur, bukan karena peningkatan besar pada semua dataset.

![Perbandingan tuning baseline](./eda_plots/tune_baseline_1_rmse_comparison.png)

#### 6.1.5 Hasil Baseline Awal [O → P]

Linear Regression awal memperoleh hasil validation berikut sebelum model Ridge hasil tuning ditetapkan:

| Dataset | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|
| Dataset 1 | 4,3524 | 3,0270 | 0,7472 |
| Dataset 2 | 0,4999 | 0,3989 | 0,9130 |
| Dataset 3 | 5,0935 | 4,0599 | 0,9822 |

Perbedaan skor R² antar dataset menggambarkan bahwa proporsi variasi target yang dapat dijelaskan model berbeda-beda. Nilai RMSE perlu dibaca dengan satuan yang sama dan konteks distribusi target masing-masing dataset.

### 6.2 Model 2 — Advanced: XGBoost Regressor

#### 6.2.1 Deskripsi Model [M]

XGBoost Regressor merupakan metode *gradient boosting* berbasis pohon keputusan. Model dibangun secara bertahap; pohon baru berusaha memperbaiki kesalahan prediksi dari kumpulan pohon sebelumnya. Metode ini dipilih karena dapat mempelajari hubungan non-linear, interaksi antarfitur, dan pola ambang pada data tabular.

**Keunggulan:** Dapat mempelajari hubungan non-linear, menangani interaksi fitur, dan menyediakan informasi *feature importance*.

**Kelemahan:** Lebih kompleks daripada regresi linear, memerlukan pencarian hyperparameter, dan berpotensi overfitting jika kompleksitas pohon tidak dikendalikan.

#### 6.2.2 Hypothesis Space dan Inductive Bias [M]

- **Model family:** Ensemble pohon keputusan dengan gradient boosting.
- **Hypothesis space:** Gabungan fungsi bertingkat (*piecewise functions*) yang dibentuk dari percabangan pohon.
- **Inductive bias/asumsi:** Pola data dapat dipelajari melalui pemisahan fitur berdasarkan nilai ambang dan kombinasi keputusan bertingkat.
- **Perbandingan dengan baseline:** XGBoost dapat menangkap pola non-linear dan interaksi yang tidak direpresentasikan secara langsung oleh model linear.

#### 6.2.3 Implementasi Awal [M]

Konfigurasi awal menggunakan `XGBRegressor` dengan `n_estimators=100`, `learning_rate=0.1`, `max_depth=6`, `tree_method='hist'`, `random_state=42`, dan perangkat CUDA ketika tersedia. Model awal digunakan untuk memperoleh baseline performa XGBoost sebelum tuning.

Hasil validation awal:

| Dataset | Train RMSE | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|
| Dataset 1 | 1,7243 | 1,9493 | 1,2199 | 0,9493 |
| Dataset 2 | 0,4984 | 0,5004 | 0,3993 | 0,9128 |
| Dataset 3 | 3,6973 | 5,3472 | 4,2781 | 0,9804 |

#### 6.2.4 Optimization: Hyperparameter Tuning [O]

XGBoost dituning menggunakan `RandomizedSearchCV` dengan 12 kandidat parameter dan 3-fold `KFold` (`shuffle=True`, `random_state=42`). Pencarian menggunakan data training, dengan skor *negative RMSE*. Dengan 12 kandidat dan 3 fold, terdapat 36 proses fitting per dataset.

Ruang pencarian mencakup:

| Parameter | Kandidat |
|---|---|
| `n_estimators` | 100, 200, 300, 500 |
| `learning_rate` | 0,03; 0,05; 0,1; 0,15 |
| `max_depth` | 4, 6, 8 |
| `min_child_weight` | 1, 3, 5, 10 |
| `subsample` | 0,7; 0,8; 0,9; 1,0 |
| `colsample_bytree` | 0,7; 0,8; 0,9; 1,0 |
| `gamma` | 0; 0,1; 0,5; 1,0 |
| `reg_alpha` | 0,1; 1; 5 |
| `reg_lambda` | 1; 2; 5 |

Kombinasi terbaik pada setiap dataset:

| Dataset | n_estimators | learning_rate | max_depth | min_child_weight | subsample | colsample_bytree | gamma | reg_alpha | reg_lambda |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dataset 1 | 500 | 0,15 | 8 | 3 | 0,7 | 1,0 | 1,0 | 0,1 | 1,0 |
| Dataset 2 | 300 | 0,05 | 4 | 3 | 1,0 | 0,7 | 0,5 | 5,0 | 1,0 |
| Dataset 3 | 200 | 0,03 | 6 | 3 | 0,7 | 0,9 | 1,0 | 5,0 | 5,0 |

Early stopping digunakan dengan `early_stopping_rounds=30`. Untuk proses fitting akhir, sebagian data training (15%) dipisahkan sebagai data pemantauan early stopping. Data validation tetap digunakan untuk memeriksa performa model dan bukan bagian dari pencarian cross-validation.

#### 6.2.5 Kontrol Overfitting [O]

Kontrol kompleksitas dilakukan melalui pencarian `max_depth`, `min_child_weight`, `gamma`, `subsample`, `colsample_bytree`, serta regularisasi `reg_alpha` dan `reg_lambda`. Early stopping dengan 30 putaran juga digunakan untuk menghentikan proses ketika performa pada data pemantauan tidak membaik.

Hasil tuning menunjukkan peningkatan yang paling besar pada Dataset 1. Namun, Train RMSE Dataset 1 setelah tuning tercatat 0,7621, sedangkan Validation RMSE 1,2124. Jarak ini menunjukkan masih terdapat generalization gap yang perlu diperhatikan. Oleh karena itu, hasil tuning tidak boleh dianggap sepenuhnya bebas overfitting.

#### 6.2.6 Hasil XGBoost setelah Tuning [O → P]

| Dataset | Validation RMSE sebelum | Validation RMSE sesudah | Perubahan RMSE | Validation R² sesudah | Durasi tuning (detik) |
|---|---:|---:|---:|---:|---:|
| Dataset 1 | 1,9493 | 1,2124 | Membaik 37,80% | 0,9804 | 20,27 |
| Dataset 2 | 0,5004 | 0,5003 | Membaik 0,03% | 0,9129 | 87,89 |
| Dataset 3 | 5,3472 | 5,3090 | Membaik 0,72% | 0,9806 | 16,64 |

![Perbandingan tuning XGBoost](./eda_plots/tune_adv_1_rmse_comparison.png)

Feature importance dan grafik aktual versus prediksi XGBoost Dataset 1 disediakan sebagai bahan interpretasi model.

![Feature importance XGBoost Dataset 1](./eda_plots/adv_1_feature_importance_d1.png)

![Aktual vs prediksi XGBoost Dataset 1](./eda_plots/adv_2_actual_vs_predicted_d1.png)

### 6.3 Model 3 — Deep Learning: Multilayer Perceptron (MLP)

#### 6.3.1 Deskripsi Model [M]

MLP merupakan jaringan saraf tiruan yang terdiri atas lapisan input, hidden layer, dan output. Model ini digunakan karena data yang diolah berbentuk tabular dan MLP dapat mempelajari hubungan non-linear melalui bobot jaringan serta fungsi aktivasi.

#### 6.3.2 Arsitektur, Hypothesis Space, dan Inductive Bias [M]

Arsitektur final menggunakan dua hidden layer. Susunan umumnya adalah:

```text
Input (jumlah fitur sesuai dataset)
        |
Dense (128 unit)
        |
Batch Normalization
        |
ReLU
        |
Dropout
        |
Dense (64 unit)
        |
Batch Normalization
        |
ReLU
        |
Dropout
        |
Dense (1 unit, aktivasi linear)
        |
Prediksi hasil panen (ton/ha)
```

| Dataset | Dimensi input | Total parameter model | Trainable parameter | Non-trainable parameter |
|---|---:|---:|---:|---:|
| Dataset 1 | 116 | 24.065 | 23.681 | 384 |
| Dataset 2 | 27 | 12.673 | 12.289 | 384 |
| Dataset 3 | 28 | 12.801 | 12.417 | 384 |

- **Hypothesis space:** Kumpulan fungsi non-linear yang dapat direpresentasikan oleh jaringan dengan dua hidden layer dan satu output kontinu.
- **Inductive bias:** MLP tidak mengasumsikan struktur spasial seperti CNN atau urutan temporal seperti LSTM. Model mempelajari kombinasi fitur melalui bobot jaringan.
- **Regularisasi:** Dropout dan L2 digunakan pada konfigurasi tertentu, sedangkan Batch Normalization membantu menstabilkan proses pelatihan.

#### 6.3.3 Input dan Preprocessing Khusus [M]

Input menggunakan fitur hasil encoding dan scaling dari tahap Data Preparation. Pada tahap optimasi deep learning, target `y` juga distandardisasi menggunakan `StandardScaler` yang di-*fit* hanya pada target training. Prediksi MLP kemudian dikembalikan ke satuan ton/ha menggunakan `inverse_transform` sebelum dihitung metrik RMSE, MAE, dan R².

#### 6.3.4 Optimization: Konfigurasi Training [O]

Tiga konfigurasi dibandingkan pada setiap dataset:

| Eksperimen | Optimizer | Learning rate | Unit hidden layer | Dropout | L2 | Batch size D1/D2/D3 |
|---|---|---:|---|---:|---:|---|
| Exp 1 – Baseline | Adam | 0,001 | 128, 64 | 0,30 | 0 | 128 / 2048 / 64 |
| Exp 2 – HigherLR_L2 | Adam | 0,003 | 128, 64 | 0,20 | 0,0001 | 64 / 1024 / 32 |
| Exp 3 – Deeper_Reg | Adam | 0,002 | 256, 128 | 0,25 | 0,0005 | 64 / 2048 / 32 |

Training eksperimen dilakukan hingga 20 epoch. Konfigurasi terpilih berdasarkan Validation RMSE adalah Exp 2 untuk Dataset 1 dan Dataset 2, sedangkan Dataset 3 memilih Exp 1.

| Dataset | Konfigurasi terpilih | Validation RMSE | Validation MAE | Validation R² |
|---|---|---:|---:|---:|
| Dataset 1 | Exp 2 – HigherLR_L2 | 1,3608 | 0,7876 | 0,9753 |
| Dataset 2 | Exp 2 – HigherLR_L2 | 0,5012 | 0,3999 | 0,9126 |
| Dataset 3 | Exp 1 – Baseline | 5,4688 | 4,3799 | 0,9794 |

Training final menggunakan maksimum 40 epoch, dengan callback `EarlyStopping`, `ReduceLROnPlateau`, dan `ModelCheckpoint`. `EarlyStopping` memantau `val_loss` dengan patience 7 dan mengembalikan bobot terbaik; `ReduceLROnPlateau` menurunkan learning rate ketika validation loss tidak membaik; `ModelCheckpoint` menyimpan model dengan validation loss terbaik.

#### 6.3.5 Implementasi [M + O]

Framework yang digunakan adalah TensorFlow/Keras. Model dibuat dan dilatih secara terpisah untuk setiap dataset. Optimizer yang digunakan adalah Adam, loss function MSE, dan metrik selama training adalah MAE. Jumlah epoch maksimum final adalah 40.

#### 6.3.6 Training Process dan Diagnosis Optimasi [O]

Pelatihan dijalankan pada lingkungan Google Colab dengan GPU terdeteksi. Hasil training final adalah:

| Dataset | Konfigurasi | Epoch dijalankan | Best epoch | Training time |
|---|---|---:|---:|---:|
| Dataset 1 | Exp 2 – HigherLR_L2 | 40 | 40 | 54,10 detik |
| Dataset 2 | Exp 2 – HigherLR_L2 | 37 | 30 | 106,99 detik |
| Dataset 3 | Exp 1 – Baseline | 38 | 31 | 26,52 detik |

Diagnostik train-validation:

| Dataset | Train RMSE | Validation RMSE | Train R² | Validation R² | Gap RMSE | Diagnosis notebook |
|---|---:|---:|---:|---:|---:|---|
| Dataset 1 | 1,0641 | 1,2454 | 0,9838 | 0,9793 | 17,04% | Overfitting; best epoch berada pada epoch terakhir sehingga kurva belum benar-benar mencapai titik berhenti yang meyakinkan |
| Dataset 2 | 0,5003 | 0,5004 | 0,9129 | 0,9129 | 0,01% | Generalisasi baik; best epoch 30 |
| Dataset 3 | 5,1517 | 5,4462 | 0,9815 | 0,9796 | 5,72% | Generalisasi cukup baik; best epoch 31 |

Pada Dataset 1, nilai validation loss masih mencapai nilai terbaik pada epoch terakhir yang dijalankan. Ini menunjukkan bahwa training dapat dieksplorasi lebih lanjut, walaupun model sudah memberikan hasil validation yang baik. Dataset 2 memiliki gap yang sangat kecil. Dataset 3 memiliki gap yang lebih besar daripada Dataset 2 tetapi masih relatif terkendali berdasarkan diagnosis notebook.

![Kurva optimasi MLP](./eda_plots/dl_2_optimization_training_curves.png)

#### 6.3.7 Ringkasan Model

Ketiga model MLP menggunakan dua hidden layer Dense, Batch Normalization, ReLU, Dropout, dan satu output linear. Perbedaan jumlah parameter terutama berasal dari dimensi input hasil encoding yang berbeda pada masing-masing dataset. Model MLP tidak menjadi model terpilih untuk aplikasi pada ketiga dataset, tetapi tetap dipertahankan sebagai pembanding deep learning sesuai ketentuan proyek.

---

## 7. EVALUATION [P]

### 7.1 Metrik Evaluasi

Karena target proyek berupa angka produktivitas kontinu, metrik yang digunakan adalah metrik regresi.

| Metrik | Fungsi | Alasan digunakan |
|---|---|---|
| **RMSE** | Mengukur akar rata-rata kuadrat selisih prediksi dan nilai aktual | Menjadi metrik utama karena memberi penalti lebih besar pada kesalahan yang besar dan selaras dengan objective optimasi model |
| **MAE** | Mengukur rata-rata nilai absolut selisih prediksi dan aktual | Memberikan gambaran besarnya kesalahan rata-rata dalam satuan ton/ha dan lebih mudah diinterpretasikan |
| **R²** | Mengukur proporsi variasi target yang dijelaskan oleh model dibandingkan baseline rata-rata | Membantu melihat kemampuan model menjelaskan variasi target; semakin mendekati 1 umumnya semakin baik |
| **MAPE** | Mengukur rata-rata kesalahan absolut relatif terhadap nilai aktual dalam persen | Dicatat sebagai metrik tambahan, tetapi dapat menjadi sangat besar ketika nilai aktual kecil |

Confusion matrix, accuracy, precision, recall, dan F1-score tidak digunakan karena proyek ini bukan klasifikasi. Metrik tersebut memerlukan label kelas, sedangkan target model adalah nilai produktivitas dalam ton/ha.

### 7.2 Hasil Evaluasi Model pada Test Set

Notebook `06_predict_evaluate.ipynb` mengevaluasi sembilan model-dataset menggunakan test set yang dipisahkan sebelumnya. Jumlah sampel test adalah 3.890 untuk Dataset 1, 149.966 untuk Dataset 2, dan 1.500 untuk Dataset 3.

**Dataset 1 – Crop Yield Prediction Dataset**

| Model | Test RMSE (ton/ha) | Test MAE (ton/ha) | Test R² | MAPE (%) |
|---|---:|---:|---:|---:|
| Baseline (Ridge) | 4,3567 | 3,0140 | 0,7512 | 88,26 |
| Advanced (XGBoost) | **1,2390** | **0,6319** | **0,9799** | **15,96** |
| Deep Learning (MLP) | 1,2586 | 0,6874 | 0,9792 | 17,50 |

Model terbaik pada Dataset 1 adalah XGBoost. Dibandingkan MLP sebagai runner-up, XGBoost memiliki Test RMSE sekitar 1,56% lebih rendah. Nilai R² 0,9799 menunjukkan model menjelaskan sekitar 97,99% variasi target pada test set. MAPE baseline sangat tinggi; karena target memiliki nilai kecil pada sebagian observasi, persentase kesalahan relatif dapat membesar. MAPE karena itu tidak digunakan sebagai satu-satunya dasar pemilihan model.

**Dataset 2 – Agriculture Crop Yield Dataset**

| Model | Test RMSE (ton/ha) | Test MAE (ton/ha) | Test R² | MAPE (%) |
|---|---:|---:|---:|---:|
| Baseline (Ridge) | **0,5005** | **0,3994** | **0,9128** | **11,56** |
| Advanced (XGBoost) | 0,5008 | 0,3997 | 0,9127 | 11,60 |
| Deep Learning (MLP) | 0,5010 | 0,3998 | 0,9126 | 11,61 |

Model terbaik pada Dataset 2 adalah Ridge. Perbedaan Test RMSE antara Ridge dan XGBoost hanya sekitar 0,07%, sehingga performanya dapat dikatakan sangat berdekatan. Dalam kondisi ini, model baseline yang lebih sederhana menjadi pilihan yang masuk akal.

**Dataset 3 – Smart Crop Yield Prediction Dataset**

| Model | Test RMSE (ton/ha) | Test MAE (ton/ha) | Test R² | MAPE (%) |
|---|---:|---:|---:|---:|
| Baseline (Ridge) | **5,0142** | **4,0359** | **0,9826** | **3,95** |
| Advanced (XGBoost) | 5,2310 | 4,2230 | 0,9811 | 4,16 |
| Deep Learning (MLP) | 5,2705 | 4,2436 | 0,9808 | 4,15 |

Model terbaik pada Dataset 3 adalah Ridge. Test RMSE Ridge sekitar 4,14% lebih rendah dibandingkan XGBoost sebagai runner-up. Nilai R² 0,9826 menunjukkan bahwa model menjelaskan sekitar 98,26% variasi target pada test set.

**Ringkasan model terbaik per dataset**

| Dataset | Model terbaik | Test RMSE (ton/ha) | Test MAE (ton/ha) | Test R² | Runner-up | Keunggulan RMSE dibanding runner-up |
|---|---|---:|---:|---:|---|---:|
| Dataset 1 | XGBoost | 1,2390 | 0,6319 | 0,9799 | MLP | 1,56% |
| Dataset 2 | Ridge | 0,5005 | 0,3994 | 0,9128 | XGBoost | 0,07% |
| Dataset 3 | Ridge | 5,0142 | 4,0359 | 0,9826 | XGBoost | 4,14% |

### 7.3 Perbandingan Sembilan Model, Waktu Training/Tuning, dan Inference

| Dataset | Model | Test RMSE | Test MAE | Test R² | Durasi training/tuning tercatat (detik) | Inference seluruh test (detik) | Inference (ms/1.000 sampel) |
|---|---|---:|---:|---:|---:|---:|---:|
| Dataset 1 | Ridge | 4,3567 | 3,0140 | 0,7512 | 3,7126 | 0,0014 | 0,367 |
| Dataset 1 | XGBoost | 1,2390 | 0,6319 | 0,9799 | 20,2700 | 0,0599 | 15,388 |
| Dataset 1 | MLP | 1,2586 | 0,6874 | 0,9792 | 54,1000 | 0,8675 | 223,004 |
| Dataset 2 | Ridge | 0,5005 | 0,3994 | 0,9128 | 23,9342 | 0,0105 | 0,070 |
| Dataset 2 | XGBoost | 0,5008 | 0,3997 | 0,9127 | 87,8900 | 0,3605 | 2,404 |
| Dataset 2 | MLP | 0,5010 | 0,3998 | 0,9126 | 106,9900 | 1,3495 | 8,999 |
| Dataset 3 | Ridge | 5,0142 | 4,0359 | 0,9826 | 0,8079 | 0,0004 | 0,249 |
| Dataset 3 | XGBoost | 5,2310 | 4,2230 | 0,9811 | 16,6400 | 0,0059 | 3,942 |
| Dataset 3 | MLP | 5,2705 | 4,2436 | 0,9808 | 26,5200 | 0,8037 | 535,776 |

**Catatan interpretasi waktu:** kolom durasi dari CSV mengambil waktu tuning untuk Ridge dan XGBoost, sedangkan untuk MLP mengambil waktu training final. Angka ini bukan pengukuran fit-time yang sepenuhnya sebanding. Pengukuran inference dilakukan untuk satu batch penuh test set dan juga dinormalisasi menjadi milidetik per 1.000 sampel. Pada notebook, prediksi XGBoost diukur pada CPU, sementara MLP berjalan dalam lingkungan TensorFlow dengan GPU terdeteksi. Karena perangkat dan jalur komputasinya tidak identik, perbandingan inference time sebaiknya dipakai sebagai gambaran dari eksperimen ini, bukan benchmark perangkat keras yang sepenuhnya terkontrol.

![Perbandingan Test RMSE dan R2](./eda_plots/eval_1_test_model_comparison.png)

### 7.4 Analisis Hasil

#### 1. Model terbaik

Tidak ada satu model yang unggul pada semua dataset. XGBoost lebih baik pada Dataset 1, sedangkan Ridge menjadi pilihan terbaik pada Dataset 2 dan Dataset 3. Hal ini menunjukkan bahwa pemilihan model perlu mempertimbangkan karakteristik dataset, bukan hanya kompleksitas algoritma.

#### 2. Perbandingan dengan baseline

Pada Dataset 1, XGBoost menunjukkan peningkatan yang jelas dibanding Ridge. Test RMSE turun dari 4,3567 menjadi 1,2390 ton/ha dan R² meningkat dari 0,7512 menjadi 0,9799. Hal ini mengindikasikan bahwa pola Dataset 1 lebih terbantu oleh model non-linear.

Pada Dataset 2, ketiga model menghasilkan metrik yang hampir sama. Ridge sedikit lebih baik daripada XGBoost dan MLP, sehingga penggunaan model yang lebih kompleks belum memberikan keuntungan yang berarti pada dataset tersebut.

Pada Dataset 3, Ridge juga menjadi model terbaik. XGBoost dan MLP tidak memberikan peningkatan dibandingkan baseline yang telah dituning.

#### 3. Trade-off performa dan kompleksitas

Ridge memiliki struktur lebih sederhana dan waktu inferensi yang rendah pada pengujian notebook. XGBoost memberikan peningkatan performa yang berarti pada Dataset 1, tetapi memerlukan proses tuning lebih lama dan inference lebih berat dibanding Ridge dalam pengukuran ini. MLP membutuhkan pelatihan dan inference yang lebih lama pada seluruh dataset dan tidak menjadi model terbaik berdasarkan Test RMSE. Dengan demikian, deep learning tidak otomatis menghasilkan performa lebih baik pada data tabular.

#### 4. Error analysis

Residual didefinisikan sebagai nilai aktual dikurangi prediksi. Rata-rata residual mendekati nol pada ketiga model terbaik, tetapi sebaran error tetap berbeda.

| Dataset | Model terbaik | Mean residual bias | Std residual | Median absolute error | P90 absolute error | P95 absolute error | Maximum absolute error |
|---|---|---:|---:|---:|---:|---:|---:|
| Dataset 1 | XGBoost | 0,0305 | 1,2386 | 0,3136 | 1,4543 | 2,2982 | 20,7169 |
| Dataset 2 | Ridge | 0,0010 | 0,5005 | 0,3378 | 0,8235 | 0,9823 | 2,1052 |
| Dataset 3 | Ridge | -0,0349 | 5,0141 | 3,4268 | 8,3142 | 9,9045 | 16,7204 |

Mean residual positif pada Dataset 1 dan Dataset 2 menunjukkan kecenderungan underprediction tipis secara rata-rata, sedangkan mean residual negatif pada Dataset 3 menunjukkan kecenderungan overprediction tipis. Dataset 1 memiliki maximum absolute error sebesar 20,7169 ton/ha. Salah satu contoh error terbesar adalah observasi dengan hasil aktual 42,6047 ton/ha dan prediksi 21,8878 ton/ha, dengan kategori wilayah El Salvador dan komoditas kentang. Kasus tersebut memperlihatkan bahwa sebagian kecil observasi masih dapat menghasilkan selisih prediksi yang besar walaupun metrik rata-rata model baik.

#### 5. Generalization gap dan overfitting

Perbandingan validation dan test pada model terbaik:

| Dataset | Model terbaik | Validation RMSE | Test RMSE | Perubahan Test vs Validation |
|---|---|---:|---:|---:|
| Dataset 1 | XGBoost | 1,2124 | 1,2390 | +2,20% |
| Dataset 2 | Ridge | 0,4999 | 0,5005 | +0,11% |
| Dataset 3 | Ridge | 5,0935 | 5,0142 | -1,56% |

Perbedaan validation-test relatif kecil untuk model terpilih. Dataset 1 mengalami kenaikan RMSE sebesar 2,20% pada test, Dataset 2 naik 0,11%, sedangkan Dataset 3 memperoleh nilai test sedikit lebih baik dari validation. Hasil ini mengindikasikan bahwa performa model terpilih cukup stabil terhadap pemisahan test yang digunakan.

Walaupun demikian, pada Dataset 1 terdapat gap antara Train RMSE XGBoost setelah tuning (0,7621) dan Validation RMSE (1,2124), serta gap MLP 17,04%. Hal ini menunjukkan potensi overfitting pada proses training, meskipun hasil akhir test XGBoost tetap baik. Pada Dataset 2, Ridge dan MLP memiliki gap train-validation yang sangat kecil. Pada Dataset 3, Ridge memiliki gap yang kecil dan MLP menunjukkan gap 5,72% pada validation.

#### 6. Kesesuaian inductive bias

- **Ridge:** Sesuai untuk Dataset 2 dan Dataset 3 karena dapat memberikan hasil yang stabil dengan struktur linear yang sederhana. Performa Ridge yang sedikit lebih baik menunjukkan bahwa kompleksitas tambahan tidak selalu dibutuhkan.
- **XGBoost:** Paling sesuai untuk Dataset 1 karena mampu menangkap hubungan non-linear dan interaksi fitur yang lebih rumit. Perbedaan performa terhadap Ridge pada Dataset 1 cukup besar.
- **MLP:** Mampu mencapai performa yang mendekati XGBoost pada Dataset 1, tetapi tidak mengungguli model terpilih pada ketiga dataset. MLP juga membutuhkan waktu inference lebih tinggi dalam pengukuran eksperimen ini.

![Aktual vs prediksi test set](./eda_plots/eval_2_test_actual_vs_predicted.png)

![Residual dan generalization gap](./eda_plots/eval_3_residual_and_generalization.png)

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Iterasi yang dilakukan dalam proyek lebih banyak berlangsung berdasarkan hasil validation dan cross-validation sebelum test set dibuka untuk evaluasi akhir.

| Temuan | Tahap yang ditinjau | Tindakan yang telah dilakukan | Dampak yang terukur |
|---|---|---|---|
| Performa Linear Regression pada Dataset 1 belum mampu menangkap seluruh pola data | [M/O] | Membandingkan Linear Regression dan Ridge melalui GridSearchCV; membangun XGBoost sebagai model non-linear | Ridge tidak mengubah skor baseline secara berarti, sedangkan XGBoost meningkatkan validation RMSE Dataset 1 dari 1,9493 menjadi 1,2124 |
| Konfigurasi XGBoost awal belum optimal pada Dataset 1 dan Dataset 3 | [O] | RandomizedSearchCV 12 kandidat dengan 3-fold CV, regularisasi, dan early stopping | Validation RMSE membaik 37,80% pada Dataset 1 dan 0,72% pada Dataset 3; Dataset 2 berubah sangat kecil |
| MLP awal masih dapat ditingkatkan | [O] | Menstandarkan target, membandingkan tiga konfigurasi, lalu memakai EarlyStopping, ReduceLROnPlateau, dan ModelCheckpoint | Validation RMSE MLP membaik 22,68% pada Dataset 1, 0,35% pada Dataset 2, dan 2,75% pada Dataset 3 dibanding training awal |
| Model terbaik tidak sama pada semua dataset | [M] | Memilih model berdasarkan evaluasi tiap dataset, bukan memaksakan satu model untuk semuanya | Prototipe memakai XGBoost pada Dataset 1 dan Ridge pada Dataset 2 serta Dataset 3 |

Test set dipertahankan sebagai evaluasi akhir dan tidak digunakan untuk mengulang tuning. Jika perbaikan lanjutan dilakukan berdasarkan hasil test ini, proses tersebut harus dianggap sebagai eksperimen baru dan memerlukan validasi/test terpisah agar evaluasi tetap objektif.

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

Berdasarkan eksperimen pada tiga dataset, model terbaik berbeda untuk masing-masing dataset. XGBoost merupakan model terbaik untuk Dataset 1, sedangkan Ridge menjadi model terbaik untuk Dataset 2 dan Dataset 3. Hasil ini menunjukkan bahwa model yang lebih kompleks tidak selalu memberikan hasil lebih baik. Pemilihan model sebaiknya mengikuti pola dan karakteristik data yang digunakan.

Pada test set, XGBoost Dataset 1 memperoleh RMSE 1,2390 ton/ha dan R² 0,9799. Ridge Dataset 2 memperoleh RMSE 0,5005 ton/ha dan R² 0,9128. Ridge Dataset 3 memperoleh RMSE 5,0142 ton/ha dan R² 0,9826. Hasil tersebut menunjukkan bahwa model dapat mempelajari hubungan pada dataset yang diuji, tetapi belum membuktikan bahwa model dapat langsung digunakan untuk semua wilayah atau kondisi pertanian di luar data.

### 8.2 Pencapaian Goals

| Goal | Status | Keterangan |
|---|---|---|
| Menyiapkan tiga dataset | Tercapai | Cleaning, feature engineering, transformasi, dan split telah dilakukan |
| Membangun tiga keluarga model | Tercapai | Baseline, XGBoost, dan MLP dijalankan pada ketiga dataset |
| Optimasi model | Tercapai | GridSearchCV, RandomizedSearchCV, dan eksperimen MLP tersedia |
| Evaluasi test set | Tercapai | Sembilan model-dataset dievaluasi dan disimpan dalam CSV |
| Menentukan model terbaik | Tercapai | Pemilihan model dilakukan per dataset |
| Prototipe aplikasi | Tersedia pada repository | Backend FastAPI dan frontend web menyediakan prediksi tunggal, batch CSV, serta tabel benchmark |
| Fusi penginderaan jauh dan cuaca in situ | Belum tercapai pada implementasi saat ini | Belum terlihat sumber citra satelit/fitur NDVI-EVI dan belum ada integrasi data satelit dengan cuaca lapangan |
| Prediksi kerentanan pangan secara langsung | Belum tercapai secara penuh | Model memprediksi hasil panen; status kerentanan pada antarmuka merupakan aturan ambang terhadap skenario normal, bukan classifier terlatih |

### 8.3 Key Insights

**Insight dari data:**

- Dataset 1 memiliki variasi wilayah dan komoditas yang cukup beragam serta distribusi target yang miring ke kanan.
- Korelasi linear fitur cuaca tunggal terhadap hasil panen pada Dataset 1 rendah, sehingga hubungan antarfitur tidak cukup dijelaskan oleh korelasi satu variabel.
- Tiga dataset memiliki struktur fitur dan distribusi target berbeda, sehingga pemodelan dan evaluasi dilakukan secara terpisah.

**Insight dari modeling:**

- XGBoost memberikan peningkatan paling nyata pada Dataset 1.
- Ridge sudah memadai pada Dataset 2 dan Dataset 3; model yang lebih kompleks tidak memberikan peningkatan berarti.
- MLP berhasil dilatih dan dioptimasi, tetapi tidak menjadi model dengan Test RMSE terendah pada dataset yang diuji.

### 8.4 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan kunci | Pelajaran |
|---|---|---|
| **[L] Learning Problem** | Target ditetapkan sebagai produktivitas hasil panen per hektare dan tiga dataset diproses terpisah | Definisi target dan karakteristik tiap dataset harus jelas sebelum modeling |
| **[M] Model Design** | Membandingkan Ridge, XGBoost, dan MLP | Model paling kompleks belum tentu paling sesuai untuk semua dataset |
| **[O] Optimization** | Menggunakan GridSearchCV, RandomizedSearchCV, dan eksperimen MLP | Tuning memberikan dampak berbeda pada tiap dataset; perlu dilihat melalui validation set |
| **[P] Predict & Evaluate** | Menguji sembilan model-dataset dan memilih pemenang per dataset | Evaluasi test perlu menjaga pemisahan data dan disertai analisis residual, generalisasi, serta batasan metrik |

### 8.5 Kontribusi Proyek

**Manfaat praktis:** Prototipe aplikasi menyediakan sarana untuk memasukkan parameter pertanian dan memperoleh estimasi produktivitas hasil panen. Aplikasi juga mendukung unggah CSV untuk prediksi batch dan menampilkan ringkasan perbandingan model.

**Kontribusi terhadap SDGs:** Proyek mendukung analisis produktivitas pertanian yang relevan dengan SDG 2 dan SDG 13 secara tidak langsung. Prediksi dapat menjadi informasi awal dalam memahami potensi hasil panen pada kondisi parameter tertentu. Namun, proyek belum mengukur peningkatan ketahanan pangan atau dampak kebijakan di lapangan.

**Pembelajaran:** Proyek memberikan pengalaman mengenai proses ML end-to-end, mulai dari pemahaman dan persiapan data, pemilihan model, optimasi, evaluasi, analisis error, hingga integrasi model ke dalam prototipe aplikasi.

---

## 9. FUTURE WORK

Pengembangan berikutnya dapat difokuskan pada beberapa hal berikut.

### 9.1 Pengembangan Data

1. Mengintegrasikan data penginderaan jauh yang relevan, misalnya citra satelit atau indeks vegetasi seperti NDVI/EVI, jika judul proyek tetap menggunakan istilah fusi penginderaan jauh.
2. Menggabungkan data cuaca *in situ* berdasarkan lokasi dan waktu yang sama dengan observasi citra satelit.
3. Menambahkan variabel tanah, kalender tanam, varietas tanaman, serta data pengelolaan pertanian yang tervalidasi.
4. Menggunakan skema pembagian data berdasarkan tahun atau wilayah untuk menguji kemampuan generalisasi pada periode/lokasi yang belum pernah dilihat.

### 9.2 Pengembangan Model dan Evaluasi

1. Menguji model pada data eksternal atau periode waktu yang benar-benar berbeda.
2. Melakukan analisis error lebih rinci berdasarkan wilayah dan komoditas.
3. Meninjau observasi dengan error sangat besar dan memeriksa apakah berasal dari pencatatan, perbedaan kondisi pertanian, atau keterbatasan fitur.
4. Mengeksplorasi tuning MLP lebih lanjut, khususnya Dataset 1 yang masih menunjukkan gap train-validation.
5. Menambahkan interval ketidakpastian prediksi agar pengguna tidak hanya menerima satu angka estimasi.

### 9.3 Pengembangan Aplikasi

1. Memperluas validasi input agar rentang nilai dan kategori yang dimasukkan sesuai dengan domain dataset.
2. Menampilkan sumber model, dataset, satuan, dan batas penggunaan hasil prediksi secara lebih jelas.
3. Menyediakan penyimpanan riwayat prediksi bila dibutuhkan.
4. Menguji API dan aplikasi pada lingkungan deployment yang konsisten.

### 9.4 Pengembangan Indikator Kerentanan

Apabila tujuan berikutnya adalah mengukur kerentanan pangan, definisi target kerentanan perlu dirumuskan secara terpisah dan didukung label atau indikator yang dapat dipertanggungjawabkan. Label “risiko tinggi”, “anomali moderat”, dan “stabil” pada prototipe saat ini hanya berasal dari aturan perubahan persentase estimasi terhadap skenario normal. Aturan tersebut bukan hasil pelatihan classifier dan belum divalidasi sebagai ukuran risiko gagal panen atau kerentanan pangan.

---

## 10. REPRODUCIBILITY

### 10.1 GitHub Repository

**Repository:** https://github.com/DheandraKhairunnisaP/DataScience-ProjectUAS

Struktur utama repository yang diperiksa:

```text
DataScience-ProjectUAS/
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── predictor.py
├── data/
│   ├── raw/
│   │   ├── Crop Yield Prediction Dataset/
│   │   ├── agriculture_dataset.csv
│   │   ├── crop_yield.csv
│   │   └── crop_yield_dataset.csv
│   ├── processed_data/
│   │   ├── dataset_1_preprocessor.pkl
│   │   ├── dataset_2_preprocessor.pkl
│   │   └── dataset_3_preprocessor.pkl
│   └── test-app/
├── docs/
│   ├── eda_plots/
│   ├── eval_results/
│   ├── 09_LAMPIRAN_B.md
│   ├── 09_minggu9.md
│   └── Laporan_Proyek_ML_LMOP.md
├── frontend/
│   ├── css/
│   ├── js/
│   └── index.html
├── models/
│   ├── tuned_baseline_dataset_2.pkl
│   ├── tuned_baseline_dataset_3.pkl
│   └── xgb_tuned_dataset_1.pkl
├── notebook/
│   ├── 01_learning_problem_eda.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_design_advanced_ml.ipynb
│   ├── 03_model_design_baseline_ml.ipynb
│   ├── 04_deep_learning_design.ipynb
│   ├── 04_tuning_advanced_ml.ipynb
│   ├── 04_tuning_baseline_ml.ipynb
│   ├── 05_deep_learning_optimization.ipynb
│   └── 06_predict_evaluate.ipynb
├── .gitignore
├── Dockerfile
├── readme.md
└── requirements.txt
```

### 10.2 Environment dan Dependencies

File `requirements.txt` pada repository berisi dependensi backend aplikasi:

```text
fastapi==0.115.6
uvicorn[standard]==0.34.0
scikit-learn==1.6.1
xgboost>=3.0.0
pandas==2.2.3
numpy==2.1.3
joblib==1.4.2
python-multipart==0.0.20
```

Notebook juga menggunakan library tambahan seperti TensorFlow/Keras, Matplotlib, Seaborn, dan PyTorch untuk pemeriksaan ketersediaan CUDA pada eksperimen XGBoost. Karena `requirements.txt` yang ada difokuskan untuk backend aplikasi, file tersebut belum mencatat seluruh dependensi dan versi lingkungan eksperimen notebook secara lengkap.


### 10.3 Reproducibility Checklist
- [x] Random seed ditetapkan (misal 42) di semua library
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir
- [x] Test set tidak dipakai saat training/tuning
- [x] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle | Aktivitas | Deliverable / Checkpoint |
|--------|-----------------|-----------|--------------------------|
| **1** | **L** – Learning Problem | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2** | **L** – Data | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5) | Notebook data preparation + repo GitHub dibuat |
| **3** | **M** – Model Design | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2) | Hasil baseline & advanced pada validation set. **Checkpoint 2** |
| **4** | **M → O** | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5) | Model DL berjalan end-to-end (training awal) |
| **5** | **O** – Optimization | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7) | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10) | Laporan final + GitHub + video + presentasi |

**Catatan untuk dosen:**
- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen | Isian Mahasiswa |
|---|---|
| Nama / NIM | Dheandra Khairunnisa Pambudi / 244311009 <br/> Dzakwan Daris Fakhruddin / 244311011 |
| Judul ide | Fusi Data Penginderaan Jauh dan Parameter Cuaca In Situ untuk Prediksi Kerentanan Pangan Terhadap Anomali Iklim |
| SDG dan target yang dipilih | Proyek ini berfokus utama pada *Goal 2 Zero Hunger* dengan target untuk menjamin sistem produksi pangan yang berkelanjutan dan memperkuat kapasitas adaptasi terhadap perubahan iklim serta cuaca ekstrem, didukung oleh *Goal 13 Climate Action* khususnya target terkait penguatan ketahanan terhadap bahaya bencana iklim. |
| Masalah nyata yang diangkat | Pergeseran musim dan kemarau berkepanjangan memicu tingginya risiko gagal panen komoditas pangan pokok, sehingga ketiadaan sistem peramalan dini berbasis iklim menghambat langkah antisipasi petani dan pembuat kebijakan dalam mendistribusikan air, pupuk, serta cadangan logistik pangan. |
| Tugas ML (Target dan jenis tugas) | - Supervised Learning berupa Regresi (Regression) <br/> - Nilai estimasi hasil panen tanaman pangan (crop yield) per satuan luas lahan dengan satuan hektogram per hektar (hg/ha) berdasarkan variabel iklim, curah hujan, suhu, dan input agronomis |
| Objective dan metrik utama | Model dioptimasi untuk meminimalkan fungsi kerugian Mean Squared Error atau Root Mean Squared Error, sedangkan performa akhir dievaluasi menggunakan metrik Root Mean Squared Error, Mean Absolute Error, dan nilai R-squared untuk mengukur persentase variansi hasil panen yang berhasil dijelaskan. |
| Dataset (sumber, URL, ukuran, jenis data) | - [Kaggle Crop Yield Prediction Dataset](https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset) <br/> - Ukuran: 28.242 baris data dan 7 kolom fitur (Area, Item, Year, hg/ha_yield, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp), ukuran file sekitar 1,2 MB <br/> - Jenis Data: Data tabular (CSV) <br/><br/>- [Agriculture Crop Yield Dataset](https://www.kaggle.com/datasets/samuelotiattakorah/agriculture-crop-yield) <br/> - Ukuran: 1.000.000 baris data dan 10 kolom fitur (mencakup curah hujan, temperatur, pupuk NPK, irigasi, dan hari tanam), ukuran file sekitar 78 MB <br/> - Jenis Data: Data tabular (CSV) <br/> <br/> - [Smart Crop Yield Prediction Dataset](https://www.kaggle.com/datasets/miadul/smart-crop-yield-predication-dataset). <br/> - Ukuran: 1.000 baris data dan 10 kolom fitur (mencakup kelembapan udara, pH tanah, suhu lingkungan, dan takaran pupuk), ukuran file sekitar 75 KB <br/> - Jenis Data: Data tabular (CSV) |
| Rencana tiga model (baseline / advanced / deep learning) | - Linear Regression sebagai pembanding dasar korelasi linear <br/><br/> - XGBoost Regressor atau XGBoost Regressor untuk menangkap pola non linear dan ambang batas anomali cuaca <br/><br/> - deep learning berupa Multilayer Perceptron minimal dua lapisan tersembunyi yang memanfaatkan fungsi aktivasi ReLU serta teknik regularisasi Dropout dan Batch Normalization. |
| Risiko dan pertimbangan etika (bias, privasi) | Risiko utama terletak pada potensi bias representasi wilayah akibat kelengkapan pencatatan stasiun cuaca yang timpang serta risiko kesalahan prediksi hasil panen yang dapat memengaruhi alokasi bantuan, sementara aspek privasi tetap aman karena data yang diolah merupakan agregat statistik makro tanpa informasi identitas pribadi. |
| Referensi awal (minimal 2) | [Khaki, S., dan Wang, L. (2019). Crop yield prediction using deep neural networks. Frontiers in Plant Science, 10, 621.](https://doi.org/10.3389/fpls.2019.00621) <br/><br/> [Van Klompenburg, T., Kassahun, A., dan Catal, C. (2020). Crop yield prediction using machine learning: A systematic literature review. Computers and Electronics in Agriculture, 177, 105709.](https://doi.org/10.1016/j.compag.2020.105709) <br/><br/> [Goodfellow, I., Bengio, Y., dan Courville, A. (2016). Deep Learning. MIT Press.](http://repo.darmajaya.ac.id/4189/1/Deep%20learning_%20adaptive%20computation%20and%20machine%20learning%20%28%20PDFDrive%20%29.pdf) |

Kriteria persetujuan dosen:
- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
