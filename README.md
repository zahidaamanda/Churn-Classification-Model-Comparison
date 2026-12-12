# Prediksi Customer Churn pada Layanan Telekomunikasi

**Analisis Perbandingan Kinerja Algoritma Naive Bayes, Random Forest, dan K-Nearest Neighbors (KNN) dalam Memprediksi Pelanggan Berhenti Berlangganan**

Project Akhir Kecerdasan Artifisial, Semester Gasal 2026/2027, S1 Sains Data, Universitas Negeri Surabaya.

## Identitas Kelompok

- **Kelompok:** Kelompok 1 (2025G)
- **Anggota:**
  1. **Kezia Afiya Aulia** — `25031554031`
  2. **Zahida Amanda Rahma** — `25031554033`
  3. **Thessalonica Alexandra Dominique Rebecca** — `25031554084`

---

## Latar Belakang dan Tujuan

Mempertahankan pelanggan lama umumnya lebih murah daripada mencari pelanggan baru. Project ini membangun model klasifikasi untuk mengenali pelanggan yang berisiko *churn*, sehingga program retensi dapat diprioritaskan.

1. Membandingkan kinerja Naive Bayes, Random Forest, dan KNN.
2. Menganalisis pengaruh penanganan ketidakseimbangan kelas.
3. Menentukan algoritma terbaik dan faktor yang berpengaruh terhadap churn.

---

## Dataset

Berkas `telecom_customer_churn.csv` berisi **7.043 baris × 38 kolom**.

| Tahap | Perlakuan |
|---|---|
| Target | `Churned` = 1 dan `Stayed` = 0. Status `Joined` dikeluarkan |
| Kebocoran target | `Customer Status`, `Churn Category`, dan `Churn Reason` tidak dipakai sebagai fitur |
| Pengenal dan lokasi | `Customer ID`, `City`, `Zip Code`, `Latitude`, dan `Longitude` dibuang |
| Redundansi | `Total Revenue` dibuang |
| Nilai kosong struktural | Diisi `No Offer`, `No Phone Service`, `No Internet Service`, atau 0 |
| Anomali | `Monthly Charge` negatif diubah menjadi `NaN`, lalu diimputasi median |

Data bersih berisi **6.589 pelanggan** dengan **29 fitur** (11 numerik dan 18 kategorikal). Proporsi churn **28,37%**.

---

## Metode

1. **Pembagian data:** 80% latih (5.271) dan 20% uji (1.318), *stratified*, `random_state = 42`.
2. **Pra-pemrosesan:** median dan Min-Max untuk fitur numerik, modus dan *one-hot encoding* untuk fitur kategorikal (menjadi 64 fitur). Parameter dipelajari dari data latih saja.
3. **Skenario:**
   - **S1:** tanpa penanganan *imbalance*.
   - **S2:** SMOTE di dalam *pipeline*, hanya pada lipatan latih.
   - **S3:** *class weighting*.
4. **Tuning:** `GridSearchCV`, 5-fold *stratified*, dengan skor F1 kelas churn.
5. **Metrik:** Precision, Recall, F1 (metrik utama), dan ROC-AUC.

| Algoritma | Ruang pencarian |
|---|---|
| Naive Bayes (Gaussian) | `var_smoothing`: 1e-9 sampai 1e-4 |
| Random Forest | `n_estimators`: 200, 400; `max_depth`: None, 10, 20; `min_samples_leaf`: 1, 3 |
| KNN | `n_neighbors`: 5, 9, 15, 25; `metric`: euclidean, manhattan |

---

## Hasil pada Data Uji

| Skenario | Model | Precision | Recall | F1 | ROC-AUC | CV F1 (mean ± std) |
|---|---|---:|---:|---:|---:|---:|
| S1 | Naive Bayes | 0,554 | 0,872 | 0,678 | 0,868 | 0,666 ± 0,013 |
| S1 | Random Forest | 0,843 | 0,634 | 0,724 | 0,923 | 0,756 ± 0,018 |
| S1 | KNN | 0,666 | 0,725 | 0,694 | 0,869 | 0,681 ± 0,015 |
| S2 | Naive Bayes | 0,564 | 0,840 | 0,674 | 0,871 | 0,680 ± 0,009 |
| **S2** | **Random Forest** | **0,754** | **0,730** | **0,742** | **0,923** | **0,766 ± 0,017** |
| S2 | KNN | 0,546 | 0,848 | 0,664 | 0,864 | 0,659 ± 0,011 |
| S3 | Naive Bayes | 0,545 | 0,874 | 0,671 | 0,868 | 0,664 ± 0,015 |
| S3 | Random Forest | 0,710 | 0,767 | 0,738 | 0,923 | 0,769 ± 0,015 |
| S3 | KNN | 0,526 | 0,866 | 0,654 | 0,869 | 0,658 ± 0,011 |

## Kesimpulan

- **Model terbaik** berdasarkan F1 uji adalah **Random Forest dengan SMOTE**. Dari 374 pelanggan churn di data uji, 273 terdeteksi dan 101 terlewat, dengan 89 alarm palsu.
- Selisih Random Forest S2 dan S3 sangat kecil. S3 memiliki Recall dan CV F1 sedikit lebih tinggi.
- Pada Random Forest dan KNN, SMOTE maupun *class weighting* menaikkan Recall tetapi menurunkan Precision. F1 Random Forest naik tipis, sedangkan F1 KNN turun.
- Pada data latih maupun uji, churn adalah kelas minoritas, sehingga *accuracy* tidak dipakai sebagai penentu.

---

## Struktur Folder

```text
.
├── README.md
├── Main Code.ipynb
├── telecom_customer_churn.csv
└── hasil_churn/                    # dibuat otomatis
    ├── hasil_evaluasi.csv
    ├── parameter_terbaik.csv
    ├── feature_importance_S1.csv
    ├── feature_importance_S2.csv
    └── feature_importance_S3.csv
```

---

## Cara Menjalankan

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn jinja2 jupyter
```

1. Letakkan `telecom_customer_churn.csv` sejajar dengan notebook, atau ubah `DATA_PATH`.
2. Buka `Main Code.ipynb` di Jupyter, VS Code, atau Google Colab.
3. Jalankan seluruh sel secara berurutan (**Run All**). Proses tuning memerlukan waktu.
4. Periksa hasil di folder `hasil_churn/`.

Daftar pustaka lengkap tersedia di bagian akhir notebook.
