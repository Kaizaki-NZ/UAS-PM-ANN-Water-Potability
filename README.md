# Klasifikasi Kelayakan Air Minum dengan Artificial Neural Network (ANN)

Project UAS **Pembelajaran Mesin (C31010503)** — Institut Teknologi PLN
Khalil Amin Adillah · 202431059 · Kelas B

## Ringkasan

Model ANN untuk memprediksi apakah sampel air **layak minum** (`Potability = 1`) atau **tidak layak** (`0`) berdasarkan 9 parameter fisika-kimia air. Tujuannya sebagai alat *screening* awal sebelum uji laboratorium.

- **Dataset:** [Water Quality — Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability) (Aditya Kadiwal, lisensi CC0: Public Domain), 3.276 baris × 10 kolom
- **Tahapan:** Data Collecting → EDA → Data Preprocessing → Model Training → Model Evaluation → Deployment → Monitoring
- **Model:** `MLPClassifier` (scikit-learn), Min-Max scaling, GridSearchCV 5-fold

## Struktur repositori

```
├── notebook/UAS_PM_ANN_Water_Potability.ipynb   # notebook utama (sudah berisi output)
├── data/water_potability.csv                    # dataset asli dari Kaggle
├── hasil/                                       # grafik & data hasil preprocessing
├── scripts/
│   ├── soal1_eda_preparation.py                 # EDA + imputasi median + capping IQR
│   └── soal2_hitung_manual_ann.py               # verifikasi hitung manual ANN 2-2-1
├── requirements.txt
└── README.md
```

## Cara menjalankan

```bash
pip install -r requirements.txt
jupyter notebook notebook/UAS_PM_ANN_Water_Potability.ipynb
```

Jalankan **Restart & Run All**. Notebook membaca data dari `../data/` dan menyimpan grafik ke `../hasil/`.

## Data preparation

| Masalah | Kondisi awal | Penanganan |
|---|---|---|
| Missing value | `ph` 491 (14,99%), `Sulfate` 781 (23,84%), `Trihalomethanes` 162 (4,95%) | Imputasi median per kolom |
| Outlier | Ada di semua 9 fitur, 325 baris (9,92%) | Capping ke batas IQR (1,5 × IQR) |

## Hasil (data uji, 656 baris)

| | Prediksi 1 | Prediksi 0 |
|---|---|---|
| **Aktual 1** | TP = 90 | FN = 166 |
| **Aktual 0** | FP = 60 | TN = 340 |

| Metrik | Nilai |
|---|---|
| Accuracy | 0,6555 (baseline kelas mayoritas: 0,6098) |
| Precision (layak) | 0,6000 |
| Recall (layak) | 0,3516 |
| F1 (layak) | 0,4433 |

Model terbaik: hidden layer (64, 32), ReLU, alpha 0,01, 330 epoch. Model mengungguli baseline, tetapi performanya terbatas karena korelasi fitur dengan target sangat lemah (|r| ≤ 0,0337).

Notebook juga berisi **verifikasi NumPy** dari hitung manual ANN 2-2-1 (1 iterasi backpropagation), dan hasilnya identik dengan perhitungan manual di lembar jawaban.

## Penggunaan AI

Pengerjaan project ini dibantu AI (Claude) untuk penyusunan kode, perhitungan, dan draf penjelasan. Rincian pemanfaatannya dilaporkan di lembar jawaban UAS.
