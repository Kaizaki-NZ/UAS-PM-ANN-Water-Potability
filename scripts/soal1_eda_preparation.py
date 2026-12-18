"""
Soal 1 — EDA (1c) dan Data Preparation (1d)
Dataset : Water Quality (water_potability.csv) — Kaggle
Cara pakai (dari folder utama proyek):
    python scripts/soal1_eda_preparation.py
Output : grafik PNG dan data bersih di folder hasil/
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # hapus baris ini jika dijalankan di Jupyter
import matplotlib.pyplot as plt
import seaborn as sns

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "water_potability.csv")
OUT = os.path.join(BASE, "hasil")
os.makedirs(OUT, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

df = pd.read_csv(DATA)
fitur = df.columns.drop("Potability")

# ---------------- 1a & 1c: kondisi awal ----------------
print("Ukuran data:", df.shape)
df.info()
print(df.describe().T.round(4))

missing = pd.DataFrame({
    "jumlah_missing": df.isnull().sum(),
    "persen_missing": (df.isnull().mean() * 100).round(2),
})
print(missing)
print("Baris dengan >=1 missing:", df.isnull().any(axis=1).sum())
print(df["Potability"].value_counts())

# Deteksi outlier dengan aturan IQR (1,5 x IQR)
batas = {}
for kolom in fitur:
    q1, q3 = df[kolom].quantile([0.25, 0.75])
    iqr = q3 - q1
    batas[kolom] = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
outlier = pd.Series({k: ((df[k] < lo) | (df[k] > hi)).sum() for k, (lo, hi) in batas.items()},
                    name="jumlah_outlier_IQR")
print(outlier)

# ---------------- 1c: Grafik 1 — Boxplot ----------------
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, kolom in zip(axes.ravel(), fitur):
    sns.boxplot(y=df[kolom], ax=ax, color="#7FB3D5")
    ax.set_title(f"{kolom}  (outlier IQR: {outlier[kolom]})")
    ax.set_ylabel("")
fig.suptitle("Grafik 1. Boxplot 9 fitur — titik di luar 'kumis' = outlier (aturan 1,5 x IQR)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "grafik1_boxplot.png"), dpi=150)

# ---------------- 1c: Grafik 2 — Histogram per kelas ----------------
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, kolom in zip(axes.ravel(), fitur):
    sns.histplot(data=df, x=kolom, hue="Potability", bins=30, kde=True,
                 stat="density", common_norm=False, ax=ax, palette={0: "#E74C3C", 1: "#2E86C1"})
    ax.set_xlabel("")
    ax.set_title(kolom)
fig.suptitle("Grafik 2. Histogram fitur per kelas (0 = tidak layak, 1 = layak)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "grafik2_histogram_per_kelas.png"), dpi=150)

# ---------------- 1d: Data Preparation ----------------
bersih = df.copy()

# 1) Missing value -> imputasi MEDIAN per kolom (bukan per kelas, agar tidak bocor info target)
median = bersih[fitur].median()
bersih[fitur] = bersih[fitur].fillna(median)

# 2) Outlier -> capping/winsorizing ke batas IQR yang dihitung dari data asli
for kolom, (lo, hi) in batas.items():
    bersih[kolom] = bersih[kolom].clip(lower=lo, upper=hi)

# 3) Kondisi akhir
print("\n=== KONDISI AKHIR ===")
print("Ukuran data:", bersih.shape)
print("Total missing:", int(bersih.isnull().sum().sum()))
di_luar = {k: int(((bersih[k] < lo) | (bersih[k] > hi)).sum()) for k, (lo, hi) in batas.items()}
print("Nilai di luar batas IQR awal:", di_luar)
print(bersih.describe().T.round(4))
bersih.to_csv(os.path.join(OUT, "water_potability_bersih.csv"), index=False)
print("Data bersih disimpan ke hasil/water_potability_bersih.csv")
