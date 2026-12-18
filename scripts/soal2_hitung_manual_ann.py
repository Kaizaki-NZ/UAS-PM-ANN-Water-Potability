"""
Soal 2 — Hitung manual ANN 2-2-1 (sigmoid), 1 iterasi backpropagation.
Setiap hasil antara DIBULATKAN 4 desimal (round half-up) lalu nilai bulat itu
dipakai di langkah berikutnya, sama seperti hitungan tangan dan file Excel.
Cara pakai (dari folder utama proyek):
    python scripts/soal2_hitung_manual_ann.py
"""
import os
import math
from decimal import Decimal, ROUND_HALF_UP
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
asli = pd.read_csv(os.path.join(BASE, "data", "water_potability.csv"))
bersih = pd.read_csv(os.path.join(BASE, "hasil", "water_potability_bersih.csv"))


def r4(x):
    """Bulatkan 4 desimal, aturan half-up (sama dengan ROUND di Excel)."""
    return float(Decimal(repr(float(x))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


def sigmoid(net):
    return r4(1 / (1 + math.exp(-net)))


# ---------- 1. Sampel: 12 baris (6 per kelas), ph & Sulfate asli tidak kosong ----------
FITUR = ["ph", "Sulfate"]
kandidat = bersih[asli["ph"].notna() & asli["Sulfate"].notna()]
sampel = (kandidat.groupby("Potability", group_keys=False)
          .sample(n=6, random_state=42)
          .sort_index())
sampel = sampel[FITUR + ["Potability"]].copy()
sampel[FITUR] = sampel[FITUR].map(r4)
sampel.insert(0, "No", range(1, len(sampel) + 1))
sampel.insert(1, "Index_asli", sampel.index)
sampel = sampel.reset_index(drop=True)

# ---------- 2. Normalisasi Min-Max dari 12 sampel ----------
mm = {}
for f, x in zip(FITUR, ["x1", "x2"]):
    lo, hi = sampel[f].min(), sampel[f].max()
    mm[x] = (lo, hi)
    sampel[x] = [r4((v - lo) / (hi - lo)) for v in sampel[f]]

# ---------- 3. Bobot awal & learning rate ----------
# Bobot dipilih bilangan sederhana +1/-1 dan bias 0 agar mudah dihitung tangan:
# h1 "aktif" jika ph (x1) relatif lebih tinggi dari Sulfate (x2), h2 kebalikannya.
W = {"w11": 1.0, "w21": -1.0, "b1": 0.0,    # ke hidden h1
     "w12": -1.0, "w22": 1.0, "b2": 0.0,    # ke hidden h2
     "v1": 1.0, "v2": -1.0, "b3": 0.0}      # ke output
ETA = 0.5


def forward(x1, x2, w):
    net_h1 = r4(w["w11"] * x1 + w["w21"] * x2 + w["b1"])
    h1 = sigmoid(net_h1)
    net_h2 = r4(w["w12"] * x1 + w["w22"] * x2 + w["b2"])
    h2 = sigmoid(net_h2)
    net_o = r4(w["v1"] * h1 + w["v2"] * h2 + w["b3"])
    y = sigmoid(net_o)
    return dict(net_h1=net_h1, h1=h1, net_h2=net_h2, h2=h2, net_o=net_o, y=y)


def backprop(x1, x2, t, w, f):
    y, h1, h2 = f["y"], f["h1"], f["h2"]
    err = r4(t - y)
    E = r4(0.5 * err ** 2)
    d_o = r4(err * y * (1 - y))
    d_h1 = r4(d_o * w["v1"] * h1 * (1 - h1))
    d_h2 = r4(d_o * w["v2"] * h2 * (1 - h2))
    baru = {
        "v1": r4(w["v1"] + ETA * d_o * h1),
        "v2": r4(w["v2"] + ETA * d_o * h2),
        "b3": r4(w["b3"] + ETA * d_o),
        "w11": r4(w["w11"] + ETA * d_h1 * x1),
        "w21": r4(w["w21"] + ETA * d_h1 * x2),
        "b1": r4(w["b1"] + ETA * d_h1),
        "w12": r4(w["w12"] + ETA * d_h2 * x1),
        "w22": r4(w["w22"] + ETA * d_h2 * x2),
        "b2": r4(w["b2"] + ETA * d_h2),
    }
    return dict(error=err, E=E, delta_o=d_o, delta_h1=d_h1, delta_h2=d_h2), baru


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print("=== Sampel & normalisasi Min-Max ===")
    print(sampel.to_string(index=False))
    for x, (lo, hi) in mm.items():
        print(f"{x}: min={lo} max={hi} selisih={r4(hi - lo)}")

    d1 = sampel.iloc[0]
    f = forward(d1.x1, d1.x2, W)
    print("\n=== Langkah 1: forward data 1 ===", f)
    bp, W_baru = backprop(d1.x1, d1.x2, d1.Potability, W, f)
    print("=== Langkah 2: error & delta ===", bp)
    print("Bobot baru:", W_baru)
    f2 = forward(d1.x1, d1.x2, W_baru)
    E2 = r4(0.5 * r4(d1.Potability - f2["y"]) ** 2)
    print(f"Cek data 1 setelah update: y={f2['y']} E={E2} (sebelum E={bp['E']})")

    print("\n=== Langkah 3: prediksi semua sampel dengan bobot baru ===")
    rows = []
    for _, s in sampel.iterrows():
        o = forward(s.x1, s.x2, W_baru)
        pred = 1 if o["y"] >= 0.5 else 0
        rows.append({**{"No": s.No, "x1": s.x1, "x2": s.x2, "t": s.Potability}, **o, "pred": pred})
    hasil = pd.DataFrame(rows)
    print(hasil.to_string(index=False))
    TP = int(((hasil.t == 1) & (hasil.pred == 1)).sum())
    TN = int(((hasil.t == 0) & (hasil.pred == 0)).sum())
    FP = int(((hasil.t == 0) & (hasil.pred == 1)).sum())
    FN = int(((hasil.t == 1) & (hasil.pred == 0)).sum())
    acc = r4((TP + TN) / len(hasil))
    prec = r4(TP / (TP + FP)) if TP + FP else float("nan")
    rec = r4(TP / (TP + FN)) if TP + FN else float("nan")
    f1 = r4(2 * prec * rec / (prec + rec)) if prec + rec else float("nan")
    print(f"TP={TP} TN={TN} FP={FP} FN={FN}")
    print(f"Accuracy={acc} Precision={prec} Recall={rec} F1={f1}")
    mse = r4(sum(r4((r.t - r.y) ** 2) for r in hasil.itertuples()) / len(hasil))
    y_awal = [forward(s.x1, s.x2, W)["y"] for _, s in sampel.iterrows()]
    mse_awal = r4(sum(r4((t - y) ** 2) for t, y in zip(sampel.Potability, y_awal)) / len(sampel))
    print(f"MSE 12 sampel: bobot awal = {mse_awal}, bobot baru = {mse}")
