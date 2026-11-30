"""Latih dan evaluasi classifier.
Data asli : python train.py --data data/cwru     (folder: normal/ inner/ outer/ ball/ berisi file .mat)
Uji alur  : python train.py --demo               (data SIMULASI, hanya untuk cek program)
"""
import argparse, glob, json, os
import numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix
from scipy.signal import resample_poly
from pipeline import *


def segs(x, n):
    return [x[i * n:(i + 1) * n] for i in range(len(x) // n)]


def build(args):
    P = (args.fs, args.low, args.high, args.order)
    X, y, g = [], [], []
    for c in CLASSES:
        if args.demo:
            files = [(f"{c}_{i}", simulate(c, args.fs, args.seglen * 8, np.random.uniform(1730, 1797),
                                           np.random.uniform(0.8, 2)), 1797) for i in range(8)]
        else:
            files = []
            for f in sorted(glob.glob(os.path.join(args.data, c, "*.mat"))):
                x, rpm = load_mat(f)
                if c == "normal" and args.normal_fs != args.fs:  # turunkan 48 kHz -> 12 kHz
                    x = resample_poly(x, int(args.fs), int(args.normal_fs))
                files.append((f, x, rpm or 1797))
        for name, x, rpm in files:
            for s in segs(x, args.seglen):
                X.append(feature_vector(process(s, args.fs, rpm, args.low, args.high, args.order)["feats"]))
                y.append(c); g.append(name)
    return np.array(X), np.array(y), np.array(g)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default="."); ap.add_argument("--normal_fs", type=float, default=12000); ap.add_argument("--fs", type=float, default=DEFAULTS["fs"])
    ap.add_argument("--low", type=float, default=DEFAULTS["low"]); ap.add_argument("--high", type=float, default=DEFAULTS["high"])
    ap.add_argument("--order", type=int, default=DEFAULTS["order"]); ap.add_argument("--seglen", type=int, default=DEFAULTS["seglen"])
    a = ap.parse_args()
    X, y, g = build(a)
    if len(X) == 0:
        raise SystemExit(f"Tidak ada data di {a.data}. Susun folder normal/inner/outer/ball berisi file .mat")
    # Bagi per FILE (bukan per segmen) agar segmen satu rekaman tidak bocor ke data uji
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=42).split(X, y, g))
    if len(set(y[tr])) < 4 or len(set(y[te])) < 4:
        print("PERINGATAN: ada kelas yang tidak muncul di data latih/uji. Tambah jumlah file per kelas.")
    model = RandomForestClassifier(n_estimators=200, random_state=42).fit(X[tr], y[tr])
    pred = model.predict(X[te])
    rep = classification_report(y[te], pred, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y[te], pred, labels=CLASSES)
    metrics = dict(source="simulasi" if a.demo else "CWRU", n_train=int(len(tr)), n_test=int(len(te)),
                   accuracy=rep["accuracy"], per_class={NAMA[c]: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in CLASSES},
                   labels=[NAMA[c] for c in CLASSES], confusion=cm.tolist(),
                   importance=dict(zip(FEATURE_NAMES, map(float, model.feature_importances_))))
    os.makedirs(a.out, exist_ok=True)
    joblib.dump(dict(model=model, params=dict(fs=a.fs, low=a.low, high=a.high, order=a.order, seglen=a.seglen), source=metrics["source"]),
                os.path.join(a.out, "model.joblib"))
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(f"Sumber: {metrics['source']} | latih {len(tr)} | uji {len(te)} | accuracy {rep['accuracy']:.3f}")
    print(classification_report(y[te], pred, labels=CLASSES, zero_division=0)); print(cm)