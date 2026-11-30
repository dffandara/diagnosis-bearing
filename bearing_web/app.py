"""Website diagnosis bearing: python app.py (setelah train.py menghasilkan model.joblib)."""
import io, json, os
import numpy as np, joblib
from flask import Flask, render_template, request, jsonify
from scipy.signal import resample_poly
from pipeline import *

app = Flask(__name__)
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "model.joblib")
METRICS = os.path.join(HERE, "metrics.json")
SAMPLES = os.path.join(HERE, "samples")


def thin(a, n=3000):
    return [round(float(v), 5) for v in a[:n]]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/samples")
def samples():
    ok = os.path.isdir(SAMPLES)
    return jsonify(sorted(f for f in os.listdir(SAMPLES) if f.endswith(".mat")) if ok else [])


@app.route("/api/metrics")
def metrics():
    return jsonify(json.load(open(METRICS))) if os.path.exists(METRICS) else jsonify({})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        p = request.form
        fs, order, seg = float(p.get("fs", 12000)), int(p.get("order", 4)), int(p.get("seglen", 12000))
        low, high, rpm = float(p.get("low", 2000)), float(p.get("high", 5000)), float(p.get("rpm", 1797))
        if p.get("source") == "sample":
            name = os.path.basename(p.get("sample", ""))
            path = os.path.join(SAMPLES, name)
            if not name.endswith(".mat") or not os.path.isfile(path):
                raise ValueError("File contoh tidak ditemukan")
            x, rpm_file = load_mat(path)
            rpm, sumber = rpm_file or rpm, "Contoh di server: " + name
            if "_48k" in name:  # file 48 kHz diturunkan ke 12 kHz
                x, fs, sumber = resample_poly(x, 12000, 48000), 12000.0, sumber + ", diturunkan ke 12 kHz"
            else:
                fs = 12000.0
        elif p.get("source") == "upload" and "file" in request.files:
            x, rpm_file = load_mat(io.BytesIO(request.files["file"].read()))
            rpm, sumber = rpm_file or rpm, "File upload (kanal DE)"
            if fs != 12000:  # file 48 kHz (mis. Normal CWRU) diturunkan ke 12 kHz
                x, fs, sumber = resample_poly(x, 12000, int(fs)), 12000.0, sumber + ", diturunkan ke 12 kHz"
        else:
            x, sumber = simulate(p.get("fault", "outer"), fs, seg, rpm), "Simulasi (bukan data CWRU)"
        x = x[:seg]
        r = process(x, fs, rpm, low, high, order)
        f = r["feats"]

        if os.path.exists(MODEL):
            b = joblib.load(MODEL)
            q = b["params"]  # prediksi memakai parameter yang sama dengan saat training
            fv = feature_vector(process(x[:int(q["seglen"])], q["fs"], rpm, q["low"], q["high"], q["order"])["feats"])
            pr = b["model"].predict_proba([fv])[0]
            cls = list(b["model"].classes_)
            top = cls[int(np.argmax(pr))]
            probs = {NAMA[c]: round(float(v) * 100, 1) for c, v in zip(cls, pr)}
            diag = NAMA[top]
            note = f"Random Forest, dilatih dari data {b['source']}. Peluang: " + ", ".join(f"{k} {v}%" for k, v in probs.items())
            if b["source"] != "CWRU":
                note += ". PERHATIAN: model ini dilatih dari simulasi, latih ulang dengan CWRU"
        else:
            rat = {k: f["Rasio " + k] for k in ("BPFO", "BPFI", "BSF")}
            best = max(rat, key=rat.get)
            diag = {"BPFO": "Outer Race Fault", "BPFI": "Inner Race Fault", "BSF": "Ball Fault"}[best] if rat[best] >= 5 else "Normal"
            note = "Belum ada model terlatih (jalankan train.py). Ini aturan sederhana sementara."
        note = f"{sumber} | RPM {rpm:.0f} | " + note

        return jsonify(
            t=thin(np.arange(len(x)) / fs), raw=thin(x), filt=thin(r["y"]), env=thin(r["env"]),
            f_raw=thin(r["f_raw"][r["f_raw"] <= fs / 2], 6000), a_raw=thin(r["a_raw"][r["f_raw"] <= fs / 2], 6000),
            f_env=thin(r["f_env"][r["f_env"] <= 500], 600), a_env=thin(r["a_env"][r["f_env"] <= 500], 600),
            targets={k: round(v, 1) for k, v in r["targets"].items()},
            features={k: round(v, 4) for k, v in f.items()}, diagnosis=diag, diag_note=note)
    except Exception as e:
        return jsonify(error=str(e)), 400


if __name__ == "__main__":
    app.run(debug=True)
