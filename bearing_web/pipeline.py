"""Modul pengolahan sinyal: dipakai bersama oleh train.py dan app.py."""
import numpy as np
from scipy import signal, stats
from scipy.io import loadmat

# Faktor frekuensi bearing DE CWRU (kelipatan frekuensi poros). Verifikasi ke dokumentasi CWRU.
FACTORS = {"BPFO": 3.585, "BPFI": 5.415, "BSF": 4.714, "FTF": 0.398}
CLASSES = ["normal", "inner", "outer", "ball"]
NAMA = {"normal": "Normal", "inner": "Inner Race Fault", "outer": "Outer Race Fault", "ball": "Ball Fault"}
FEATURE_NAMES = ["RMS", "Peak", "Peak-to-Peak", "Kurtosis", "Crest Factor",
                 "Dominant Freq envelope (Hz)", "Rasio BPFO", "Rasio BPFI", "Rasio BSF"]
DEFAULTS = dict(fs=12000, low=2000, high=5000, order=4, seglen=12000)


def simulate(kind, fs, n, rpm, amp=1.5):
    """Sinyal simulasi (BUKAN data CWRU) untuk uji alur."""
    t = np.arange(n) / fs
    fr = rpm / 60
    x = 0.05 * np.random.randn(n) + 0.1 * np.sin(2 * np.pi * fr * t)
    if kind != "normal":
        f = {"outer": FACTORS["BPFO"], "inner": FACTORS["BPFI"], "ball": FACTORS["BSF"]}[kind] * fr
        imp = np.zeros(n)
        idx = (np.arange(0, n / fs, 1 / f) * fs).astype(int)
        imp[idx[idx < n]] = 1
        if kind == "inner":
            imp *= 1 + 0.8 * np.sin(2 * np.pi * fr * t)
        k = np.arange(int(0.004 * fs)) / fs
        x += amp * np.convolve(imp, np.exp(-900 * k) * np.sin(2 * np.pi * 3000 * k))[:n]
    return x


def load_mat(file):
    m = loadmat(file)
    key = next((k for k in m if k.endswith("_DE_time")), None)
    if key is None:
        raise ValueError("Variabel *_DE_time tidak ditemukan di file .mat")
    rkey = next((k for k in m if k.endswith("RPM")), None)
    rpm = float(np.squeeze(m[rkey])) if rkey else None
    return np.squeeze(m[key]).astype(float), rpm


def spectrum(x, fs):
    w = np.hanning(len(x))
    return np.fft.rfftfreq(len(x), 1 / fs), np.abs(np.fft.rfft(x * w)) * 2 / w.sum()


def band_amp(f, a, f0, half=3.0):
    m = (f >= f0 - half) & (f <= f0 + half)
    return float(a[m].max()) if m.any() else 0.0


def process(x, fs, rpm, low, high, order):
    if not 0 < low < high < fs / 2:
        raise ValueError(f"Syarat: 0 < low < high < fs/2 ({fs/2:.0f} Hz)")
    sos = signal.butter(order, [low, high], btype="band", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    env = np.abs(signal.hilbert(y))
    env -= env.mean()
    f_raw, a_raw = spectrum(x, fs)
    f_env, a_env = spectrum(env, fs)
    fr = rpm / 60
    targets = {k: v * fr for k, v in FACTORS.items()}
    sel = (f_env >= 10) & (f_env <= 500)
    base = float(np.median(a_env[sel])) + 1e-12
    amps = {k: band_amp(f_env, a_env, targets[k]) for k in ("BPFO", "BPFI", "BSF")}
    rms, peak = float(np.sqrt(np.mean(x ** 2))), float(np.abs(x).max())
    feats = {
        "RMS": rms, "Peak": peak, "Peak-to-Peak": float(x.max() - x.min()),
        "Kurtosis": float(stats.kurtosis(x, fisher=False)), "Crest Factor": peak / rms,
        "Dominant Freq envelope (Hz)": float(f_env[sel][np.argmax(a_env[sel])]),
        "Rasio BPFO": amps["BPFO"] / base, "Rasio BPFI": amps["BPFI"] / base, "Rasio BSF": amps["BSF"] / base,
    }
    return dict(y=y, env=env, f_raw=f_raw, a_raw=a_raw, f_env=f_env, a_env=a_env, targets=targets, feats=feats)


def feature_vector(feats):
    return [feats[k] for k in FEATURE_NAMES]
