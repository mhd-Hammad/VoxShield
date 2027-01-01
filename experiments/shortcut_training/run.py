# Do the CSALT shortcuts mislead a trained detector?
# Train simple CM-style detectors on CSALT original vs CSALT normalized (speaker-disjoint),
# test on: CSALT test speakers (orig / norm / shortcut-injected), MSS Urdu sample (orig / norm).
# Usage: python run.py features   -> features.parquet   ;   python run.py eval -> results/*.csv
import os, sys, numpy as np, pandas as pd, soundfile as sf, librosa
from multiprocessing import Pool
from scipy.fft import dct

HERE = os.path.dirname(os.path.abspath(__file__))
AUD = "/projects/sandbox/experiments/data/audit"
SR = 16000
os.makedirs(f"{HERE}/results", exist_ok=True)


def normalize(x):                       # identical to codec_language_pilot/normalize.py
    _, (a, b) = librosa.effects.trim(x, top_db=40)
    m = int(0.05 * SR)
    y = x[max(0, a - m):min(len(x), b + m)]
    if len(y) < SR // 2: y = x
    y = y * (10 ** (-26 / 20) / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    pk = np.abs(y).max()
    if pk > 10 ** (-1 / 20): y = y * (10 ** (-1 / 20) / pk)
    return y


def inject(x):                          # CSALT fake-style file properties: peak at 0 dBFS + 0.6 s trailing zeros
    y = x * (0.999 / (np.abs(x).max() + 1e-9))
    return np.concatenate([y, np.zeros(int(0.6 * SR), dtype=y.dtype)])


LFB = None
def lfcc(x, n_filt=30, n_ceps=20):
    global LFB
    S = np.abs(librosa.stft(x, n_fft=512, hop_length=160, win_length=320)) ** 2
    if LFB is None:
        f = np.linspace(0, 257 - 1, n_filt + 2)
        LFB = np.zeros((n_filt, 257))
        for i in range(n_filt):
            l, c, r = f[i], f[i + 1], f[i + 2]
            k = np.arange(257)
            LFB[i] = np.clip(np.minimum((k - l) / (c - l), (r - k) / (r - c)), 0, None)
    E = np.log(LFB @ S + 1e-10)
    C = dct(E, axis=0, norm="ortho")[:n_ceps]            # c0 kept (carries level), as in common LFCC front-ends
    D = librosa.feature.delta(C)
    F = np.vstack([C, D])
    return np.concatenate([F.mean(1), F.std(1)])          # 80-dim utterance vector


def logmel(x):
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=1024, hop_length=256, n_mels=40), ref=1.0)
    return np.concatenate([M.mean(1), M.std(1)])          # 80-dim, no per-clip normalization (typical MFCC/CNN recipes)


def one(row):
    path = row["abs"]
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1)
    if sr != SR: x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    out = []
    n = normalize(x)
    for var, y in [("orig", x), ("norm", n), ("inject", inject(n))]:
        out.append(dict(**{k: row[k] for k in ["dataset", "path", "y", "speaker", "system", "split"]}, variant=var,
                        **{f"l{i}": v for i, v in enumerate(lfcc(y))}, **{f"m{i}": v for i, v in enumerate(logmel(y))}))
    return out


def rows():
    c = pd.read_csv("/projects/sandbox/experiments/urdu_shortcut_audit/features_csalt.csv", usecols=["path", "cls", "speaker"])
    c["dataset"] = "csalt"; c["abs"] = AUD + "/csalt/" + c.path
    c["y"] = (c.cls != "real").astype(int); c["system"] = c.cls
    spk = c.speaker.str[-2:].astype(int)
    c["split"] = np.where(spk <= 11, "train", "test")     # speaker-disjoint: 01-11 train, 12-17 test
    m = pd.read_csv("/projects/sandbox/experiments/urdu_shortcut_audit/features_mss.csv", usecols=["path", "cls", "speaker", "split"])
    m["dataset"] = "mss"; m["abs"] = AUD + "/mss/" + m.path
    m["y"] = (m.cls != "bonafide").astype(int); m["system"] = m.cls; m["split"] = "test_" + m.split
    d = pd.concat([c, m], ignore_index=True)
    return d[[os.path.exists(p) for p in d["abs"]]].to_dict("records")


def features():
    # resumable: writes chunks/chunk_XXX.parquet (400 clips each), then merges
    r = rows(); print("clips", len(r), flush=True)
    os.makedirs(f"{HERE}/chunks", exist_ok=True)
    CH = 400
    with Pool(8) as p:
        for k in range(0, len(r), CH):
            f = f"{HERE}/chunks/chunk_{k // CH:03d}.parquet"
            if os.path.exists(f): continue
            out = p.map(one, r[k:k + CH], chunksize=4)
            pd.DataFrame([o for l in out for o in l]).to_parquet(f)
            print("chunk", k // CH, flush=True)
    n = (len(r) + CH - 1) // CH
    if all(os.path.exists(f"{HERE}/chunks/chunk_{i:03d}.parquet") for i in range(n)):
        pd.concat([pd.read_parquet(f"{HERE}/chunks/chunk_{i:03d}.parquet") for i in range(n)]).to_parquet(f"{HERE}/features.parquet")
        print("done")


def evaluate():
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_curve, roc_auc_score
    d = pd.read_parquet(f"{HERE}/features.parquet")
    rng = np.random.default_rng(0)

    def eer(y, s):
        f, t, th = roc_curve(y, s); i = np.nanargmin(np.abs(1 - t - f)); return 100 * (f[i] + 1 - t[i]) / 2, th[i]

    def boot(y, s, B=500):
        e = []
        for _ in range(B):
            i = np.concatenate([rng.choice(np.flatnonzero(y == k), (y == k).sum()) for k in (0, 1)])
            e.append(eer(y[i], s[i])[0])
        return np.percentile(e, [2.5, 97.5])

    feats = {"LFCC": [c for c in d.columns if c.startswith("l")], "logmel": [c for c in d.columns if c.startswith("m")]}
    models = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
              "gbdt": lambda: HistGradientBoostingClassifier(max_iter=300, random_state=0)}
    res, flips = [], []
    for fn, cols in feats.items():
        for mn, mk in models.items():
            for train_var in ["orig", "norm"]:
                tr = d[(d.dataset == "csalt") & (d.split == "train") & (d.variant == train_var)]
                clf = mk().fit(tr[cols].values, tr.y.values)
                # threshold = EER threshold on the training variant's own test speakers (matched condition)
                ref = d[(d.dataset == "csalt") & (d.split == "test") & (d.variant == train_var)]
                _, th = eer(ref.y.values, clf.predict_proba(ref[cols].values)[:, 1])
                for ds, var in [("csalt", "orig"), ("csalt", "norm"), ("csalt", "inject"), ("mss", "orig"), ("mss", "norm")]:
                    te = d[(d.dataset == ds) & (d.split.str.startswith("test")) & (d.variant == var)]
                    s = clf.predict_proba(te[cols].values)[:, 1]; y = te.y.values
                    if ds == "csalt" and var == "inject":
                        # inject applied to every test clip: measure how many REAL clips are now called fake
                        real = y == 0
                        base = d[(d.dataset == "csalt") & (d.split == "test") & (d.variant == "norm")]
                        sb = clf.predict_proba(base[cols].values)[:, 1]
                        flips.append(dict(features=fn, model=mn, train=train_var,
                                          real_flagged_norm=100 * np.mean(sb[base.y.values == 0] >= th),
                                          real_flagged_injected=100 * np.mean(s[real] >= th),
                                          fake_detected_norm=100 * np.mean(sb[base.y.values == 1] >= th),
                                          fake_detected_injected=100 * np.mean(s[~real] >= th)))
                        continue
                    e, _ = eer(y, s); lo, hi = boot(y, s)
                    res.append(dict(features=fn, model=mn, train=train_var, test=f"{ds}_{var}", n=len(y),
                                    eer=round(e, 2), eer_lo=round(lo, 2), eer_hi=round(hi, 2), auc=round(roc_auc_score(y, s), 4)))
                print(fn, mn, train_var, flush=True)
    r = pd.DataFrame(res); r.to_csv(f"{HERE}/results/eer.csv", index=False)
    f = pd.DataFrame(flips).round(1); f.to_csv(f"{HERE}/results/injection.csv", index=False)
    print(r.pivot_table(index=["features", "model", "train"], columns="test", values="eer").round(1).to_string())
    print(f.to_string(index=False))


if __name__ == "__main__":
    {"features": features, "eval": evaluate}[sys.argv[1]]()
