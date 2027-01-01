"""Trivial features + shortcut analysis for the MSS Urdu sample (see mss_sample.py).
Writes features_mss.csv, ltas_mss.npz, results/mss_*.csv, figures/mss_*.png"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import features as F
from analysis_lib import boot_ci, sep, eer, models, FEATS, FEATSETS

OUT = os.path.dirname(os.path.abspath(__file__))
DST = "/projects/sandbox/experiments/data/audit/mss"


def proc(row):
    p = os.path.join(DST, row["name"])
    i = sf.info(p)
    y, sr = sf.read(p, dtype="float32", always_2d=True)
    feat, grid = F.clip_features(y.mean(axis=1), sr)
    meta = dict(dataset="mss", path=row["name"], cls=row["sys"], split=row["split"],
                speaker=row["tgt_spk"] if isinstance(row["tgt_spk"], str) else "bona_unknown",
                src_spk=row["src_spk"])
    return {**meta, **F.info_feats(i, os.path.getsize(p)), **feat}, grid


if __name__ == "__main__":
    s = pd.read_csv(os.path.join(OUT, "results", "mss_sample_list.csv"))
    with Pool(8) as pool:
        res = pool.map(proc, s.to_dict("records"), chunksize=8)
    d = pd.DataFrame([r[0] for r in res])
    g = np.stack([r[1] for r in res])
    d.to_csv(os.path.join(OUT, "features_mss.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "ltas_mss.npz"), grid=F.LTAS_GRID, ltas=g, cls=d.cls.values)
    d["fake"] = (d.cls != "bonafide").astype(int)

    inv = d.groupby(["split", "cls", "sr", "channels", "container", "subtype"]).agg(
        n=("path", "size"), dur_mean=("duration_s", "mean"), dur_min=("duration_s", "min"),
        dur_max=("duration_s", "max")).reset_index()
    inv.to_csv(os.path.join(OUT, "results", "mss_inventory.csv"), index=False)
    d.groupby("cls")[FEATS].median().T.to_csv(os.path.join(OUT, "results", "mss_per_class_median.csv"))

    rows = []
    for t, dd in [("bona_vs_allspoof", d)] + [(f"bona_vs_{c}", d[d.cls.isin(["bonafide", c])])
                                              for c in sorted(set(d.cls) - {"bonafide"})]:
        for f in FEATS:
            x = dd[f].fillna(dd[f].median()).values
            if np.unique(x).size == 1:
                continue
            sv, a = sep(dd.fake, x)
            lo, hi = boot_ci(dd.fake.values, x, n=500)
            rows.append(dict(task=t, feature=f, sep=sv, auc_raw=a, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "results", "mss_single_feature_auc.csv"), index=False)

    # official split: train on Training sample, test on Evaluation sample (speaker sets differ)
    clf = []
    tr, te = d[d.split == "Training"], d[d.split == "Evaluation"]
    for fs_name, feats in FEATSETS.items():
        med = tr[feats].median()
        for mname in ["logreg", "hgb"]:
            m = models()[mname]
            m.fit(tr[feats].fillna(med).values, tr.fake.values)
            sc = m.predict_proba(te[feats].fillna(med).values)[:, 1]
            clf.append(dict(featureset=fs_name, split="official Train->Eval (speaker-disjoint)",
                            model=mname, auc=roc_auc_score(te.fake, sc), eer=eer(te.fake.values, sc)))
    pd.DataFrame(clf).to_csv(os.path.join(OUT, "results", "mss_trivial_classifier.csv"), index=False)

    grid = F.LTAS_GRID
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in sorted(d.cls.unique()):
        m = (d.cls == c).values
        ax.plot(grid, np.nanmedian(g[m], 0), label=f"{c} (n={m.sum()})",
                lw=2.2 if c == "bonafide" else 1.2)
    ax.set_xlim(0, 8000); ax.set_ylim(-110, 5); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_xlabel("Hz"); ax.set_ylabel("dB re clip peak")
    ax.set_title("MSS Urdu sample: median long-term spectrum")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "figures", "mss_ltas_by_class.png"), dpi=120)
    print(inv.to_string())
