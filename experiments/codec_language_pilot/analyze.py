# Metrics per detector x language x condition, with clip-level bootstrap CIs.
# Threshold for FAR/miss/HTER = EER threshold of CLEAN ENGLISH for that detector (fixed, then reused).
# Bootstrap: B resamples of clips, stratified by label, within each language. The same resampled clip
# indices are used for every condition (paired), so deltas vs clean are paired bootstrap estimates.
# Urdu and English are resampled independently (different clips).
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
B, SEED = 1000, 42
VAR = os.environ.get("VARIANT", "")   # "" = original audio, "_norm" = shortcut-removed audio
CONDS = ["clean", "opus16", "opus24", "mp3_32", "tel_g711", "amrnb_12k2", "amrwb_12k65",
         "opus16_loss5", "opus16_loss10"]


def eer(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2, thr[i]


def eer_fast(y, s):
    # EER from sorted scores (used inside the bootstrap)
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    P, N = y.sum(), len(y) - y.sum()
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    fnr = 1 - tp / P; fpr = fp / N
    i = np.argmin(np.abs(fnr - fpr))
    return 100 * (fnr[i] + fpr[i]) / 2


def auc_fast(y, s):
    r = pd.Series(s).rank().values
    P = y.sum(); N = len(y) - P
    return (r[y == 1].sum() - P * (P + 1) / 2) / (P * N)


def rates(y, s, th):
    far = 100 * np.mean(s[y == 0] >= th)   # real flagged as fake
    miss = 100 * np.mean(s[y == 1] < th)   # fake passed as real
    return far, miss, (far + miss) / 2


def load():
    dfs = []
    v = os.path.join(RES, f"scores_voxshield{VAR}.csv")
    if os.path.exists(v):
        d = pd.read_csv(v)
        # clips where every 2 s window is below -50 dBFS get "No speech found" in app.py: no fake verdict.
        # Count them and score them 0 (= not flagged).
        d[d.score_attention.isna()].groupby(["condition", "lang", "label"]).size().rename("n").to_csv(
            os.path.join(RES, f"voxshield_no_speech_counts{VAR}.csv"))
        d[["score_attention", "score_top3"]] = d[["score_attention", "score_top3"]].fillna(0.0)
        for col, name in [("score_attention", "voxshield_attention"), ("score_top3", "voxshield_top3")]:
            dfs.append(d.assign(detector=name, score=d[col]))
    files = glob.glob(os.path.join(RES, f"scores_antideepfake{VAR}.shard*.csv")) + glob.glob(os.path.join(RES, f"scores_antideepfake{VAR}.csv"))
    if files:
        dfs.append(pd.concat([pd.read_csv(f) for f in files]))
    d = pd.concat(dfs, ignore_index=True)[["detector", "condition", "clip_id", "lang", "label", "speaker", "system", "score"]]
    d = d.drop_duplicates(["detector", "condition", "clip_id"])
    d["y"] = (d.label == "fake").astype(int)
    return d


def main():
    d = load()
    rng = np.random.default_rng(SEED)
    rows, boots = [], {}
    for det, dd in d.groupby("detector"):
        conds = [c for c in CONDS if (dd.condition == c).any()]
        ce = dd[(dd.condition == "clean") & (dd.lang == "en")]
        _, th = eer(ce.y.values, ce.score.values)
        for lang in ["en", "ur"]:
            base = dd[(dd.condition == "clean") & (dd.lang == lang)].sort_values("clip_id")
            ids = base.clip_id.values; yb = base.y.values
            # stratified bootstrap indices, shared across conditions
            pos, neg = np.flatnonzero(yb == 1), np.flatnonzero(yb == 0)
            idx = np.stack([np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(B)])
            for c in conds:
                x = dd[(dd.condition == c) & (dd.lang == lang)].set_index("clip_id").reindex(ids)
                if x.score.isna().any():
                    print("incomplete", det, lang, c, x.score.isna().sum()); continue
                s = x.score.values
                e, _ = eer(yb, s); a = roc_auc_score(yb, s); far, miss, hter = rates(yb, s, th)
                be = np.array([eer_fast(yb[i], s[i]) for i in idx])
                bf = np.array([rates(yb[i], s[i], th) for i in idx])
                boots[(det, lang, c)] = dict(eer=be, far=bf[:, 0], miss=bf[:, 1], hter=bf[:, 2],
                                             auc=np.array([auc_fast(yb[i], s[i]) for i in idx]))
                rows.append(dict(detector=det, lang=lang, condition=c, n_real=int((yb == 0).sum()),
                                 n_fake=int(yb.sum()), threshold_clean_en=th, eer=e, auc=a, far=far, miss=miss, hter=hter,
                                 **{f"{k}_lo": np.percentile(v, 2.5) for k, v in boots[(det, lang, c)].items()},
                                 **{f"{k}_hi": np.percentile(v, 97.5) for k, v in boots[(det, lang, c)].items()}))
    m = pd.DataFrame(rows)
    m.to_csv(os.path.join(RES, f"metrics{VAR}.csv"), index=False)

    # deltas vs clean (paired within language) and Urdu-minus-English difference of deltas
    drows = []
    for (det, lang, c), bt in boots.items():
        if c == "clean":
            continue
        cl = boots[(det, lang, "clean")]
        pt = m[(m.detector == det) & (m.lang == lang)].set_index("condition")
        for k in ["eer", "far", "hter", "miss"]:
            diff = bt[k] - cl[k]
            drows.append(dict(detector=det, lang=lang, condition=c, metric=k,
                              delta=pt.loc[c, k] - pt.loc["clean", k],
                              lo=np.percentile(diff, 2.5), hi=np.percentile(diff, 97.5)))
    dl = pd.DataFrame(drows)
    xrows = []
    for (det, c, k), g in dl.groupby(["detector", "condition", "metric"]):
        if set(g.lang) != {"en", "ur"}:
            continue
        de = boots[(det, "en", c)][k] - boots[(det, "en", "clean")][k]
        du = boots[(det, "ur", c)][k] - boots[(det, "ur", "clean")][k]
        dd_ = du - de   # independent resamples -> bootstrap of the difference of deltas
        g = g.set_index("lang")
        xrows.append(dict(detector=det, condition=c, metric=k, delta_en=g.loc["en", "delta"],
                          delta_ur=g.loc["ur", "delta"], ur_minus_en=g.loc["ur", "delta"] - g.loc["en", "delta"],
                          lo=np.percentile(dd_, 2.5), hi=np.percentile(dd_, 97.5),
                          p_ur_gt_en=float(np.mean(dd_ > 0))))
    dl.to_csv(os.path.join(RES, f"deltas_vs_clean{VAR}.csv"), index=False)
    pd.DataFrame(xrows).to_csv(os.path.join(RES, f"urdu_minus_english{VAR}.csv"), index=False)

    # per-system breakdown on Urdu fakes (VITS vs Tacotron) for EER, clean + all conditions
    srows = []
    for det, dd in d.groupby("detector"):
        for c in CONDS:
            x = dd[(dd.condition == c) & (dd.lang == "ur")]
            if x.empty: continue
            for sysn in ["VITS", "Tacotron"]:
                xs = x[(x.system == sysn) | (x.label == "real")]
                if xs.y.nunique() < 2: continue
                srows.append(dict(detector=det, condition=c, system=sysn, n_fake=int((xs.y == 1).sum()),
                                  eer=eer(xs.y.values, xs.score.values)[0], auc=roc_auc_score(xs.y, xs.score)))
    pd.DataFrame(srows).to_csv(os.path.join(RES, f"urdu_by_system{VAR}.csv"), index=False)
    print(m[["detector", "lang", "condition", "eer", "eer_lo", "eer_hi", "auc", "far", "miss", "hter"]].round(2).to_string())


if __name__ == "__main__":
    main()
