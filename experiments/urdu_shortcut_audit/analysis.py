"""Shortcut analysis on the per-clip trivial features.

Inputs : features_csalt.csv, features_indicsynth.csv, ltas_*.npz (from features.py)
Outputs: results/*.csv, results/summary.json, figures/*.png
"""
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(OUT, "results")
FIG = os.path.join(OUT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
SEED = 0
NBOOT = 1000

cs = pd.read_csv(os.path.join(OUT, "features_csalt.csv"))
isy = pd.read_csv(os.path.join(OUT, "features_indicsynth.csv"))
cs["fake"] = (cs.cls != "real").astype(int)

# ---------- feature lists ----------
FEATS = ["sr", "duration_s", "peak_dbfs", "rms_dbfs", "active_rms_dbfs", "abs_dc_offset_db",
         "clip_share", "exact_zero_share", "lead_sil_40_s", "trail_sil_40_s", "lead_sil_60_s",
         "trail_sil_60_s", "digital_sil_share", "frames_below_60_share", "pause_level_dbfs",
         "speech_level_dbfs", "pause_to_speech_db", "cutoff_40db_hz", "cutoff_50db_hz",
         "cutoff_60db_hz", "cutoff_50db_rel_nyq", "e_above_4k", "e_above_7k", "steep_drop_db",
         "nyq_band_rel_db", "hf_ltas_flatness", "spectral_hole_share", "cutoff16_50db_hz",
         "e16_above_4k", "e16_above_7k"]
LEVEL = ["peak_dbfs", "rms_dbfs", "active_rms_dbfs", "speech_level_dbfs", "pause_level_dbfs",
         "clip_share"]
SR_DEP = ["sr", "cutoff_40db_hz", "cutoff_50db_hz", "cutoff_60db_hz", "cutoff_50db_rel_nyq",
          "e_above_4k", "e_above_7k", "steep_drop_db", "nyq_band_rel_db", "hf_ltas_flatness",
          "spectral_hole_share"]
SILENCE = ["lead_sil_40_s", "trail_sil_40_s", "lead_sil_60_s", "trail_sil_60_s",
           "digital_sil_share", "frames_below_60_share", "exact_zero_share", "pause_to_speech_db"]
FEATSETS = {
    "all_trivial": FEATS,
    "no_samplerate_feats (16k-resampled bandwidth only)": [f for f in FEATS if f not in SR_DEP],
    "no_level_no_samplerate (as if loudness-normalised + resampled)":
        [f for f in FEATS if f not in SR_DEP + LEVEL],
    "silence_and_duration_only": SILENCE + ["duration_s"],
    "bandwidth_only_16k": ["cutoff16_50db_hz", "e16_above_4k", "e16_above_7k"],
    "level_only": LEVEL,
}


def sep(y, x):
    a = roc_auc_score(y, x)
    return max(a, 1 - a), a


def boot_ci(y, x, groups=None, n=NBOOT, seed=SEED):
    """95% percentile CI of max(AUC,1-AUC). If groups given, resample speakers (cluster
    bootstrap) instead of clips. Direction is fixed by the full-sample AUC."""
    rng = np.random.default_rng(seed)
    y, x = np.asarray(y), np.asarray(x)
    full = roc_auc_score(y, x)
    flip = full < 0.5
    vals = []
    if groups is None:
        for _ in range(n):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                continue
            a = roc_auc_score(y[i], x[i])
            vals.append(1 - a if flip else a)
    else:
        g = np.asarray(groups)
        ug = np.unique(g)
        idx = {k: np.where(g == k)[0] for k in ug}
        for _ in range(n):
            i = np.concatenate([idx[k] for k in rng.choice(ug, len(ug), replace=True)])
            if y[i].min() == y[i].max():
                continue
            a = roc_auc_score(y[i], x[i])
            vals.append(1 - a if flip else a)
    return np.percentile(vals, [2.5, 97.5])


def eer(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


# ---------- 1. inventory ----------
inv = cs.groupby(["cls", "part", "sr", "channels", "container", "subtype"]).agg(
    n=("path", "size"), speakers=("speaker", "nunique"),
    dur_total_min=("duration_s", lambda s: s.sum() / 60), dur_mean_s=("duration_s", "mean"),
    dur_min_s=("duration_s", "min"), dur_max_s=("duration_s", "max")).reset_index()
inv_is = isy.groupby(["cls", "sr", "channels", "container", "subtype"]).agg(
    n=("path", "size"), speakers=("speaker", "nunique"),
    dur_total_min=("duration_s", lambda s: s.sum() / 60), dur_mean_s=("duration_s", "mean"),
    dur_min_s=("duration_s", "min"), dur_max_s=("duration_s", "max")).reset_index()
inv.to_csv(os.path.join(RES, "inventory_csalt.csv"), index=False)
inv_is.to_csv(os.path.join(RES, "inventory_indicsynth.csv"), index=False)

# ---------- 2. per-class distributions ----------
cs["grp"] = np.where(cs.cls == "real", "real_" + cs.part, cs.cls)
allg = pd.concat([cs, isy.assign(grp="indicsynth_" + isy.cls)])
q = allg.groupby("grp")[FEATS].quantile([0.25, 0.5, 0.75]).unstack(level=1)
dist = pd.DataFrame({g: [f"{q.loc[g, (f, 0.5)]:.4g} [{q.loc[g, (f, 0.25)]:.4g}, {q.loc[g, (f, 0.75)]:.4g}]"
                         for f in FEATS] for g in q.index}, index=FEATS)
dist.to_csv(os.path.join(RES, "per_class_median_iqr.csv"))
# headline shares
shares = allg.groupby("grp").agg(
    peak_ge_m0p1dB=("peak_dbfs", lambda s: (s >= -0.1).mean()),
    peak_ge_m1dB=("peak_dbfs", lambda s: (s >= -1).mean()),
    trail40_gt_0p3s=("trail_sil_40_s", lambda s: (s > 0.3).mean()),
    lead40_gt_0p2s=("lead_sil_40_s", lambda s: (s > 0.2).mean()),
    any_digital_sil=("digital_sil_share", lambda s: (s > 0).mean()),
    steep_drop_gt_40dB=("steep_drop_db", lambda s: (s > 40).mean()),
    any_clipping=("clip_share", lambda s: (s > 0).mean()),
)
shares.to_csv(os.path.join(RES, "headline_shares.csv"))

# ---------- 3. single-feature separability ----------
tasks = {"real_vs_allfake": cs,
         "real_vs_vits": cs[cs.cls.isin(["real", "vits"])],
         "real_vs_tacotron": cs[cs.cls.isin(["real", "tacotron"])],
         "realPart2_vs_allfake (matched utterance ids)": cs[(cs.part != "Part1")]}
rows = []
for t, d in tasks.items():
    for f in FEATS:
        x = d[f].fillna(d[f].median()).values
        if np.unique(x).size == 1:
            rows.append(dict(task=t, feature=f, sep=0.5, auc_raw=0.5)); continue
        s, a = sep(d.fake, x)
        lo, hi = boot_ci(d.fake.values, x)
        glo, ghi = boot_ci(d.fake.values, x, groups=d.speaker.values, n=300)
        rows.append(dict(task=t, feature=f, sep=s, auc_raw=a, ci_lo=lo, ci_hi=hi,
                         spk_ci_lo=glo, spk_ci_hi=ghi,
                         direction="higher in fake" if a > 0.5 else "lower in fake"))
sf = pd.DataFrame(rows)
sf.to_csv(os.path.join(RES, "single_feature_auc.csv"), index=False)

# per-speaker single-feature AUC for the top features (does it hold within each speaker?)
per_spk = []
for f in ["peak_dbfs", "rms_dbfs", "trail_sil_40_s", "lead_sil_40_s", "e16_above_4k",
          "spectral_hole_share", "pause_level_dbfs"]:
    for t in ["real_vs_vits", "real_vs_tacotron"]:
        d = tasks[t]
        v = [sep(g.fake, g[f])[0] for _, g in d.groupby("speaker")]
        per_spk.append(dict(task=t, feature=f, min_spk_sep=np.min(v), median_spk_sep=np.median(v)))
pd.DataFrame(per_spk).to_csv(os.path.join(RES, "single_feature_per_speaker.csv"), index=False)


# ---------- 4. trivial-feature classifiers ----------
def models():
    return {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
            "hgb": HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.1,
                                                  random_state=SEED)}


def cv_eval(d, feats, split, label="fake"):
    X = d[feats].fillna(d[feats].median()).values
    y = d[label].values
    out = {}
    for mname, _ in models().items():
        oof = np.zeros(len(y))
        if split == "speaker_disjoint":
            # GroupKFold over 17 speakers -> 4-5 held-out speakers per fold, none seen in training
            folds = GroupKFold(n_splits=4).split(X, y, d.speaker.values)
        else:
            folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)
        for tr, te in folds:
            m = models()[mname]
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        out[mname] = (roc_auc_score(y, oof), eer(y, oof))
    return out


clf_rows = []
for t, d in tasks.items():
    if t.startswith("realPart2"):
        continue
    for fs_name, feats in FEATSETS.items():
        for split in ["speaker_disjoint", "random"]:
            r = cv_eval(d, feats, split)
            for m, (auc, e) in r.items():
                clf_rows.append(dict(task=t, featureset=fs_name, split=split, model=m,
                                     auc=auc, eer=e, n=len(d)))
clf = pd.DataFrame(clf_rows)
clf.to_csv(os.path.join(RES, "trivial_classifier.csv"), index=False)

# "leave-one-system-out": train real vs VITS, test real vs Tacotron (speaker-disjoint),
# shows whether a single shortcut is shared by both systems
lso = []
for tr_sys, te_sys in [("vits", "tacotron"), ("tacotron", "vits")]:
    for fs_name in ["all_trivial", "no_samplerate_feats (16k-resampled bandwidth only)",
                    "no_level_no_samplerate (as if loudness-normalised + resampled)"]:
        feats = FEATSETS[fs_name]
        spk = np.array(sorted(cs.speaker.unique()))
        rng = np.random.default_rng(SEED)
        rng.shuffle(spk)
        tr_spk, te_spk = set(spk[:9]), set(spk[9:])
        dtr = cs[cs.cls.isin(["real", tr_sys]) & cs.speaker.isin(tr_spk)]
        dte = cs[cs.cls.isin(["real", te_sys]) & cs.speaker.isin(te_spk)]
        for mname in ["logreg", "hgb"]:
            m = models()[mname]
            med = dtr[feats].median()
            m.fit(dtr[feats].fillna(med).values, dtr.fake.values)
            s = m.predict_proba(dte[feats].fillna(med).values)[:, 1]
            lso.append(dict(train=tr_sys, test=te_sys, featureset=fs_name, model=mname,
                            auc=roc_auc_score(dte.fake, s), eer=eer(dte.fake.values, s)))
pd.DataFrame(lso).to_csv(os.path.join(RES, "cross_system_transfer.csv"), index=False)

# ---------- 5. text / utterance matching and speaker overlap ----------
spk_sets = {c: set(cs[cs.cls == c].speaker) for c in ["real", "vits", "tacotron"]}
ids = {(c, p): cs[(cs.cls == c) & (cs.part == p)].groupby("speaker").utt_id.apply(set)
       for c, p in [("real", "Part1"), ("real", "Part2"), ("vits", "spoof"), ("tacotron", "spoof")]}
idover = {}
for a_ in ids:
    for b_ in ids:
        if a_ < b_:
            ov = [len(ids[a_][s] & ids[b_][s]) for s in ids[a_].index if s in ids[b_].index]
            idover[f"{a_[0]}{a_[1]} & {b_[0]}{b_[1]}"] = float(np.mean(ov))
# duration correlation for same speaker + same utt_id (same text -> correlated durations)
piv = cs.pivot_table(index=["speaker", "utt_id"], columns="grp", values="duration_s")
durcorr = {}
for a_, b_ in [("real_Part2", "vits"), ("real_Part2", "tacotron"), ("vits", "tacotron"),
               ("real_Part1", "real_Part2"), ("real_Part1", "vits")]:
    pp = piv[[a_, b_]].dropna()
    rng = np.random.default_rng(SEED)
    shuf = np.corrcoef(pp[a_], rng.permutation(pp[b_].values))[0, 1]
    durcorr[f"{a_}~{b_}"] = dict(n_pairs=len(pp), r=float(np.corrcoef(pp[a_], pp[b_])[0, 1]),
                                 r_shuffled=float(shuf))
# same utt_id across different speakers (are sentence ids shared across speakers?)
xs = cs[cs.grp == "real_Part2"].pivot_table(index="utt_id", columns="speaker", values="duration_s")
cc = xs.corr().values
durcorr["real_Part2 across speakers (mean pairwise r of durations by utt_id)"] = float(
    cc[np.triu_indices_from(cc, 1)].mean())
text_check = dict(speakers=dict((k, sorted(v)) for k, v in spk_sets.items()),
                  mean_shared_utt_ids_per_speaker=idover, duration_correlation=durcorr)
json.dump(text_check, open(os.path.join(RES, "text_speaker_overlap.json"), "w"), indent=1)

# ---------- 6. IndicSynth fakes vs CSALT bona fide (cross-dataset pairing) ----------
real = cs[cs.cls == "real"].copy()
xd_rows, xd_clf = [], []
for model in ["freevc24", "xtts_v2", "all"]:
    f_ = isy if model == "all" else isy[isy.cls == model]
    d = pd.concat([real.assign(fake=0), f_.assign(fake=1)], ignore_index=True)
    for f in FEATS:
        x = d[f].fillna(d[f].median()).values
        if np.unique(x).size == 1:
            continue
        s, a = sep(d.fake, x)
        lo, hi = boot_ci(d.fake.values, x, n=300)
        xd_rows.append(dict(fake=model, feature=f, sep=s, auc_raw=a, ci_lo=lo, ci_hi=hi))
    for fs_name in ["all_trivial", "no_samplerate_feats (16k-resampled bandwidth only)",
                    "no_level_no_samplerate (as if loudness-normalised + resampled)"]:
        r = cv_eval(d, FEATSETS[fs_name], "speaker_disjoint")
        for m, (auc, e) in r.items():
            xd_clf.append(dict(fake=model, featureset=fs_name, split="speaker_disjoint",
                               model=m, auc=auc, eer=e, n=len(d)))
pd.DataFrame(xd_rows).to_csv(os.path.join(RES, "indicsynth_vs_csalt_real_single_feature.csv"),
                             index=False)
pd.DataFrame(xd_clf).to_csv(os.path.join(RES, "indicsynth_vs_csalt_real_classifier.csv"),
                            index=False)

# ---------- 7. figures ----------
COL = {"real_Part1": "tab:green", "real_Part2": "tab:olive", "vits": "tab:red",
       "tacotron": "tab:purple", "indicsynth_freevc24": "tab:orange",
       "indicsynth_xtts_v2": "tab:brown"}
lt = np.load(os.path.join(OUT, "ltas_csalt.npz"), allow_pickle=True)
lti = np.load(os.path.join(OUT, "ltas_indicsynth.npz"), allow_pickle=True)
grid = lt["grid"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for g in ["real_Part1", "real_Part2", "vits", "tacotron"]:
    m = (cs.grp == g).values
    for k, sub in [(0, m & (cs.sr == 16000).values), (1, m & (cs.sr == 20000).values)]:
        if sub.sum():
            ax[k].plot(grid, np.nanmedian(lt["ltas"][sub], 0), color=COL[g],
                       label=f"{g} (n={sub.sum()})")
for g in ["freevc24", "xtts_v2"]:
    m = (isy.cls == g).values
    ax[1].plot(grid, np.nanmedian(lti["ltas"][m], 0), color=COL["indicsynth_" + g],
               label=f"IndicSynth {g} 24 kHz (n={m.sum()})", ls="--")
ax[0].set_title("Median long-term spectrum, 16 kHz files")
ax[1].set_title("Median long-term spectrum, 20 / 24 kHz files")
for a in ax:
    a.set_xlabel("Hz"); a.set_ylabel("dB re clip peak"); a.set_ylim(-110, 5); a.legend(fontsize=8)
    a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "ltas_by_class.png"), dpi=120); plt.close()

hist_feats = [("duration_s", np.linspace(0, 25, 60)), ("lead_sil_40_s", np.linspace(0, 1.5, 60)),
              ("trail_sil_40_s", np.linspace(0, 1.5, 60)), ("digital_sil_share", np.linspace(0, .4, 60)),
              ("peak_dbfs", np.linspace(-30, 0.5, 62)), ("rms_dbfs", np.linspace(-45, -5, 60)),
              ("e16_above_4k", np.logspace(-5, -0.5, 60)), ("spectral_hole_share", np.linspace(0, 1, 60)),
              ("pause_level_dbfs", np.linspace(-90, -10, 60))]
fig, axs = plt.subplots(3, 3, figsize=(15, 11))
for a, (f, bins) in zip(axs.flat, hist_feats):
    for g in ["real_Part1", "real_Part2", "vits", "tacotron"]:
        a.hist(cs.loc[cs.grp == g, f].clip(bins[0], bins[-1]), bins=bins, histtype="step",
               density=True, color=COL[g], label=g, lw=1.4)
    if f == "e16_above_4k":
        a.set_xscale("log")
    a.set_title(f); a.grid(alpha=.3)
axs[0, 0].legend()
plt.suptitle("CSALT Urdu: per-class distributions of trivial features (all 6,794 clips)")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "hist_trivial_features.png"), dpi=110); plt.close()

# top single-feature bars
top = sf[sf.task == "real_vs_allfake"].sort_values("sep", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top.feature[::-1], top.sep[::-1], xerr=[top.sep[::-1] - top.ci_lo[::-1],
                                                 top.ci_hi[::-1] - top.sep[::-1]], color="tab:gray")
ax.axvline(0.698, color="tab:blue", ls="--", label="FoR loudness (0.698)")
ax.axvline(0.645, color="tab:cyan", ls=":", label="FoR energy >4 kHz (0.645)")
ax.set_xlim(0.5, 1.0); ax.set_xlabel("max(AUC, 1-AUC), 95% bootstrap CI")
ax.set_title("CSALT Urdu: single-feature separability, real vs all fake"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "single_feature_auc.png"), dpi=120); plt.close()

summary = dict(seed=SEED, n_boot=NBOOT,
               n_csalt=cs.grp.value_counts().to_dict(), n_indicsynth=isy.cls.value_counts().to_dict())
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
print("done")
