"""Helpers shared with analysis.py (copied verbatim from it) for mss_features.py."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
NBOOT = 1000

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



def models():
    return {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
            "hgb": HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.1,
                                                  random_state=SEED)}


