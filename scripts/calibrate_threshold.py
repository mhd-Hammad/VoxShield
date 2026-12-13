"""
VoxShield - temperature and threshold for the app, from validation scores only

Usage:
    python scripts/calibrate_threshold.py run4_phoneband

Reads results/validation/<run>_val_scores.csv (FoR val) and results/validation/<run>_asvdev_scores.csv (ASVspoof dev subset),
both written by the training notebook (clean score + phone-band copy score per window).
1. temperature T: score = sigmoid(logit / T), fitted on all validation windows (clean + phone),
   every (dataset, label) group weighted the same so the 3:1 fake share of ASVspoof dev does not tilt it
2. threshold: clip verdict like the app (mean of the top 3 window scores per clip),
   highest threshold where fakes missed <= TARGET_MISS on FoR and on ASVspoof, clean and phone
No test, eval or held-out data is used.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = sys.argv[1] if len(sys.argv) > 1 else "run4_phoneband"
TARGET_MISS = 0.05
TOP_K = 3

def logit(p):
    p = np.clip(p.astype("float64"), 1e-7, 1 - 1e-7)   # saved scores are float32, 1.0 means "at least 1-1e-7"
    return np.log(p / (1 - p))

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# one row per window and condition (clean / phone)
fv = pd.read_csv(os.path.join(ROOT, "results", "validation", f"{RUN}_val_scores.csv"))
fv["clip"] = fv["path"]                                # FoR: one window per clip
ad = pd.read_csv(os.path.join(ROOT, "results", "validation", f"{RUN}_asvdev_scores.csv"))
rows = []
for name, d in [("FoR", fv), ("ASV", ad)]:
    for cond, col in [("clean", "score"), ("phone", "score_phone")]:
        rows.append(pd.DataFrame({"set": name, "cond": cond, "clip": d["clip"].values,
                                  "y": (d.label == "fake").values.astype(int), "z": logit(d[col].values)}))
w = pd.concat(rows, ignore_index=True)
w["weight"] = 1.0 / w.groupby(["set", "y"]).z.transform("size")

# 1. temperature
def loss(t):
    p = np.clip(sigmoid(w.z / t), 1e-12, 1 - 1e-12)
    return -np.sum(w.weight * (w.y * np.log(p) + (1 - w.y) * np.log(1 - p))) / w.weight.sum()
T = minimize_scalar(loss, bounds=(0.5, 20), method="bounded").x
print(f"temperature T = {T:.2f}   (weighted log-loss {loss(1.0):.4f} at T=1 -> {loss(T):.4f})")

# 2. clip scores like the app: mean of the top 3 calibrated window scores
w["p"] = sigmoid(w.z / T)
clips = (w.groupby(["set", "cond", "clip", "y"]).p
          .apply(lambda s: np.sort(s.values)[-TOP_K:].mean()).reset_index())
print("clips:", clips.groupby(["set", "cond", "y"]).size().unstack().to_dict())

def miss_rate(g, th):
    return np.mean(g.p[g.y == 1] <= th)
def false_alarm(g, th):
    return np.mean(g.p[g.y == 0] > th)

groups = {k: g for k, g in clips.groupby(["set", "cond"])}
grid = np.unique(np.concatenate([np.linspace(0.001, 0.999, 999), clips.p.values]))
ok = [th for th in grid if all(miss_rate(g, th) <= TARGET_MISS for g in groups.values())]
TH = float(max(ok))
print(f"threshold = {TH:.3f}   (highest with fakes missed <= {100 * TARGET_MISS:.0f}% in every group)\n")

table = []
for th in [0.5, TH]:
    for (s, c), g in groups.items():
        table.append({"threshold": round(th, 3), "set": s, "cond": c,
                      "fakes missed %": round(100 * miss_rate(g, th), 2),
                      "real called fake %": round(100 * false_alarm(g, th), 2)})
print(pd.DataFrame(table).to_string(index=False))
