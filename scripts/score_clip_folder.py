"""
VoxShield - score a folder of test clips with the trained model (batch scorer)

Usage:
    python scripts/score_clip_folder.py                          # data/external/probe_set -> results/probe_set/results_<model>.csv
    python scripts/score_clip_folder.py data/external/heldout_set  # -> results/heldout_set/

The folder needs a sources.csv with at least the columns: file, label (real / fake).
Uses the same preprocessing and model as app.py. For each clip it records the verdict and properties
that may explain it: pause level, share of digitally silent frames, energy above 4 kHz.
"""

import csv
import os
import sys

import numpy as np
import librosa
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import app  # noqa: E402

FOLDER = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "external", "probe_set")
OUT_DIR = os.path.join(ROOT, "results", os.path.basename(os.path.normpath(FOLDER)))
MODEL_NAME = (os.path.splitext(os.path.basename(app.MODEL_FILE))[0] + ("" if app.TRIM_EDGES else "_notrim")
              + ("_attention" if app.use_attention() else ""))


def clip_properties(audio):
    # measurements that can explain a verdict
    rms = librosa.feature.rms(y=audio, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-10)
    S = np.abs(librosa.stft(audio, n_fft=1024, hop_length=256)) ** 2
    f = librosa.fft_frequencies(sr=16000, n_fft=1024)
    return {
        "pause_db": float(np.median(db[db <= np.percentile(db, 20)])),   # level of the quietest 20% of frames
        "digital_silence_pct": float(100 * np.mean(db < -80)),           # frames that are (almost) exactly silent
        "above_4k_pct": float(100 * S[f >= 4000].sum() / S.sum()),        # share of energy above 4 kHz
    }


def main():
    sources = list(csv.DictReader(open(os.path.join(FOLDER, "sources.csv"), encoding="utf-8")))
    rows = []
    for r in sources:
        path = os.path.join(FOLDER, r["file"])
        result, duration = app.check_file(path)
        if result is None:
            print("no speech:", r["file"])
            continue
        p = clip_properties(app.load_audio(path))
        s = result["scores"]
        rows.append({
            "file": r["file"], "label": r["label"], "sample_rate": sf.info(path).samplerate,
            "duration_s": round(duration, 1), "score": round(result["score"], 3),
            "median_window": round(float(np.median(s)), 3),
            "verdict": "fake" if result["score"] > result["threshold"] else "real",
            **{k: round(v, 2) for k, v in p.items()},
        })

    rows.sort(key=lambda x: (x["label"], x["score"]))
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"results_{MODEL_NAME}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'':3s}{'file':42s} {'label':5s} {'score':>6s} {'verdict':>7s} {'pause dB':>8s} {'silent%':>7s} {'>4kHz%':>6s}")
    for x in rows:
        mark = "OK " if x["verdict"] == x["label"] else "XX "
        print(f"{mark}{x['file'][:42]:42s} {x['label']:5s} {x['score']:>6.3f} {x['verdict']:>7s} "
              f"{x['pause_db']:>8.1f} {x['digital_silence_pct']:>7.1f} {x['above_4k_pct']:>6.2f}")
    for lab in ["fake", "real"]:
        g = [x for x in rows if x["label"] == lab]
        if g:
            print(f"{lab}: {sum(x['verdict'] == lab for x in g)}/{len(g)} correct")
    print("saved", out)


if __name__ == "__main__":
    main()
