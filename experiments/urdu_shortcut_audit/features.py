"""Per-clip trivial-feature extraction for the Urdu shortcut audit.

Usage:
    python features.py   # writes features_csalt.csv, features_indicsynth.csv, ltas_*.npz

All features are "trivial": they describe recording/encoding conditions,
not speech content. Definitions are documented in
VoxShield/docs/research/07-urdu-shortcut-audit.md.
"""
import glob
import io
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import scipy.signal as ss

ROOT = "/projects/sandbox/experiments/data/audit"
OUT = os.path.dirname(os.path.abspath(__file__))
SEED = 0
EPS = 1e-12
COMMON_SR = 16000
FRAME = 0.025  # s
HOP = 0.010  # s
# common frequency grid for long-term average spectrum (LTAS) plots, 0..12 kHz
LTAS_GRID = np.arange(0, 12001, 50)


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), EPS))


def ltas(y, sr):
    """Long-term average spectrum via Welch (Hann, 1024 @16k-equivalent ~ 64 ms)."""
    nper = int(2 ** np.round(np.log2(0.064 * sr)))
    f, p = ss.welch(y, fs=sr, nperseg=nper, noverlap=nper // 2, window="hann",
                    detrend=False, scaling="density")
    return f, p


def cutoff_freq(f, p_db, drop_db):
    """Highest frequency whose smoothed LTAS level is within drop_db of the LTAS peak.
    Smoothing: 5-bin moving average (~80 Hz) to reduce ripple."""
    sm = np.convolve(np.pad(p_db, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    above = np.where(sm >= sm.max() - drop_db)[0]
    return float(f[above[-1]]) if len(above) else 0.0


def steepest_drop(f, p_db, lo=3000.0):
    """Largest level drop (dB) across a 500 Hz span above `lo`, and where it occurs.
    A brick-wall lowpass (MP3/AAC/resampler) shows as a large, narrow drop."""
    sm = np.convolve(np.pad(p_db, 1, mode="edge"), np.ones(3) / 3, mode="valid")
    df = f[1] - f[0]
    span = max(1, int(round(500 / df)))
    idx = np.where((f >= lo) & (f <= f[-1] - 100))[0]
    best, where = 0.0, np.nan
    for i in idx:
        j = i + span
        if j >= len(f) - 1:
            break
        d = sm[i] - sm[j]
        if d > best:
            best, where = d, f[i] + 250
    return float(best), float(where)


def clip_features(y, sr):
    feat = {}
    n = len(y)
    feat["duration_s"] = n / sr
    feat["peak_dbfs"] = float(db(np.max(np.abs(y))))
    feat["rms_dbfs"] = float(db(np.sqrt(np.mean(y ** 2))))
    feat["dc_offset"] = float(np.mean(y))
    feat["abs_dc_offset_db"] = float(db(np.mean(y)))
    feat["clip_share"] = float(np.mean(np.abs(y) >= 0.999))
    feat["exact_zero_share"] = float(np.mean(y == 0))

    # leading / trailing silence relative to clip max (librosa.effects.trim)
    for top in (40, 60):
        _, (a, b) = librosa.effects.trim(y, top_db=top, frame_length=512, hop_length=128)
        feat[f"lead_sil_{top}_s"] = a / sr
        feat[f"trail_sil_{top}_s"] = (n - b) / sr

    # frame RMS in absolute dBFS
    fl, hl = int(FRAME * sr), int(HOP * sr)
    rms = librosa.feature.rms(y=y, frame_length=fl, hop_length=hl, center=False)[0]
    rdb = db(rms)
    feat["digital_sil_share"] = float(np.mean(rdb < -80))
    feat["frames_below_60_share"] = float(np.mean(rdb < -60))
    # in-speech pause level: inside trimmed region (top_db 40), the 10th percentile
    # of frame level, and the level relative to speech (90th pct)
    _, (a, b) = librosa.effects.trim(y, top_db=40, frame_length=512, hop_length=128)
    seg = rdb[int(a / hl): max(int(a / hl) + 1, int(b / hl))]
    feat["pause_level_dbfs"] = float(np.percentile(seg, 10))
    feat["speech_level_dbfs"] = float(np.percentile(seg, 90))
    feat["pause_to_speech_db"] = feat["pause_level_dbfs"] - feat["speech_level_dbfs"]
    feat["active_rms_dbfs"] = float(db(np.sqrt(np.mean(y[a:b] ** 2)))) if b > a else feat["rms_dbfs"]

    # LTAS at native rate
    f, p = ltas(y, sr)
    pdb = 10 * np.log10(p + EPS)
    for d in (40, 50, 60):
        feat[f"cutoff_{d}db_hz"] = cutoff_freq(f, pdb, d)
    feat["cutoff_50db_rel_nyq"] = feat["cutoff_50db_hz"] / (sr / 2)
    tot = p.sum() + EPS
    feat["e_above_4k"] = float(p[f >= 4000].sum() / tot)
    feat["e_above_7k"] = float(p[f >= 7000].sum() / tot)
    feat["steep_drop_db"], feat["steep_drop_hz"] = steepest_drop(f, pdb)
    # top-band level: mean LTAS level in the last 5% below Nyquist, relative to peak
    top = f >= 0.95 * f[-1]
    feat["nyq_band_rel_db"] = float(pdb[top].mean() - pdb.max())
    # spectral flatness of the LTAS in 4 kHz..Nyquist (holes/sharp structure lower it)
    hb = p[(f >= 4000)]
    feat["hf_ltas_flatness"] = float(np.exp(np.mean(np.log(hb + EPS))) / (np.mean(hb) + EPS))

    # spectral holes: STFT cells >=3 kHz in speech-active frames that sit >70 dB
    # below that frame's max (MP3 psychoacoustic zeroing produces such holes)
    S = np.abs(librosa.stft(y, n_fft=512 if sr <= 16000 else 640, hop_length=hl)) ** 2
    fs_ = librosa.fft_frequencies(sr=sr, n_fft=512 if sr <= 16000 else 640)
    Sdb = 10 * np.log10(S + EPS)
    fmax = Sdb.max(axis=0)
    active = fmax > (fmax.max() - 30)
    band = (fs_ >= 3000) & (fs_ <= 0.95 * sr / 2)
    if active.any():
        sub = Sdb[band][:, active] - fmax[active][None, :]
        feat["spectral_hole_share"] = float(np.mean(sub < -70))
    else:
        feat["spectral_hole_share"] = np.nan

    # bandwidth features after resampling everything to 16 kHz, so that
    # differences in sample rate alone do not drive them
    y16 = y if sr == COMMON_SR else librosa.resample(y, orig_sr=sr, target_sr=COMMON_SR,
                                                     res_type="soxr_hq")
    f16, p16 = ltas(y16, COMMON_SR)
    p16db = 10 * np.log10(p16 + EPS)
    feat["cutoff16_50db_hz"] = cutoff_freq(f16, p16db, 50)
    tot16 = p16.sum() + EPS
    feat["e16_above_4k"] = float(p16[f16 >= 4000].sum() / tot16)
    feat["e16_above_7k"] = float(p16[f16 >= 7000].sum() / tot16)
    # LTAS on a common grid, normalised to its peak, for figures
    grid = np.interp(LTAS_GRID, f, pdb - pdb.max(), right=np.nan)
    return feat, grid


def info_feats(sfinfo, nbytes):
    return {"sr": sfinfo.samplerate, "channels": sfinfo.channels,
            "container": sfinfo.format, "subtype": sfinfo.subtype,
            "file_bytes": nbytes}


def process_csalt(path):
    rel = os.path.relpath(path, os.path.join(ROOT, "csalt"))
    parts = rel.split("/")
    cls = {"Bonafide": "real", "Spoofed_TTS": "vits", "Spoofed_Tacotron": "tacotron"}[parts[0]]
    meta = {"dataset": "csalt", "path": rel, "cls": cls, "speaker": parts[1],
            "part": parts[2].replace(" ", "") if cls == "real" else "spoof",
            "utt_id": int(os.path.splitext(parts[-1])[0])}
    i = sf.info(path)
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    feat, grid = clip_features(y, sr)
    return {**meta, **info_feats(i, os.path.getsize(path)), **feat}, grid


def process_indic(args):
    name, b, model, tgt, gender, text = args
    bio = io.BytesIO(b)
    i = sf.info(bio)
    bio.seek(0)
    y, sr = sf.read(bio, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    feat, grid = clip_features(y, sr)
    meta = {"dataset": "indicsynth", "path": name, "cls": model, "speaker": f"is_{tgt}",
            "part": gender, "utt_id": -1, "text": text}
    return {**meta, **info_feats(i, len(b)), **feat}, grid


def run(items, fn, tag):
    with Pool(8) as pool:
        res = pool.map(fn, items, chunksize=8)
    df = pd.DataFrame([r[0] for r in res])
    grids = np.stack([r[1] for r in res])
    df.to_csv(os.path.join(OUT, f"features_{tag}.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, f"ltas_{tag}.npz"), grid=LTAS_GRID, ltas=grids,
                        cls=df["cls"].values)
    print(tag, df.shape)


def main(which):
    if "csalt" in which:
        files = sorted(glob.glob(os.path.join(ROOT, "csalt", "*", "**", "*.wav"), recursive=True))
        run(files, process_csalt, "csalt")
    if "indic" in which:
        import pyarrow.parquet as pq
        rng = np.random.default_rng(SEED)
        items = []
        for p in sorted(glob.glob(os.path.join(ROOT, "indicsynth", "Urdu", "*.parquet"))):
            t = pq.read_table(p).to_pandas()
            idx = rng.choice(len(t), size=min(1000, len(t)), replace=False)
            for k in sorted(idx):
                r = t.iloc[k]
                items.append((r["audio"]["path"], r["audio"]["bytes"], r["Generative Model"],
                              r["Target Speaker ID"], r["Gender"], r["TTS Transcript"]))
        run(items, process_indic, "indicsynth")


if __name__ == "__main__":
    main(sys.argv[1:] or ["csalt", "indic"])
