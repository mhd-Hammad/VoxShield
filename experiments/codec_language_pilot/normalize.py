# Shortcut-removed copy of every clean clip, written as <COND_DIR>/clean/... (then codecs are applied on top).
# Removes the three shortcuts found in 07-urdu-shortcut-audit.md:
#   1. peak/loudness: fakes peak at 0 dBFS, real ~-11 dBFS  -> RMS-normalize every clip to -26 dBFS (peak-limited to -1 dBFS)
#   2. padded edge silence (VITS ~0.6 s trailing)            -> trim leading/trailing silence, top_db=40, keep 50 ms margin
#   3. sample rate (Tacotron 20 kHz)                          -> every clip is already resampled to 16 kHz in the clean set
import os, sys
from multiprocessing import Pool
import librosa, numpy as np, pandas as pd, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SRC = "/projects/sandbox/experiments/data/conditions/clean"
DST = os.path.join(os.environ["COND_DIR"], "clean")
SR, TARGET_RMS_DB, PEAK_DB, MARGIN = 16000, -26.0, -1.0, int(0.05 * 16000)

def one(name):
    x, sr = sf.read(os.path.join(SRC, name), dtype="float32"); assert sr == SR
    _, (a, b) = librosa.effects.trim(x, top_db=40)
    y = x[max(0, a - MARGIN): min(len(x), b + MARGIN)]
    if len(y) < SR // 2: y = x                                   # never trim below 0.5 s
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    y = y * (10 ** (TARGET_RMS_DB / 20) / rms)
    pk = np.abs(y).max()
    if pk > 10 ** (PEAK_DB / 20): y = y * (10 ** (PEAK_DB / 20) / pk)
    sf.write(os.path.join(DST, name), y, SR, subtype="PCM_16")
    return name, len(x) / SR, len(y) / SR, 20 * np.log10(np.abs(y).max() + 1e-9), 20 * np.log10(np.sqrt(np.mean(y**2)) + 1e-9)

if __name__ == "__main__":
    os.makedirs(DST, exist_ok=True)
    names = sorted(os.listdir(SRC))
    with Pool(8) as p: rows = p.map(one, names, chunksize=16)
    pd.DataFrame(rows, columns=["file", "dur_in", "dur_out", "peak_db", "rms_db"]).to_csv(
        os.path.join(HERE, "results", "normalize_log.csv"), index=False)
    print("normalized", len(rows))
