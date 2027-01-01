# Apply every channel condition to every clip in manifest.csv; output = 16 kHz mono 16-bit PCM WAV
# Usage: python make_conditions.py [--limit N]
import argparse, hashlib, os, subprocess, tempfile
from multiprocessing import Pool
import librosa, numpy as np, pandas as pd, soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
FF = os.path.join(HERE, "bin", "ffmpeg-7.0.2-amd64-static", "ffmpeg")
OUTDIR = os.environ.get("COND_DIR", "/projects/sandbox/experiments/data/conditions")
SR = 16000

# name -> (ffmpeg encode args, container extension). Every encode starts from the clean 16 kHz WAV.
FFMPEG_CONDITIONS = {
    "opus16":  (["-ar", "16000", "-c:a", "libopus", "-b:a", "16k", "-application", "voip"], "ogg"),
    "opus24":  (["-ar", "16000", "-c:a", "libopus", "-b:a", "24k", "-application", "voip"], "ogg"),
    "mp3_32":  (["-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k"], "mp3"),
    "tel_g711": (["-af", "highpass=f=300:poles=2,lowpass=f=3400:poles=2", "-ar", "8000", "-c:a", "pcm_mulaw"], "wav"),
    "amrnb_12k2": (["-ar", "8000", "-c:a", "libopencore_amrnb", "-b:a", "12.2k"], "amr"),
    "amrwb_12k65": (["-ar", "16000", "-c:a", "libvo_amrwbenc", "-b:a", "12.65k"], "amr"),
}
LOSS = {"opus16_loss5": 0.05, "opus16_loss10": 0.10}   # applied on top of decoded opus16
CONDITIONS = ["clean"] + list(FFMPEG_CONDITIONS) + list(LOSS)
FRAME = int(0.020 * SR)   # 20 ms = one Opus packet at default frame size


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def out_path(cond, clip_id):
    return os.path.join(OUTDIR, cond, clip_id.replace("/", "__").rsplit(".", 1)[0] + ".wav")


def packet_loss(x, p, seed):
    # drop whole 20 ms frames i.i.d. with probability p; dropped frames are zero-filled with 2 ms
    # linear fades at the edges of each gap (no codec PLC). Simulates late/lost packets without FEC.
    rng = np.random.default_rng(seed)
    y = x.copy()
    n = int(np.ceil(len(x) / FRAME))
    lost = rng.random(n) < p
    gain = np.ones(len(x))
    for i in np.flatnonzero(lost):
        gain[i * FRAME:(i + 1) * FRAME] = 0
    fade = int(0.002 * SR)
    k = np.ones(2 * fade + 1) / (2 * fade + 1)
    gain = np.minimum(gain, np.convolve(gain, k, mode="same"))   # soft edges, gap stays zero inside
    return (y * gain).astype("float32"), float(lost.mean())


def process(row):
    clip_id, wav = row
    log = []
    clean = out_path("clean", clip_id)
    if not os.path.exists(clean):
        x, sr = sf.read(wav, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != SR:
            x = librosa.resample(x, orig_sr=sr, target_sr=SR)
        os.makedirs(os.path.dirname(clean), exist_ok=True)
        sf.write(clean, np.clip(x, -1, 1), SR, subtype="PCM_16")
    for cond, (args, ext) in FFMPEG_CONDITIONS.items():
        dst = out_path(cond, clip_id)
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            enc = os.path.join(td, "enc." + ext)
            run([FF, "-y", "-nostdin", "-i", clean, "-ac", "1", *args, enc])
            run([FF, "-y", "-nostdin", "-i", enc, "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", dst])
            log.append((clip_id, cond, os.path.getsize(enc)))
    base, _ = sf.read(out_path("opus16", clip_id), dtype="float32")
    for cond, p in LOSS.items():
        dst = out_path(cond, clip_id)
        if os.path.exists(dst):
            continue
        seed = int(hashlib.md5((clip_id + cond).encode()).hexdigest()[:8], 16)
        y, frac = packet_loss(base, p, seed)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sf.write(dst, y, SR, subtype="PCM_16")
        log.append((clip_id, cond, frac))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    m = pd.read_csv(os.path.join(HERE, "results", "manifest.csv"))
    if a.limit:
        m = m.head(a.limit)
    with Pool(8) as pool:
        logs = pool.map(process, list(zip(m.clip_id, m.wav)), chunksize=4)
    rows = [r for l in logs for r in l]
    f = os.path.join(HERE, "results", "condition_log.csv")
    pd.DataFrame(rows, columns=["clip_id", "condition", "value"]).to_csv(
        f, mode="a", header=not os.path.exists(f), index=False)
    print("done", len(m), "clips;", len(rows), "new files")
