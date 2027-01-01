# Score all clips x conditions with VoxShield v1.0 (run 4 ResNet18 + attention pooling).
# Preprocessing is copied from /projects/sandbox/VoxShield/app.py (not imported: app.py imports gradio
# at module level). The repo is used read-only; attention_pool.py is imported from it.
# Output: results/scores_voxshield.csv  (higher score = more likely fake)
# Usage: python score_voxshield.py [--conditions clean,opus16] [--limit N]
import argparse, json, os, sys, time
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import librosa, numpy as np, pandas as pd, soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/projects/sandbox/VoxShield"
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from make_conditions import CONDITIONS, out_path

MODEL_FILE = os.path.join(HERE, "models", "voxshield-v1.0.keras")
ATTN_FILE = os.path.join(REPO, "models", "attn_pool.keras")
ATTN_SETTINGS = os.path.join(REPO, "models", "attn_pool_settings.json")
# --- constants identical to app.py ---
TRIM_DB, SR, LENGTH, STEP = 40, 16000, 32000, 16000
N_FFT, HOP, N_MELS = 1024, 256, 128
TOP_K, SILENCE_DB, TEMPERATURE = 3, -50, 1.76


def load_audio(path):          # app.py load_audio (TRIM_EDGES=True)
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    if len(audio) > 0:
        trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_DB)
        if len(trimmed) > 0:
            audio = trimmed
    return audio

def cut_windows(audio):        # app.py cut_windows
    if len(audio) < LENGTH:
        audio = np.tile(audio, int(np.ceil(LENGTH / len(audio))))[:LENGTH]
    starts = list(range(0, len(audio) - LENGTH + 1, STEP))
    if starts[-1] != len(audio) - LENGTH:
        starts.append(len(audio) - LENGTH)
    return [(s / SR, audio[s:s + LENGTH]) for s in starts]

def loudness_db(w):
    return 20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-10)

def make_logmel(w):
    mel = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(mel).astype("float16").astype("float32")

def to_model_input(spec):
    spec = (spec - spec.mean()) / (spec.std() + 1e-6)
    return np.repeat(spec[:, :, None], 3, axis=2)


def build():
    import keras, keras_hub, tensorflow as tf  # noqa: F401
    import attention_pool  # noqa: F401  registers the custom layer
    m = keras.saving.load_model(MODEL_FILE, compile=False)
    backbone = next(l for l in m.layers if "backbone" in l.name)
    pool = next(l for l in m.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
    dense = next(l for l in m.layers if isinstance(l, keras.layers.Dense))
    s = json.load(open(ATTN_SETTINGS))
    attn = keras.saving.load_model(ATTN_FILE, compile=False)

    @tf.function(reduce_retracing=True)
    def win(batch):
        emb = pool(backbone(batch, training=False))
        return emb, (tf.matmul(emb, dense.kernel) + dense.bias)[:, 0]
    return win, attn, s["temperature"], s["threshold"]


def score_clips(paths, win, attn, t_a):
    out = []
    for p in paths:
        audio = load_audio(p)
        speech = [w for _, w in cut_windows(audio) if loudness_db(w) > SILENCE_DB]
        if not speech:
            out.append((np.nan, np.nan, 0)); continue
        batch = np.stack([to_model_input(make_logmel(w)) for w in speech]).astype("float32")
        emb, logits = [t.numpy() for t in win(batch)]
        scores = 1 / (1 + np.exp(-logits.astype("float64") / TEMPERATURE))
        z, _ = attn((emb[None].astype("float32"), np.ones((1, len(emb)), "float32")), training=False)
        att = float(1 / (1 + np.exp(-float(np.asarray(z)[0, 0]) / t_a)))
        out.append((att, float(np.sort(scores)[-TOP_K:].mean()), len(speech)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "scores_voxshield.csv"))
    a = ap.parse_args()
    m = pd.read_csv(os.path.join(HERE, "results", "manifest.csv"))
    if a.limit:
        m = m.head(a.limit)
    done = set()
    if os.path.exists(a.out):
        d = pd.read_csv(a.out); done = set(zip(d.condition, d.clip_id))
    win, attn, t_a, th_a = build()
    for cond in a.conditions.split(","):
        todo = m[[(cond, c) not in done for c in m.clip_id]]
        if todo.empty:
            continue
        t0 = time.time()
        for i in range(0, len(todo), 100):
            ch = todo.iloc[i:i + 100]
            res = score_clips([out_path(cond, c) for c in ch.clip_id], win, attn, t_a)
            df = pd.DataFrame(dict(detector="voxshield", condition=cond, clip_id=ch.clip_id.values,
                                   lang=ch.lang.values, label=ch.label.values, speaker=ch.speaker.values,
                                   system=ch.system.values, score_attention=[r[0] for r in res],
                                   score_top3=[r[1] for r in res], n_windows=[r[2] for r in res]))
            df.to_csv(a.out, mode="a", header=not os.path.exists(a.out), index=False)
        print(cond, len(todo), "clips", round(time.time() - t0, 1), "s", flush=True)
