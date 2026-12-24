# voxshield web app: upload a voice note, get a verdict, a grad-cam heatmap and a score per window
import os
import shutil
import subprocess
import tempfile

os.environ.setdefault("KERAS_BACKEND", "tensorflow")   # Grad-CAM below uses TensorFlow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")     # hide TensorFlow start-up messages

import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")                                   # draw plots without a window
import gradio as gr
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Settings (must match preprocessing and training)
# ---------------------------------------------------------------------------
HERE       = os.path.dirname(os.path.abspath(__file__))
# run 4 = FoR + ASVspoof + phone-band fix (notebook 12); env var lets us compare with older runs
MODEL_FILE = os.path.join(HERE, "models", os.environ.get("VOX_MODEL", "voxshield-v1.0.keras"))
TRIM_EDGES = os.environ.get("VOX_TRIM", "1") == "1"   # cut start/end silence like the run 3/4 training data
TRIM_DB    = 40                                        # same top_db as notebook 10

SR         = 16000    # sample rate
LENGTH     = 32000    # one window = 2 s
STEP       = 16000    # a new window every 1 s (windows overlap by 1 s)
N_FFT      = 1024
HOP        = 256
N_MELS     = 128      # spectrogram = 128 mel bands x 126 time frames
THRESHOLD  = 0.58     # score above this = "likely AI-cloned"
                      # run 4, from calibrate.py: highest value with <= 5% fakes missed on FoR val and
                      # ASVspoof dev, clean and phone copies (run 2 used 0.5)
TOP_K      = 3        # verdict = mean of the 3 highest window scores
SILENCE_DB = -50      # windows quieter than this are skipped (no speech)
DROPOUT    = 0.3      # only used if the model has to be rebuilt
TEMPERATURE = 1.76    # score = sigmoid(logit / T); T > 1 makes scores less over-confident.
                      # run 4, fitted on validation by calibrate.py (log-loss 0.161 -> 0.139; run 2 was 1.55).
                      # Does not change EER or which side of 0.5 a window falls on.
# clip verdict: "attention" = learned attention layer over the windows (notebook 15, attn_pool.keras),
# "top3" = old rule (mean of the 3 highest window scores). Switch with the env var VOX_AGG.
AGGREGATOR    = os.environ.get("VOX_AGG", "attention")
ATTN_FILE     = os.path.join(HERE, "models", "attn_pool.keras")
ATTN_SETTINGS = os.path.join(HERE, "models", "attn_pool_settings.json")


# ---------------------------------------------------------------------------
# 1. Load the trained model
# ---------------------------------------------------------------------------
model = None

def load_model():
    # load the saved model once; Keras and KerasHub are imported here, not at the top
    global model
    if model is not None:
        return model
    import keras
    import keras_hub   # registers the ResNet18 backbone class so the file can be read

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

    try:
        # the .keras file saved during training contains the whole model (no download needed)
        model = keras.saving.load_model(MODEL_FILE, compile=False)
    except Exception:
        # fallback: rebuild the same architecture and load only the weights
        backbone = keras_hub.models.ResNetBackbone.from_preset(
            "resnet_18_imagenet", image_shape=(128, 126, 3), load_weights=False)
        inputs  = keras.Input(shape=(128, 126, 3))
        x       = backbone(inputs, training=False)
        x       = keras.layers.GlobalAveragePooling2D()(x)
        x       = keras.layers.Dropout(DROPOUT)(x)
        outputs = keras.layers.Dense(1, activation="sigmoid")(x)
        model   = keras.Model(inputs, outputs)
        model.load_weights(MODEL_FILE)
    return model


# ---------------------------------------------------------------------------
# 2. Audio -> 2 s windows -> spectrograms (same steps as in training)
# ---------------------------------------------------------------------------
def read_with_ffmpeg(path):
    # only for formats soundfile cannot read (for example M4A)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("This file type needs ffmpeg. Please upload WAV, MP3, OGG or OPUS instead.")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path,
                    "-ar", str(SR), "-ac", "1", tmp], check=True)
    audio, sr = sf.read(tmp, dtype="float32")
    os.remove(tmp)
    return audio, sr

def load_audio(path):
    # any supported file -> mono, 16 kHz
    if not os.path.exists(path):
        raise FileNotFoundError("file not found")
    try:
        audio, sr = sf.read(path, dtype="float32")
    except Exception:
        audio, sr = read_with_ffmpeg(path)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)                       # stereo -> mono
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    if TRIM_EDGES and len(audio) > 0:
        trimmed, _ = librosa.effects.trim(audio, top_db=TRIM_DB)
        if len(trimmed) > 0:
            audio = trimmed
    return audio

def cut_windows(audio):
    # 2 s windows every 1 s; a file shorter than 2 s is looped like in run 3 training (run 2: padded with silence)
    if len(audio) < LENGTH:
        if TRIM_EDGES:
            audio = np.tile(audio, int(np.ceil(LENGTH / len(audio))))[:LENGTH]
        else:
            audio = np.pad(audio, (0, LENGTH - len(audio)))
    starts = list(range(0, len(audio) - LENGTH + 1, STEP))
    if starts[-1] != len(audio) - LENGTH:
        starts.append(len(audio) - LENGTH)               # cover the end of the file
    return [(s / SR, audio[s:s + LENGTH]) for s in starts]

def loudness_db(window):
    return 20 * np.log10(np.sqrt(np.mean(window ** 2)) + 1e-10)

def make_logmel(window):
    mel = librosa.feature.melspectrogram(y=window, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(mel).astype("float16").astype("float32")   # stored as float16 in training

def to_model_input(spec):
    spec = (spec - spec.mean()) / (spec.std() + 1e-6)    # per-clip normalisation
    return np.repeat(spec[:, :, None], 3, axis=2)        # 128 x 126 x 3


# ---------------------------------------------------------------------------
# 3. Grad-CAM: where in the spectrogram did the model look?
# ---------------------------------------------------------------------------
parts = None

def get_parts():
    # build once: a model that returns layer3 and layer4 outputs, plus the pooling layer and the
    # weights of the final Dense layer (used to compute the logit = score before the sigmoid)
    global parts
    if parts is None:
        import keras
        m = load_model()
        backbone = next(l for l in m.layers if "backbone" in l.name)
        pool = next(l for l in m.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
        dense = next(l for l in m.layers if isinstance(l, keras.layers.Dense))
        # layer3 = "P4" in KerasHub (8 x 8 map, finer than layer4's 4 x 4)
        if "P4" in getattr(backbone, "pyramid_outputs", {}):
            features = keras.Model(backbone.inputs, [backbone.pyramid_outputs["P4"], backbone.output])
        else:
            features = keras.Model(backbone.inputs, [backbone.output, backbone.output])
        parts = (features, pool, dense)
    return parts

attention = None

def load_attention():
    # attention layer + its temperature and threshold (both chosen on validation in notebook 15)
    global attention
    if attention is None:
        import json
        import keras
        import attention_pool    # registers the custom layer so the file can be read
        settings = json.load(open(ATTN_SETTINGS))
        attention = (keras.saving.load_model(ATTN_FILE, compile=False),
                     settings["temperature"], settings["threshold"])
    return attention

def use_attention():
    return AGGREGATOR == "attention" and os.path.exists(ATTN_FILE) and os.path.exists(ATTN_SETTINGS)

def window_outputs(batch):
    # run 4 on all windows: 512-number embedding and logit per window
    import tensorflow as tf
    features, pool, dense = get_parts()
    _, layer4 = features(tf.convert_to_tensor(batch), training=False)
    emb = pool(layer4)
    logits = (tf.matmul(emb, dense.kernel) + dense.bias)[:, 0]            # dropout is off here
    return emb.numpy(), logits.numpy()

def clip_verdict(emb, logits):
    # one score for the whole file, its threshold, and (attention only) the weight of each window
    scores = 1 / (1 + np.exp(-logits.astype("float64") / TEMPERATURE))
    if use_attention():
        model_a, t_a, th_a = load_attention()
        z, w = model_a.predict((emb[None].astype("float32"), np.ones((1, len(emb)), "float32")), verbose=0)
        return float(1 / (1 + np.exp(-float(z[0, 0]) / t_a))), th_a, w[0], scores
    return float(np.sort(scores)[-TOP_K:].mean()), THRESHOLD, None, scores

def gradcam(batch, explain_fake):
    # Grad-CAM per window on layer3. It uses the LOGIT (before the sigmoid): at a score of 1.00 the
    # sigmoid is flat, so its gradient is ~0 and the heatmap would be empty.
    # explain the verdict: evidence for "fake" if the file looks fake, else evidence for "real"
    import tensorflow as tf
    features, pool, dense = get_parts()
    x = tf.convert_to_tensor(batch)
    sign = 1.0 if explain_fake else -1.0
    with tf.GradientTape() as tape:
        layer3, layer4 = features(x, training=False)
        tape.watch(layer3)
        logits = (tf.matmul(pool(layer4), dense.kernel) + dense.bias)[:, 0]
        target = tf.reduce_sum(sign * logits)            # windows are independent, so one sum is enough
    grads = tape.gradient(target, layer3).numpy()        # N x 8 x 8 x 256
    maps = layer3.numpy()
    weights = grads.mean(axis=(1, 2), keepdims=True)     # importance of each feature map, per window
    cams = np.maximum((maps * weights).sum(axis=3), 0)   # N x 8 x 8, keep positive evidence
    return tf.image.resize(cams[..., None], (128, 126), method="bilinear").numpy()[..., 0]


# ---------------------------------------------------------------------------
# 4. Score a file and build the outputs for the page
# ---------------------------------------------------------------------------
def check_file(path):
    audio = load_audio(path)
    duration = len(audio) / SR
    windows = cut_windows(audio)
    speech = [(t, w) for t, w in windows if loudness_db(w) > SILENCE_DB]
    if not speech:
        return None, duration

    batch = np.stack([to_model_input(make_logmel(w)) for _, w in speech])
    emb, logits = window_outputs(batch)
    final, threshold, attn_weights, scores = clip_verdict(emb, logits)
    explain_fake = final > threshold
    cams = gradcam(batch, explain_fake)

    padded = audio if len(audio) >= LENGTH else np.pad(audio, (0, LENGTH - len(audio)))
    return {
        "score": final,
        "threshold": threshold,
        "rule": "attention" if attn_weights is not None else "top3",
        "attn_weights": attn_weights,
        "verdict": "likely AI-cloned" if explain_fake else "likely real",
        "times": [t for t, _ in speech],
        "scores": scores,
        "cams": cams,
        "explain_fake": explain_fake,
        "full_spec": make_logmel(padded),                # spectrogram of the whole file, for display
        "length_s": len(padded) / SR,
        "skipped": len(windows) - len(speech),
        "short": len(audio) < LENGTH,
    }, duration

def whole_clip_heatmap(result):
    # join the per-window heatmaps into one map over the whole file
    # - each window's map is scaled to 0-1 first, so one window cannot hide all others
    # - each window fades in and out (Hann taper), so overlapping windows blend without hard edges
    n_frames = result["full_spec"].shape[1]
    heat = np.zeros((N_MELS, n_frames))
    weight = np.zeros(n_frames)
    taper = np.hanning(result["cams"].shape[2] + 2)[1:-1]   # 126 weights, small at both ends
    for t, cam in zip(result["times"], result["cams"]):
        if cam.max() > 0:
            cam = cam / cam.max()
        start = int(round(t * SR / HOP))                 # first spectrogram frame of this window
        end = min(start + cam.shape[1], n_frames)
        heat[:, start:end] += cam[:, :end - start] * taper[:end - start]
        weight[start:end] += taper[:end - start]
    heat[:, weight > 0] /= weight[weight > 0]
    return heat / heat.max() if heat.max() > 0 else heat

def plot_heatmap(result):
    heat = whole_clip_heatmap(result)
    what = "AI-cloned" if result["explain_fake"] else "real"
    extent = [0, result["length_s"], 0, N_MELS]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.imshow(result["full_spec"], origin="lower", aspect="auto", cmap="gray", extent=extent)
    if heat.max() > 0:
        ax.imshow(heat, origin="lower", aspect="auto", cmap="jet", alpha=0.45, extent=extent, vmin=0, vmax=1)
        ax.set_title(f"Where the model found evidence for '{what}' (whole file)")
    else:
        ax.set_title(f"No clear evidence for '{what}' found")
    ax.set_xlim(0, result["length_s"])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mel band (low to high pitch)")
    plt.tight_layout()
    return fig

def plot_windows(result):
    # one point per 2 s window, drawn at the window's centre, on the same time axis as the heatmap
    centres = [t + LENGTH / SR / 2 for t in result["times"]]
    colors = ["tab:red" if s > THRESHOLD else "tab:green" for s in result["scores"]]
    fig, ax = plt.subplots(figsize=(10, 2.5))
    ax.plot(centres, result["scores"], color="lightgrey", zorder=1)
    ax.scatter(centres, result["scores"], c=colors, s=50, zorder=2)
    ax.axhline(THRESHOLD, color="grey", linestyle="--")
    ax.set_xlim(0, result["length_s"])
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("time (s)  -  each point = one 2 s window, drawn at its centre")
    ax.set_ylabel("AI-cloned score")
    ax.set_title("Score per window (red = above threshold)")
    plt.tight_layout()
    return fig

def plot_attention(result):
    # how much each window counted in the verdict (attention weights add up to 100%)
    w = result["attn_weights"]
    if w is None:
        return None
    centres = [t + LENGTH / SR / 2 for t in result["times"]]
    fig, ax = plt.subplots(figsize=(10, 2.3))
    ax.bar(centres, 100 * w, width=0.8, color="tab:purple", alpha=0.8)
    ax.axhline(100 / len(w), color="grey", linestyle="--", linewidth=1)   # equal share for reference
    ax.set_xlim(0, result["length_s"])
    ax.set_ylim(0, max(100 * w.max() * 1.15, 1))
    ax.set_xlabel("time (s)  -  each bar = one 2 s window, drawn at its centre")
    ax.set_ylabel("share of verdict (%)")
    ax.set_title("Which windows decided the verdict (attention weight; dashed = equal share)")
    plt.tight_layout()
    return fig

def analyse(path):
    if path is None:
        return "Please upload an audio file.", None, None, None, None
    try:
        result, duration = check_file(path)
    except Exception as e:
        return f"Could not read this file: {e}", None, None, None, None

    name = os.path.basename(path)
    if result is None:
        return f"**{name}** ({duration:.1f} s)\n\nNo speech found in this file.", None, None, None, None

    notes = []
    if result["short"]:
        notes.append("The speech is shorter than 2 s and was " + ("repeated" if TRIM_EDGES else "padded with silence") + " to fill one window, so the result is less reliable.")
    if result["skipped"]:
        notes.append(f"{result['skipped']} silent window(s) were skipped.")
    n = len(result["scores"])
    k = min(TOP_K, n)
    if result["rule"] == "attention":
        how = "attention layer over all windows"
        if n > 1:
            top = int(np.argmax(result["attn_weights"]))
            t0 = result["times"][top]
            notes.append(f"The window at {t0:.0f}-{t0 + LENGTH / SR:.0f} s counted most "
                         f"({100 * result['attn_weights'][top]:.0f}% of the verdict).")
    else:
        how = "mean of the " + str(k) + " most suspicious windows" if k > 1 else "one window"
    text = (f"**{name}** ({duration:.1f} s, {n} window{'s' if n > 1 else ''} scored)\n\n"
            f"## Verdict: {result['verdict']}\n\n"
            f"Score {result['score']:.2f} ({how}; above {result['threshold']} = AI-cloned)\n\n" + " ".join(notes))
    bar = {"AI-cloned": result["score"], "Real": 1 - result["score"]}
    return text, bar, plot_heatmap(result), plot_windows(result), plot_attention(result)


# ---------------------------------------------------------------------------
# 5. The web page
# ---------------------------------------------------------------------------
FOOTER = ("This result is an estimate, not proof. The model was trained on English speech from the FoR and "
          "ASVspoof 2019 datasets and may be wrong on other languages, new cloning tools or noisy recordings. "
          "The score is the model's confidence, not an exact probability: the model can be confidently wrong. "
          "The heatmap shows where the model looked, not where the fake is. "
          "In tests on real-world deepfakes (In-the-Wild) most fakes were missed, so a 'likely real' verdict is weak evidence.")

def build_app():
    with gr.Blocks(title="VoxShield") as app:
        gr.Markdown("# VoxShield\nUpload a voice note to check whether it is likely real or AI-cloned.")
        with gr.Row():
            with gr.Column(scale=1):
                audio_in = gr.Audio(type="filepath", label="Voice note (WAV, MP3, OGG, OPUS)")
                button = gr.Button("Check", variant="primary")
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                prob = gr.Label(label="Model score (confidence, not an exact probability)", num_top_classes=2)
        heatmap = gr.Plot(label="Grad-CAM heatmap")
        windows = gr.Plot(label="Score per window")
        weights = gr.Plot(label="Attention weight per window")
        gr.Markdown(f"*{FOOTER}*")
        button.click(analyse, inputs=audio_in, outputs=[verdict, prob, heatmap, windows, weights])
    return app


if __name__ == "__main__":
    load_model()                                         # load once at start, so the first check is fast
    if use_attention():
        load_attention()
    build_app().launch()
