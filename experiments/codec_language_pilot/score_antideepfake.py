# Score all clips x conditions with nii-yamagishilab/mms-300m-anti-deepfake (AntiDeepfake, arXiv:2506.21090)
# The released checkpoint is a fairseq Wav2Vec2 + AdaptiveAvgPool1d + Linear(1024, 2), logits = [fake, real].
# fairseq does not install on Python 3.12, so the weights are remapped onto transformers' Wav2Vec2Model
# (stable-layer-norm variant = fairseq layer_norm_first + extractor_mode layer_norm). Unused pre-training
# parts (quantizer, project_q, final_proj, mask_emb) are dropped. All other keys must map exactly.
# Preprocessing as in the model card: 16 kHz mono, layer_norm over the whole waveform, no trimming.
# Deviation: utterances are cut to the first MAX_SEC seconds to bound CPU time (documented).
# Output score = logit_fake - logit_real (higher = more likely fake), also stores p_fake.
import argparse, os, sys, time
import numpy as np, pandas as pd, soundfile as sf, torch
from safetensors.torch import load_file
from transformers import Wav2Vec2Config, Wav2Vec2Model

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_conditions import CONDITIONS, out_path

MDIR = os.path.join(HERE, "models", "mms-300m-anti-deepfake")
MAX_SEC = 10.0
torch.set_num_threads(int(os.environ.get("THREADS", "8")))


def remap(sd):
    new, head = {}, {}
    drop = ("quantizer.", "project_q.", "final_proj.", "mask_emb")
    for k, v in sd.items():
        if k.startswith("proj_fc."):
            head[k[len("proj_fc."):]] = v; continue
        k = k[len("m_ssl.model."):]
        if k.startswith(drop):
            continue
        k = (k.replace("feature_extractor.conv_layers.", "FE.")
              .replace("encoder.pos_conv.0.weight_g", "encoder.pos_conv_embed.conv.parametrizations.weight.original0")
              .replace("encoder.pos_conv.0.weight_v", "encoder.pos_conv_embed.conv.parametrizations.weight.original1")
              .replace("encoder.pos_conv.0.bias", "encoder.pos_conv_embed.conv.bias")
              .replace(".self_attn_layer_norm.", ".layer_norm.")
              .replace(".self_attn.", ".attention.")
              .replace(".fc1.", ".feed_forward.intermediate_dense.")
              .replace(".fc2.", ".feed_forward.output_dense."))
        if k.startswith("FE."):
            i, rest = k[3:].split(".", 1)
            rest = {"0.weight": "conv.weight", "0.bias": "conv.bias",
                    "2.1.weight": "layer_norm.weight", "2.1.bias": "layer_norm.bias"}[rest]
            k = f"feature_extractor.conv_layers.{i}.{rest}"
        elif k.startswith("layer_norm."):
            k = "feature_projection." + k
        elif k.startswith("post_extract_proj."):
            k = k.replace("post_extract_proj.", "feature_projection.projection.")
        new[k] = v
    return new, head


class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        cfg = Wav2Vec2Config.from_pretrained(MDIR)
        for k in ["hidden_dropout", "attention_dropout", "activation_dropout", "feat_proj_dropout", "layerdrop"]:
            setattr(cfg, k, 0.0)
        cfg.apply_spec_augment = False
        self.ssl = Wav2Vec2Model(cfg)
        sd, head = remap(load_file(os.path.join(MDIR, "model.safetensors")))
        missing, unexpected = self.ssl.load_state_dict(sd, strict=False)
        missing = [k for k in missing if "masked_spec_embed" not in k]
        assert not missing and not unexpected, (missing, unexpected)
        self.fc = torch.nn.Linear(1024, 2)
        self.fc.load_state_dict(head)
        self.eval()

    @torch.no_grad()
    def forward(self, wav):                      # wav: [1, T] float
        wav = torch.nn.functional.layer_norm(wav, wav.shape[-1:])
        h = self.ssl(wav).last_hidden_state      # [1, T', 1024] (after final encoder layer norm)
        return self.fc(h.mean(dim=1))            # [1, 2] = [fake, real]


def load(path):
    x, sr = sf.read(path, dtype="float32")
    assert sr == 16000
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x[: int(MAX_SEC * 16000)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: score only clips with index %% n == i")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "scores_antideepfake.csv"))
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    m = pd.read_csv(os.path.join(HERE, "results", "manifest.csv"))
    m = m.iloc[si::sn] if a.limit is None else m.head(a.limit)
    out = a.out if sn == 1 else a.out.replace(".csv", f".shard{si}.csv")
    done = set()
    if os.path.exists(out):
        d = pd.read_csv(out); done = set(zip(d.condition, d.clip_id))
    det = Detector()
    for cond in a.conditions.split(","):
        todo = m[[(cond, c) not in done for c in m.clip_id]]
        t0 = time.time()
        for i in range(0, len(todo), 25):
            ch = todo.iloc[i:i + 25]
            lg = [det(torch.from_numpy(load(out_path(cond, c)))[None]).numpy()[0] for c in ch.clip_id]
            lg = np.array(lg)
            df = pd.DataFrame(dict(detector="antideepfake_mms300m", condition=cond, clip_id=ch.clip_id.values,
                                   lang=ch.lang.values, label=ch.label.values, speaker=ch.speaker.values,
                                   system=ch.system.values, logit_fake=lg[:, 0], logit_real=lg[:, 1],
                                   score=lg[:, 0] - lg[:, 1], p_fake=1 / (1 + np.exp(lg[:, 1] - lg[:, 0]))))
            df.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        if len(todo):
            print(cond, len(todo), "clips", round(time.time() - t0, 1), "s", flush=True)
