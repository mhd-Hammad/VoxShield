"""Content-match proxy without transcripts: MFCC-DTW distance between a fake clip and
(a) the real clip with the same speaker + utterance id, vs (b) a real clip of the same
speaker with a different id. If the same id means the same sentence, (a) < (b).
Writes results/text_match_dtw.csv."""
import os
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
from multiprocessing import Pool

OUT = os.path.dirname(os.path.abspath(__file__))
R = "/projects/sandbox/experiments/data/audit/csalt/"
SEED = 0
N = 150


def mfcc(p):
    y, sr = sf.read(R + p, dtype="float32")
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    y, _ = librosa.effects.trim(y, top_db=40)
    m = librosa.feature.mfcc(y=y, sr=16000, n_mfcc=20, hop_length=160)[1:]
    return (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-8)


def dtw_cost(a, b):
    D, wp = librosa.sequence.dtw(X=a, Y=b, metric="euclidean")
    return D[-1, -1] / len(wp)


def job(args):
    fake, same, diff = args
    f = mfcc(fake)
    return dtw_cost(f, mfcc(same)), dtw_cost(f, mfcc(diff))


if __name__ == "__main__":
    cs = pd.read_csv(os.path.join(OUT, "features_csalt.csv"))
    rng = np.random.default_rng(SEED)
    rows = []
    for fake_cls in ["vits", "tacotron"]:
        for part in ["Part2", "Part1"]:
            real = cs[(cs.cls == "real") & (cs.part == part)].set_index(["speaker", "utt_id"]).path
            fk = cs[cs.cls == fake_cls]
            fk = fk[[(s, u) in real.index for s, u in zip(fk.speaker, fk.utt_id)]]
            fk = fk.sample(min(N, len(fk)), random_state=SEED)
            jobs = []
            for _, r in fk.iterrows():
                others = real.loc[r.speaker]
                others = others[others.index != r.utt_id]
                jobs.append((r.path, real.loc[(r.speaker, r.utt_id)],
                             others.iloc[rng.integers(len(others))]))
            with Pool(8) as p:
                res = np.array(p.map(job, jobs))
            rows.append(dict(fake=fake_cls, real_part=part, n=len(res),
                             same_id_cost=res[:, 0].mean(), diff_id_cost=res[:, 1].mean(),
                             share_same_lower=float(np.mean(res[:, 0] < res[:, 1]))))
            print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "results", "text_match_dtw.csv"), index=False)
