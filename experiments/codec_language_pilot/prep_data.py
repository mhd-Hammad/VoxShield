# Build the pilot subsets (anonymous downloads only) and write manifest.csv
#  - Urdu: CSALT/deepfake_detection_dataset_urdu (HF, CC BY-NC 4.0), per-file download
#  - English: mueller91/In-The-Wild (HF, CC BY-NC 4.0). The 8 GB zip is read with HTTP range
#    requests, so only meta.csv and the sampled clips are downloaded.
import io, os, sys, zipfile, random, collections
import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download

SEED = 42
N_PER_CLASS = 400            # per language: 400 real + 400 fake
DATA = "/projects/sandbox/experiments/data"
OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(DATA, exist_ok=True)


def round_robin(groups, n, rng):
    # take n items spread as evenly as possible over groups (dict: group -> list)
    pools = {g: rng.sample(v, len(v)) for g, v in groups.items()}
    keys = sorted(pools)
    picked = []
    while len(picked) < n and any(pools.values()):
        for g in keys:
            if pools[g] and len(picked) < n:
                picked.append((g, pools[g].pop()))
    return picked


def urdu(rng):
    repo = "CSALT/deepfake_detection_dataset_urdu"
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset", token=False) if f.endswith(".wav")]
    by = collections.defaultdict(list)
    for f in files:
        top, spk = f.split("/")[:2]
        by[(top, spk)].append(f)
    rows = []
    real = round_robin({s: v for (t, s), v in by.items() if t == "Bonafide"}, N_PER_CLASS, rng)
    rows += [dict(path=f, speaker=s, label="real", system="bonafide") for s, f in real]
    for top, sysname in [("Spoofed_TTS", "VITS"), ("Spoofed_Tacotron", "Tacotron")]:
        fk = round_robin({s: v for (t, s), v in by.items() if t == top}, N_PER_CLASS // 2, rng)
        rows += [dict(path=f, speaker=s, label="fake", system=sysname) for s, f in fk]
    out = []
    for r in rows:
        local = hf_hub_download(repo, r["path"], repo_type="dataset", local_dir=f"{DATA}/urdu", token=False)
        out.append(dict(lang="ur", clip_id="ur/" + r["path"], wav=local, speaker=r["speaker"],
                        label=r["label"], system=r["system"]))
    return out


class HTTPRangeFile(io.RawIOBase):
    # minimal seekable read-only file over HTTP range requests (for zipfile)
    def __init__(self, url):
        self.s = requests.Session()
        r = self.s.head(url, allow_redirects=True)
        self.url, self.size, self.pos = r.url, int(r.headers["Content-Length"]), 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        for _ in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                r.raise_for_status(); break
            except Exception as e:
                print("retry", e, file=sys.stderr)
        self.pos += len(r.content)
        return r.content
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def english(rng):
    url = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"
    z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 20))
    names = z.namelist()
    meta_name = [n for n in names if n.endswith("meta.csv")][0]
    prefix = meta_name[: -len("meta.csv")]
    meta = pd.read_csv(io.BytesIO(z.read(meta_name)))
    meta.to_csv(f"{OUT}/results/itw_meta_full.csv", index=False)
    rows = []
    for lab, name in [("bona-fide", "real"), ("spoof", "fake")]:
        sub = meta[meta.label == lab]
        groups = {s: list(g.file) for s, g in sub.groupby("speaker")}
        for spk, f in round_robin(groups, N_PER_CLASS, rng):
            rows.append(dict(file=f, speaker=spk, label=name))
    out = []
    os.makedirs(f"{DATA}/itw", exist_ok=True)
    for i, r in enumerate(rows):
        local = f"{DATA}/itw/{r['file']}"
        if not os.path.exists(local):
            with open(local, "wb") as fh:
                fh.write(z.read(prefix + r["file"]))
        out.append(dict(lang="en", clip_id="en/" + r["file"], wav=local, speaker=r["speaker"],
                        label=r["label"], system="itw_" + r["label"]))
        if i % 100 == 0: print("itw", i, flush=True)
    return out


if __name__ == "__main__":
    os.makedirs(f"{OUT}/results", exist_ok=True)
    rows = urdu(random.Random(SEED)) + english(random.Random(SEED))
    m = pd.DataFrame(rows)
    m.to_csv(f"{OUT}/results/manifest.csv", index=False)
    print(m.groupby(["lang", "label", "system"]).size())
    print(m.groupby(["lang", "label"]).speaker.nunique())
