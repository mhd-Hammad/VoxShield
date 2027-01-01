"""Sample MSS Urdu (Kaggle mssdataset/mss-urdu) without downloading the full 41.7 GB zip.

Kaggle's public download endpoint redirects anonymously to a signed GCS URL that supports
HTTP range requests, so zipfile can read the central directory and selected members.
Step 1 (`list`): write the member list + protocol files. Step 2 (`fetch`): extract a
stratified random sample (seed 0) to experiments/data/audit/mss/.
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import requests

OUT = os.path.dirname(os.path.abspath(__file__))
DST = "/projects/sandbox/experiments/data/audit/mss"
API = "https://www.kaggle.com/api/v1/datasets/download/mssdataset/mss-urdu"
SEED = 0


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.s = url, 0, requests.Session()
        self.size = int(self.s.head(url).headers["content-length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
        r.raise_for_status()
        self.pos += len(r.content)
        return r.content

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_zip():
    url = requests.get(API, allow_redirects=False, timeout=60).headers["location"]
    f = io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 20)
    return zipfile.ZipFile(f)


if __name__ == "__main__":
    os.makedirs(DST, exist_ok=True)
    z = open_zip()
    infos = z.infolist()
    names = pd.DataFrame([(i.filename, i.file_size, i.compress_size) for i in infos],
                         columns=["name", "size", "csize"])
    names.to_csv(os.path.join(DST, "zip_members.csv"), index=False)
    print(len(names), names.name.head(20).tolist())
    # protocol / metadata files are small; extract all non-audio members
    for i in infos:
        if not i.filename.lower().endswith((".wav", ".flac", ".mp3")) and not i.is_dir() \
                and i.file_size < 50_000_000:
            z.extract(i, DST)
    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        sample = pd.read_csv(os.path.join(OUT, "results", "mss_sample_list.csv"))
        for k, n in enumerate(sample.name):
            if not os.path.exists(os.path.join(DST, n)):
                z.extract(n, DST)
            if k % 200 == 0:
                print(k, flush=True)


def build_sample(per_cell=600):
    """Label from filename: spoof files contain '_vc_'; system from the protocol.
    Bona fide speaker ids cannot be joined reliably (see report), so bona fide is sampled
    by filename only. Train and Eval splits, `per_cell` bona fide + `per_cell` spoof each
    (spoof split equally over the 5 VC systems)."""
    z = pd.read_csv(os.path.join(DST, "zip_members.csv"))
    z = z[z.name.str.endswith(".flac")].copy()
    z["split"] = z.name.str.split("/").str[1]
    z["utt"] = z.name.str.rsplit("/", n=1).str[1].str[:-5]
    z["lab"] = np.where(z.utt.str.contains("_vc_"), "spoof", "bonafide")
    rows = []
    for split, proto in [("Training", "Train"), ("Evaluation", "Eval")]:
        p = pd.read_csv(os.path.join(DST, "ULA", "Protocols", f"{proto}.txt"), sep=r"\s+",
                        header=None, names=["spk", "utt", "sys", "lab"])
        sysmap = p[p.lab == "spoof"].drop_duplicates("utt").set_index("utt").sys
        zz = z[z.split == split]
        b = zz[zz.lab == "bonafide"].sample(per_cell, random_state=SEED).assign(sys="bonafide")
        s = zz[zz.lab == "spoof"].copy()
        s["sys"] = s.utt.map(sysmap)
        s = s.dropna(subset=["sys"]).groupby("sys").sample(per_cell // 5, random_state=SEED)
        rows += [b, s]
    out = pd.concat(rows)
    out["tgt_spk"] = out.utt.str.extract(r"_vc_(id\d+)")[0]
    out["src_spk"] = out.utt.str.extract(r"^(id\d+)_")[0]
    out.to_csv(os.path.join(OUT, "results", "mss_sample_list.csv"), index=False)
    return out


def fetch_parallel(nthreads=8):
    from concurrent.futures import ThreadPoolExecutor
    sample = pd.read_csv(os.path.join(OUT, "results", "mss_sample_list.csv"))
    todo = [n for n in sample.name if not os.path.exists(os.path.join(DST, n))]
    chunks = [todo[i::nthreads] for i in range(nthreads)]

    def work(names):
        z = open_zip()
        for n in names:
            z.extract(n, DST)
        return len(names)

    with ThreadPoolExecutor(nthreads) as ex:
        print(sum(ex.map(work, chunks)), "fetched")
