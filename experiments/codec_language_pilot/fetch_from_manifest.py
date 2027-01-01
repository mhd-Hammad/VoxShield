# Re-download exactly the clips listed in results/manifest.csv (no re-sampling), for a fresh sandbox.
# Usage: python fetch_from_manifest.py
# Urdu clips come from HF CSALT/deepfake_detection_dataset_urdu; English clips are read out of the
# In-the-Wild zip with HTTP range requests (only the listed files are downloaded).
import io, os, sys, zipfile
import pandas as pd
from huggingface_hub import hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from prep_data import HTTPRangeFile, DATA

m = pd.read_csv(os.path.join(HERE, "results", "manifest.csv"))
ur = m[m.lang == "ur"]
for i, r in enumerate(ur.itertuples()):
    if not os.path.exists(r.wav):
        hf_hub_download("CSALT/deepfake_detection_dataset_urdu", r.clip_id[len("ur/"):], repo_type="dataset",
                        local_dir=f"{DATA}/urdu", token=False)
    if i % 100 == 0: print("urdu", i, flush=True)

en = m[m.lang == "en"]
url = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"
z = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 20))
prefix = [n for n in z.namelist() if n.endswith("meta.csv")][0][: -len("meta.csv")]
os.makedirs(f"{DATA}/itw", exist_ok=True)
for i, r in enumerate(en.itertuples()):
    if not os.path.exists(r.wav):
        with open(r.wav, "wb") as fh:
            fh.write(z.read(prefix + r.clip_id[len("en/"):]))
    if i % 100 == 0: print("itw", i, flush=True)
missing = [w for w in m.wav if not os.path.exists(w)]
print("missing after fetch:", len(missing))
