# RESUME: research state and how to continue

Last updated: 31 Dec 2026. Read this file first in any new session.
Nothing in this work has been committed or pushed (user's instruction: **do not push**).

---

## 1. Where the research stands (one paragraph)

- **Topic:** audio deepfake detection for Urdu (and other Pakistani languages) under real transmission channels.
- **Current gap (PARTIAL, narrowed):** Urdu detection has been tested on clean audio and under noise, pitch, tempo and adversarial attacks, but not after codecs and messaging channels (Opus voice notes, AMR-WB/SILK calls, packet loss), against a matched English control, on both real and fake speech.
- **New finding from our own audit:** the public Urdu datasets (CSALT, MSS) have strong shortcuts. Fake clips are peak-normalized to 0 dBFS, real clips peak around −11 dBFS, VITS fakes have about 0.6 s of padded trailing silence, and Tacotron fakes use a different sample rate. A classifier using only these file properties detects fakes almost perfectly on unseen speakers. This may become its own contribution, a dataset audit.
- **Main competitor group:** the MIMER project (University of Glasgow + UET Taxila, EPSRC EP/Y002288/1). It produced MSS, VeriVoice-V1 and the IBCAST 2026 papers.

## 2. Document index (all in `docs/research/`)

| File | What it is | Status |
|---|---|---|
| `01-landscape-sweep.md` | 73 verified papers grouped by sub-theme, competitions, negative space | Done |
| `02-gap-validation.md` | Skeptical validation rounds 1 and 2 (MSS, MIMER, citing papers) | Done |
| `03-research-levels.md` | The nine levels (motivation → methodology), RQ1–RQ4, hypotheses H1–H3 | Done; needs update with round-3 and audit findings |
| `04-mindmap.md` + `mindmap.html` | Mind map, 35 references, 3–5 papers per node | Done; needs the new Urdu papers from rounds 2–3 |
| `05-lit-review-round3.md` | Full-text codec-paper language check, WhatsApp/AMR parameters, Pakistani-language resources, access audit | Done (written by a sub-agent) |
| `06-pilot-codec-language.md` | Codec × language pilot report (original + normalized) | Done |
| `07-urdu-shortcut-audit.md` | Shortcut audit of CSALT, IndicSynth (sample) and MSS (sample) | Done (written by a sub-agent) |
| `08-shortcut-audit-novelty.md` | Novelty check of the shortcut audit (no prior Urdu audit found) | Done |
| `09-shortcut-training-test.md` | Training test: shortcut-trained detectors collapse (3.5% → 31.4% EER) and injection flips real → fake | Done |
| `RESUME.md` | This file | — |

Also in the repo (uncommitted): `docs/related_work.md` (early shortcut review) and `target.md` (Interspeech 2027 deadline 9 Feb 2027, Speech Anti-Spoofing Arena).

## 3. Code and results saved inside the repo

`experiments/` in the VoxShield repo holds a copy of all code and small results. Large data, models and the venv are **not** copied.

```
experiments/
  requirements-experiments.txt     pip freeze of the experiment venv (Python 3.12)
  codec_language_pilot/
    prep_data.py                   builds the subsets + results/manifest.csv (seed 42, 400 real + 400 fake per language)
    fetch_from_manifest.py         re-downloads exactly the clips in manifest.csv (use this in a new sandbox)
    make_conditions.py             applies 8 channel conditions with static ffmpeg; output dir = $COND_DIR
    normalize.py                   shortcut-removed copy of clean audio (RMS −26 dBFS, peak ≤ −1 dBFS, edge-silence trim)
    score_voxshield.py             VoxShield v1.0 scores (top-3 and attention), resumable
    score_antideepfake.py          AntiDeepfake mms-300m scores, resumable, --shard and --conditions options
    analyze.py                     metrics + bootstrap CIs; VARIANT="" (original) or "_norm"
    run_rest.sh                    the chain used (do not run in the background; see section 6)
    results/                       manifest, all per-clip scores, metrics for the original run
    logs/
  urdu_shortcut_audit/             feature extraction, analysis, per-clip features, figures, results
  lit_scripts/                     small scripts used for the literature analysis
```

Live working copy (same files plus data, models, venv): `/projects/sandbox/experiments/`. **The scripts use hard-coded absolute paths under `/projects/sandbox/experiments/` and `/projects/sandbox/VoxShield`.**

## 4. Experiment progress log (chunks run so far)

### Codec × language pilot
- **Data:** 1,600 clips, seed 42.
  - Urdu (CSALT, 17 speakers): 400 real, 200 VITS, 200 Tacotron.
  - English (In-the-Wild, 54 speakers): 400 real, 400 fake.
- **Conditions:** clean, opus16, opus24, mp3_32, tel_g711, amrnb_12k2, amrwb_12k65, opus16_loss5, opus16_loss10.
- **Detectors:** VoxShield v1.0 (ResNet18, top-3 and attention), AntiDeepfake `nii-yamagishilab/mms-300m-anti-deepfake` (arXiv 2506.21090, CC BY-NC-SA 4.0).

| Step | Output | Status |
|---|---|---|
| 1. prep_data | `results/manifest.csv` (1,600 clips) | Done |
| 2. make_conditions (original audio) | `data/conditions/` (3.1 GB) | Done |
| 3. VoxShield on original | `results/scores_voxshield.csv` (14,400 rows) | Done |
| 4. AntiDeepfake on original | `scores_antideepfake.shard0.csv` + `.shard1.csv` (7,200 + 7,200 rows) | Done (finished in two 28-min foreground chunks) |
| 5. analyze original | `results/metrics.csv`, `deltas_vs_clean.csv`, `urdu_minus_english.csv`, `urdu_by_system.csv` | Done |
| 6. normalize | `data/conditions_norm/clean`, `results/normalize_log.csv` | Done |
| 7. make_conditions (normalized) | `data/conditions_norm/` (3.0 GB) | Done |
| 8. VoxShield on normalized | `results/scores_voxshield_norm.csv` (14,400 rows) | Done |
| 9. AntiDeepfake on normalized, **6 conditions only** (clean, opus16, mp3_32, tel_g711, amrwb_12k65, opus16_loss10) | `results/scores_antideepfake_norm.csv` | Done (9,600 rows) |
| 10. analyze normalized | `metrics_norm.csv` etc. | Done |
| 11. write `06-pilot-codec-language.md` | report | Done |

**Normalization check** (from `normalize_log.csv`, Urdu): peak-level AUC fell from 0.995 to 0.61 and loudness AUC from 0.935 to 0.57. Duration after trim gives AUC 0.55. The amount of silence trimmed still differs by class (AUC 0.81). That is a property of the original files, not of the normalized audio.

**Preliminary results, original audio (not shortcut-removed, do not cite yet)**

| Detector | Condition | EER en | EER ur | False alarms on real, en | False alarms on real, ur |
|---|---|---|---|---|---|
| AntiDeepfake | clean | 5.6 | 2.0 | 5.5 | 0.0 |
| AntiDeepfake | opus16 | 8.6 | 3.5 | 17.2 | 3.5 |
| AntiDeepfake | amrwb_12k65 | 10.4 | 6.2 | 31.2 | 7.5 |
| AntiDeepfake | opus16_loss10 | 11.3 | 6.8 | 23.8 | 4.2 |
| VoxShield (attention) | clean | 30.1 | 30.1 | 30.2 | 63.0 |
| VoxShield (attention) | mp3_32 | 32.0 | 36.6 | 55.8 | 88.2 |

The threshold is the EER threshold of clean English. All values are %; 95% bootstrap CIs are in `metrics.csv`.
- **For AntiDeepfake,** English degraded *more* than Urdu, so H1 isn't supported on original audio. But the Urdu score is likely inflated by the shortcuts, and the generators differ between the languages.
- **VoxShield** flags most real Urdu clips as fake.
- The normalized run (steps 9–10) is needed before drawing any conclusion.

### Urdu shortcut audit
Done. See `07-urdu-shortcut-audit.md`. Data in `/projects/sandbox/experiments/data/audit/` (4.6 GB).

## 5. How to resume in the SAME sandbox

```bash
cd /projects/sandbox/experiments/codec_language_pilot
PY=../venv/bin/python
export COND_DIR=/projects/sandbox/experiments/data/conditions_norm

# Step 9: finish AntiDeepfake on normalized audio. Resumable: rerun until the file has 9,601 lines.
# About 1.5 clips/s on 8 CPU threads; ~7,100 rows left = ~80 min, so about 3 chunks.
THREADS=8 timeout 1690 $PY score_antideepfake.py \
  --conditions clean,opus16,mp3_32,tel_g711,amrwb_12k65,opus16_loss10 \
  --out results/scores_antideepfake_norm.csv >> logs/score_antideepfake_norm.log 2>&1
wc -l results/scores_antideepfake_norm.csv

# Step 10: analysis of the normalized run (VoxShield has all 9 conditions; AntiDeepfake 6)
VARIANT=_norm $PY analyze.py > logs/analyze_norm.log 2>&1

# Afterwards: copy new results into the repo copy
cp results/*_norm*.csv results/metrics*.csv /projects/sandbox/VoxShield/experiments/codec_language_pilot/results/
```

Then write `docs/research/06-pilot-codec-language.md`. It should compare original vs normalized, per detector × language × condition, with the limitations listed in section 8.

## 6. Sandbox gotchas (learned the hard way)

- **Background jobs die.** Processes started with `nohup ... &` (even with `setsid`) are killed when the shell command returns. Run long jobs in the **foreground** with `timeout 1690` (under the 30-min tool limit). The scoring scripts append every 25 clips and skip finished clips, so just rerun the same command.
- **Sub-agents can be cancelled** if the user interrupts; their partial outputs stay on disk.
- **No system ffmpeg.** A static ffmpeg 7.0.2 (with libopus, libmp3lame, opencore AMR-NB, vo-amrwbenc) is at `codec_language_pilot/bin/ffmpeg-7.0.2-amd64-static/ffmpeg`.
- **YouTube blocks this sandbox** (no transcripts). The UK Parliament and McAfee pages return 403. Semantic Scholar rate-limits: sleep about 8 s between calls.
- **No GPU.** Everything here is inference only.

## 7. How to rebuild in a NEW sandbox

Only the VoxShield repo folder (with `docs/research/` and `experiments/`) carries over. Get it there first: copy it out by hand, or push it later when you decide to. Then:

```bash
# 0. Paths: the scripts expect these exact locations
mkdir -p /projects/sandbox/experiments
cp -r /projects/sandbox/VoxShield/experiments/codec_language_pilot /projects/sandbox/experiments/
cp -r /projects/sandbox/VoxShield/experiments/urdu_shortcut_audit  /projects/sandbox/experiments/
cd /projects/sandbox/experiments

# 1. Python 3.12 venv (CPU only)
python3.12 -m venv venv
venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
venv/bin/pip install -r /projects/sandbox/VoxShield/experiments/requirements-experiments.txt   # if a pin fails, install the main packages:
# venv/bin/pip install tensorflow-cpu keras keras-hub transformers safetensors librosa soundfile pandas scikit-learn huggingface_hub requests

# 2. Static ffmpeg
cd codec_language_pilot && mkdir -p bin && cd bin
curl -L -o ffmpeg.tar.xz https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz
tar xf ffmpeg.tar.xz
# make_conditions.py expects bin/ffmpeg-7.0.2-amd64-static/ffmpeg; if the version differs, edit FF in make_conditions.py
./ffmpeg-*/ffmpeg -hide_banner -encoders | grep -E "opus|mp3lame|amr"
cd ..

# 3. Models
mkdir -p models
curl -s https://api.github.com/repos/mhd-Hammad/VoxShield/releases | grep browser_download_url   # find voxshield-v1.0.keras
curl -L -o models/voxshield-v1.0.keras <URL_FROM_ABOVE>
../venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('nii-yamagishilab/mms-300m-anti-deepfake', local_dir='models/mms-300m-anti-deepfake')"

# 4. Data: exactly the same 1,600 clips (do NOT rerun prep_data.py, which would re-sample)
../venv/bin/python fetch_from_manifest.py          # ~500 MB

# 5. Smoke test, then everything else. Each command is resumable; use timeout chunks.
PY=../venv/bin/python
$PY make_conditions.py --limit 2                    # smoke test
$PY make_conditions.py                              # original conditions (~10 min)
export COND_DIR=/projects/sandbox/experiments/data/conditions_norm
$PY normalize.py && $PY make_conditions.py          # normalized conditions
unset COND_DIR
```

**What does NOT need re-running in a new sandbox.** These results are already saved in `experiments/codec_language_pilot/results/`:
- `scores_voxshield.csv`, `scores_antideepfake.shard0/1.csv`, `scores_voxshield_norm.csv`, `metrics.csv`
- The partial `scores_antideepfake_norm.csv`

The analysis can be rerun from these CSVs alone, without any audio. Only step 9 (finish the AntiDeepfake normalized scores) needs the audio and models, so steps 1–5 above are needed only for that, or for new experiments.

**Shortcut audit in a new sandbox.** Its results are saved. To rerun it, download CSALT (all files) into `/projects/sandbox/experiments/data/audit/csalt`, then run `features.py` and `analysis.py`. `mss_sample.py` reads a sample of MSS through Kaggle's anonymous signed URL.

## 8. Known limitations to carry into the report
- **The languages aren't matched.** Urdu fakes are VITS and Tacotron, English fakes are In-the-Wild's mixed generators, and English real speech is in-the-wild while Urdu real speech is read speech.
- **The channels are simulated.** Opus at 16/24 kbps approximates WhatsApp (bitrate not officially documented). There is no real WhatsApp round-trip yet.
- **Small sample:** 800 clips per language (400 real + 400 fake).
- **AntiDeepfake is limited.** Clips are cut to the first 10 s, and the normalized run covers 6 of 9 conditions.
- **CSALT shortcuts** inflate clean Urdu results; that's why the normalized run exists.

## 9. Next steps (in order)
0. Current direction: **dataset-audit paper on Urdu deepfake datasets** (files 07, 08, 09). Rerun: `cd /projects/sandbox/experiments/shortcut_training && ../venv/bin/python run.py features` (resumable, about 55 min in two chunks; needs the CSALT + MSS audio in data/audit) then `run.py eval` (about 5 min). Next additions: speaker-fold CV, one small CNN, MSS with its own train split.
1. ~~Pilot~~ done. Result: the strong detector degrades *less* on Urdu; the comparison is confounded by generators, so a generator-matched set (MSS en+ur, or XTTS v2 en+ur) is needed.
2. Update `03-research-levels.md` and the mind map with round-3 papers, the shortcut audit, and pilot results.
3. Decide the paper angle:
   - (a) Urdu × channel benchmark;
   - (b) a shortcut audit of Urdu deepfake datasets (strong, already measured);
   - (c) both, with the audit motivating the normalized protocol.
4. Optional: a real WhatsApp round-trip subset (needs a phone, done by hand), plus an English set with VITS/Tacotron fakes to match generators.

## 10. Access requests needed later (the user can't request now)

| Resource | What is needed |
|---|---|
| MLAAD (Hugging Face) | Free login + accept gate |
| MSS Urdu (Kaggle) | Free Kaggle login for the official download (a sample was read anonymously); license listed as "Unknown" |
| ADD-C (Kaggle) | Free Kaggle login |
| Common Voice Urdu / Punjabi etc. | Mozilla Data Collective account + terms |
| URFV dataset | Email the corresponding author (salman.jan@aou.org.bh); no public copy |
| DeepFakeX (Zenodo) | Request; creators review each request |
| KICS Punjabi Shahmukhi corpus | Likely a request |
| VeriVoice-V1 | IEEE DataPort subscription |
| MSS CBMI 2025 and IBCAST 2026 full texts | IEEE Xplore (library access) |
| MSS journal version (EAAI 2026) | Elsevier; the repository copy is embargoed until 3 Oct 2027 |
| UK Parliament written evidence DID0007 | Open it in a normal browser (403 from this sandbox) |
| ML-ITW dataset | Hugging Face returned 401; check the access terms |
