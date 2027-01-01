# 07 — Dataset shortcut audit: public Urdu deepfake-audio datasets

**Question.** Do the public Urdu deepfake datasets contain superficial, label-correlated properties (shortcuts) like those found in FoR (MP3 history, digital silence, loudness, bandwidth) and ASVspoof (silence, duration)?

**Short answer.** Yes, and they are much stronger than in FoR. In CSALT (`CSALT/deepfake_detection_dataset_urdu`), every fake file is peak-normalised to full scale (0 dBFS) and real files are not. Peak level alone separates real from fake with AUC 0.995 [95% CI 0.992–0.997]. A 2-feature-family "detector" that never looks at speech content scores AUC 1.000 / EER 0.0% on held-out speakers. Several independent shortcuts are present in CSALT: peak level, loudness, padded trailing digital silence (VITS), and sample rate plus band-limiting (Tacotron). The MSS Urdu sample and the IndicSynth-vs-CSALT pairing show the same pattern. Reported Urdu detection results on these datasets should be treated as possibly shortcut-driven until they are re-tested on normalised audio.

All code, per-clip CSVs and figures are in `/projects/sandbox/experiments/urdu_shortcut_audit/` (outside this repo). Nothing in this repo was changed except for adding this file.

---

## 1. Data used

Random seed: **0** (sampling, bootstrap, CV folds). Bootstrap: 1,000 clip-level resamples and 300 speaker-cluster resamples for CSALT, 300–500 clip-level resamples for IndicSynth and MSS. All downloads were anonymous. Data is in `/projects/sandbox/experiments/data/audit/` (4.6 GB in total).

### 1.1 CSALT Urdu (all files audited)

Hugging Face `CSALT/deepfake_detection_dataset_urdu`, downloaded in full (6,794 WAV files, 1.9 GB). All files are mono WAV PCM_16.

| Class | Folder | n | Speakers | Sample rate | Total min | Mean dur (s) | Min–max (s) |
|---|---|---|---|---|---|---|---|
| real, Part 1 | `Bonafide/Speaker_XX/Part 1` | 1,599 | 16 | 16 kHz | 174.0 | 6.53 | 3.0–16.5 |
| real, Part 1 (Speaker_17 only) | `Bonafide/Speaker_17/Part 1` | 100 | 1 | **20 kHz** | 12.7 | 7.64 | 4.1–12.3 |
| real, Part 2 | `Bonafide/Speaker_XX/Part 2` | 1,699 | 17 | 16 kHz | 267.4 | 9.44 | 2.5–40.1 |
| VITS | `Spoofed_TTS/Speaker_XX` | 1,698 | 17 | 16 kHz | 281.2 | 9.93 | 3.1–25.2 |
| Tacotron | `Spoofed_Tacotron/Speaker_XX` | 1,698 | 17 | **20 kHz** | 223.9 | 7.91 | **0.4**–25.0 |

Notes on the release:
- The Hugging Face copy has about 100 files per speaker per part. The dataset README says 708 (Part 1) and 495 (Part 2 and the fakes) files per speaker, so the HF copy is a subset of about 20%. The README's duration table is labelled "mins", but those values cannot be minutes at this scale.
- There are no transcripts, and the file IDs are numbers (`10.wav` …). The speaker comes from the folder name. The text ID was inferred as described in §4.4.
- Tacotron has 27 clips shorter than 2 s (as short as 0.4 s) and 12 clips longer than 20 s. These look like failed generations (attention failures). No real or VITS clip is shorter than 2 s.
- A Kaggle mirror `faisal8822/urdu-deepfake-lums` (1.6 GB) also exists. It was not used.

### 1.2 IndicSynth Urdu (sample)

Hugging Face `vdivyasharma/IndicSynth`, config `Urdu`. The dataset is not gated and has 48 parquet shards (about 37 GB). I downloaded 2 shards (1.4 GB) and drew 1,000 random clips from each.

| Shard | Generator | n | Target speakers | Format |
|---|---|---|---|---|
| `train-00000-of-00048` | freevc24 (voice conversion) | 1,000 | 21 | 24 kHz WAV PCM_16 |
| `train-00030-of-00048` | xtts_v2 (TTS) | 1,000 | 3 | 24 kHz WAV **FLOAT32** |

IndicSynth contains synthetic speech only. It was compared with CSALT bona fide as a hypothetical cross-dataset pairing (§5).

### 1.3 MSS Urdu (sample, added because it turned out to be anonymously downloadable)

Kaggle `mssdataset/mss-urdu`. The public endpoint `https://www.kaggle.com/api/v1/datasets/download/mssdataset/mss-urdu` redirects to a signed Google Cloud Storage URL without any login. That URL serves one 41.7 GB zip and supports HTTP range requests. Downloading the whole zip would exceed the 15 GB budget. Instead, `mss_sample.py` reads the zip's central directory and extracts only selected members:
- the three protocol files;
- 600 bona fide and 600 spoof files (120 per VC system) from **Training**;
- the same numbers from **Evaluation**.

This gives 2,400 FLAC clips (about 0.9 GB). The Training and Evaluation speaker sets are disjoint according to the protocols (0 shared speaker IDs).

Data-quality issue: the bona fide file names are not speaker-unique. For example, protocol `Train.txt` lists `00000` for 18 different speakers, but the zip holds one `00000.flac`. As a result, 3,418 bona fide protocol rows point to only 645 distinct files, and 2,793 bona fide files (`00000_10_1.flac` …) are not in any protocol. Labels were therefore taken from file names (spoof names contain `_vc_`), and bona fide speaker IDs could not be recovered.

---

## 2. Measurement definitions

These are computed per clip at the native sample rate by `features.py` (`clip_features`), unless the name has a `16` prefix.

| Feature | Definition |
|---|---|
| `sr`, `channels`, `subtype` | From the file header (soundfile). `subtype` gives bit depth and format. |
| `duration_s` | Number of samples / sr. |
| `peak_dbfs` | 20·log10(max\|x\|). Full scale = 0 dBFS. |
| `rms_dbfs` | RMS level of the whole clip in dBFS. `active_rms_dbfs` is the same measure inside the trimmed (top_db 40) region. |
| `lead_sil_{40,60}_s`, `trail_sil_{40,60}_s` | Leading and trailing silence removed by `librosa.effects.trim(top_db=40 or 60, frame 512, hop 128)`. The threshold is relative to the clip's maximum. |
| `digital_sil_share` | Share of 25 ms / 10 ms-hop frames with RMS < −80 dBFS. `frames_below_60_share` is the same with a −60 dBFS threshold. `exact_zero_share` is the share of samples that are exactly 0. |
| `pause_level_dbfs` | 10th percentile of frame RMS (dBFS) inside the trimmed speech region. This is the in-speech pause level or noise floor. `speech_level_dbfs` is the 90th percentile, and `pause_to_speech_db` is the difference between the two. |
| LTAS | Long-term average spectrum: Welch, Hann window of about 64 ms (1,024 points at 16 kHz), 50% overlap, in dB, smoothed with a 5-bin moving average with edge padding. |
| `cutoff_{40,50,60}db_hz` | Highest frequency where the smoothed LTAS is within 40, 50 or 60 dB of the LTAS peak. This is the effective bandwidth. `cutoff_50db_rel_nyq` is the 50 dB cutoff divided by the Nyquist frequency. |
| `e_above_4k`, `e_above_7k` | Share of LTAS power above 4 kHz and above 7 kHz. |
| `steep_drop_db` | Largest LTAS drop (dB) over any 500 Hz span above 3 kHz. A large, narrow drop indicates a brick-wall low-pass, as left by a codec or resampler. |
| `nyq_band_rel_db` | Mean LTAS level in the top 5% below Nyquist, relative to the LTAS peak. |
| `hf_ltas_flatness` | Spectral flatness of the LTAS from 4 kHz to Nyquist. Low values mean an empty or holed upper band. |
| `spectral_hole_share` | Among speech-active STFT frames (within 30 dB of the loudest frame), the share of cells between 3 kHz and 0.95·Nyquist that sit more than 70 dB below that frame's maximum. This is the MP3/AAC-style "holes" indicator. |
| `cutoff16_50db_hz`, `e16_above_4k`, `e16_above_7k` | The same bandwidth measures after resampling every clip to 16 kHz (soxr_hq). Sample rate alone cannot drive these. |
| `dc_offset`, `abs_dc_offset_db` | Mean sample value, linear and in dB. |
| `clip_share` | Share of samples with \|x\| ≥ 0.999. **Caveat:** in CSALT and MSS this does not measure true clipping. It fires because peak normalisation places exactly one sample at ±full scale. Among 200 sampled files per class, every fake had exactly 1 such sample and no real file had any. |

**Separability** is reported as max(AUC, 1−AUC) of the raw feature for fake (1) vs real (0). Brackets show the clip-bootstrap 95% CI, then the speaker-cluster-bootstrap 95% CI. The sign marks whether the feature is higher (+) or lower (−) in fakes.

---

## 3. Per-class distributions (CSALT, all clips)

Medians are shown below. The full table with IQRs is in `results/per_class_median_iqr.csv`, and shares are in `results/headline_shares.csv`.

| Feature | real Part1 | real Part2 | VITS | Tacotron |
|---|---|---|---|---|
| peak (dBFS) | −11.7 | −10.4 | **−0.0003** | **−0.0003** |
| share with peak ≥ −0.1 dBFS | 3.6% | 5.5% | **100%** | **98.9%** |
| RMS (dBFS) | −28.2 | −26.7 | **−15.8** (SD 1.7) | **−18.2** |
| pause level (dBFS) | −49.4 | −48.2 | **−35.7** | −47.5 |
| leading silence, top_db 40 (s) | 0.056 | 0.056 | 0.080 | **0.269** |
| trailing silence, top_db 40 (s) | 0.015 | 0.042 | **0.641** | 0.246 |
| trailing silence, top_db 60 (s) | 0.000 | 0.000 | **0.609** | 0.126 |
| share with trailing silence > 0.3 s | 16.3% | 18.4% | **100%** | 28.0% |
| digital-silence frame share | 0.3% | 0.3% | **7.3%** | 2.3% |
| 50 dB cutoff, native (Hz) | 7,531 | 7,422 | 7,516 | 6,250 (of 10 kHz Nyquist) |
| 50 dB cutoff at 16 kHz (Hz) | 7,531 | 7,422 | 7,516 | **6,094** |
| energy share > 4 kHz at 16 kHz | 0.30% | 0.29% | 0.29% | **0.03%** |
| spectral-hole share | 0.12 | 0.16 | 0.09 | **0.72** |
| \|DC offset\| (dB) | −95.5 | −95.1 | **−64.3** | −107.8 |

Figures:
- `experiments/urdu_shortcut_audit/figures/ltas_by_class.png` shows the median LTAS by class. In the 16 kHz panel, real and VITS spectra are almost identical. In the 20 kHz panel, Tacotron and real Speaker_17 both stop at about 7.5 kHz and sit on a −80 dB floor up to 10 kHz. That is the signature of audio band-limited to about 16 kHz sampling and then stored at 20 kHz. Tacotron also has a weaker 1–7 kHz band.
- `experiments/urdu_shortcut_audit/figures/hist_trivial_features.png` shows histograms of duration, leading and trailing silence, digital silence, peak, RMS, energy > 4 kHz, spectral holes and pause level by class.
- `experiments/urdu_shortcut_audit/figures/single_feature_auc.png` shows the top 15 single-feature separations, with the FoR reference lines.

---

## 4. Results

### 4.1 Single-feature separability (CSALT)

Source: `results/single_feature_auc.csv`. Format: max(AUC,1−AUC) [clip CI] / [speaker CI].

| Feature | real vs all fake | real vs VITS | real vs Tacotron |
|---|---|---|---|
| **peak_dbfs** (+) | **0.995** [0.992, 0.997] / [0.988, 1.000] | **1.000** [0.999, 1.000] / [0.999, 1.000] | **0.990** [0.985, 0.994] / [0.977, 0.999] |
| rms_dbfs (+) | 0.935 [0.928, 0.942] / [0.835, 0.992] | 0.959 [0.954, 0.965] / [0.875, 1.000] | 0.911 [0.902, 0.920] / [0.797, 0.985] |
| trail_sil_60_s (+) | 0.910 [0.904, 0.917] / [0.871, 0.944] | **0.997** [0.995, 0.999] / [0.993, 1.000] | 0.824 [0.812, 0.835] / [0.744, 0.890] |
| trail_sil_40_s (+) | 0.833 [0.824, 0.844] / [0.733, 0.913] | 0.940 [0.933, 0.947] / [0.872, 0.990] | 0.727 [0.714, 0.743] / [0.593, 0.847] |
| exact_zero_share (+) | 0.807 [0.797, 0.818] / [0.738, 0.873] | 0.935 [0.928, 0.941] / [0.870, 0.983] | 0.680 [0.666, 0.693] / [0.605, 0.765] |
| digital_sil_share (+) | 0.770 [0.759, 0.781] / [0.733, 0.823] | 0.912 [0.905, 0.919] / [0.858, 0.960] | 0.627 [0.612, 0.642] / [0.585, 0.695] |
| pause_level_dbfs (+) | 0.733 [0.722, 0.745] / [0.646, 0.803] | 0.916 [0.909, 0.924] / [0.844, 0.972] | 0.550 [0.533, 0.567] / [0.423, 0.653] |
| abs_dc_offset_db | 0.652 [0.638, 0.666] / [0.575, 0.731] | 0.897 (+) [0.888, 0.906] / [0.804, 0.975] | 0.593 (−) [0.574, 0.613] / [0.457, 0.736] |
| sr (+) | 0.735 [0.726, 0.744] / [0.706, 0.750] | 0.515 | **0.985** [0.982, 0.988] / [0.956, 1.000] |
| spectral_hole_share | 0.692 [0.678, 0.703] / [0.637, 0.729] | 0.583 | **0.966** (+) [0.961, 0.972] / [0.926, 0.993] |
| cutoff16_50db_hz (−) | 0.618 [0.605, 0.632] / [0.574, 0.676] | 0.548 | 0.785 [0.771, 0.798] / [0.738, 0.854] |
| e16_above_4k (−) | 0.621 [0.608, 0.634] / [0.571, 0.681] | 0.511 | 0.753 [0.736, 0.769] / [0.671, 0.842] |
| lead_sil_40_s (+) | 0.610 [0.597, 0.623] / [0.574, 0.669] | 0.531 | 0.689 [0.674, 0.704] / [0.623, 0.785] |
| duration_s (+) | 0.602 [0.589, 0.615] / [0.560, 0.638] | 0.678 [0.663, 0.694] / [0.651, 0.707] | 0.525 |

Per speaker (`results/single_feature_per_speaker.csv`), peak level holds within every speaker. The minimum per-speaker separation is 0.995 for VITS and 0.925 for Tacotron. Loudness is less uniform: its minimum per-speaker separation is 0.64 for VITS and 0.55 for Tacotron. Restricting the comparison to real Part 2 vs fakes, which share utterance IDs, gives the same picture (peak 0.994).

**Comparison with FoR** (`notebooks/1.1-mh-fake-or-real-exploratory-analysis.ipynb`): FoR's strongest single features were loudness at 0.698 and energy above 4 kHz at 0.645. In CSALT, peak level reaches 0.995, loudness 0.935, and VITS trailing silence 0.997. These shortcuts are far stronger than FoR's. Bandwidth (energy above 4 kHz) is a weaker cue here (0.62 overall). Bandwidth matters only for Tacotron (0.75 at 16 kHz; spectral holes 0.97 at native rate).

### 4.2 Trivial-feature classifiers (CSALT)

Source: `results/trivial_classifier.csv`. Two models were used: standardised logistic regression (LR, C=1) and HistGradientBoosting (HGB, depth 3, 200 iterations). Predictions are out-of-fold.
- **Speaker-disjoint split:** GroupKFold(4) by speaker. Test speakers are never seen in training.
- **Random split:** StratifiedKFold(5, shuffle, seed 0).

Real vs all fake (n = 6,794):

| Feature set | Speaker-disjoint LR AUC / EER | Speaker-disjoint HGB AUC / EER | Random LR AUC / EER | Random HGB AUC / EER |
|---|---|---|---|---|
| all trivial features (30) | 0.987 / 3.0% | **1.000 / 0.0%** | 0.999 / 0.1% | 1.000 / 0.0% |
| level only (peak, RMS, speech and pause level) | **0.999 / 0.2%** | 0.999 / 0.4% | 1.000 / 0.1% | 0.999 / 0.1% |
| no sample-rate-dependent features | 0.999 / 0.5% | 1.000 / 0.0% | 0.999 / 0.1% | 1.000 / 0.0% |
| no level and no sample-rate features (simulates loudness normalisation + resampling) | 0.964 / 7.8% | 0.966 / 8.3% | 0.977 / 6.1% | 1.000 / 0.3% |
| silence + duration only | 0.931 / 13.9% | 0.973 / 7.9% | 0.949 / 11.5% | 0.999 / 1.4% |
| bandwidth only (16 kHz-resampled) | 0.599 / 45.5% | 0.649 / 39.9% | 0.616 / 43.8% | 0.809 / 27.9% |

Per system, speaker-disjoint HGB on all features: VITS 1.000 / 0.0% and Tacotron 0.993 / 3.0%. With level and sample-rate features removed, VITS still reaches 1.000 / 0.4% (trailing silence) and Tacotron 0.975 / 7.7% (silence and bandwidth).

**Random vs speaker-disjoint.** The shortcut does not depend on knowing the speaker. Speaker-disjoint results are as high as random-split results for every strong feature set. Random-split leakage does appear in the weaker sets, where HGB gains 0.16–0.31 AUC: bandwidth-only goes from 0.649 to 0.809, and silence-only from 0.973 to 0.999. This suggests per-speaker recording-channel differences that a random split lets the model memorise.

**Cross-system transfer** (`results/cross_system_transfer.csv`): HGB is trained on real vs VITS for 9 speakers and tested on real vs Tacotron for the other 8.
- With all features: AUC 0.992.
- With level and sample-rate features removed: AUC 0.56.

Peak and loudness normalisation is therefore the shortcut that both spoof systems share. Trailing silence and bandwidth are system-specific.

### 4.3 Speaker overlap

All 17 speakers appear in all three classes (`results/text_speaker_overlap.json`). The fakes are voice clones of the same speakers, so a speaker-disjoint split is possible. Any split that is not speaker-disjoint lets a model learn per-speaker real/fake differences.

### 4.4 Text and sentence matching (no transcripts available)

Two proxies were used (`results/text_speaker_overlap.json`, `results/text_match_dtw.csv`):
- **Duration correlation** for the same speaker and same file ID.
- **MFCC-DTW distance** of a fake clip to the same-ID real clip versus a different-ID real clip of the same speaker (150 pairs per comparison).

| Pairing | Duration r (same ID) | Duration r (shuffled) | DTW: same ID closer |
|---|---|---|---|
| real Part 2 ↔ VITS | **0.87** | −0.01 | **95%** |
| real Part 2 ↔ Tacotron | 0.00 | −0.01 | 49% (chance) |
| real Part 1 ↔ VITS | 0.21 | −0.01 | 46% (chance) |
| real Part 1 ↔ Tacotron | n/a | n/a | 49% (chance) |
| real Part 2 across speakers (by ID) | 0.94 (mean pairwise) | n/a | n/a |

Interpretation:
- **VITS fakes say the same sentences as real Part 2.** Within Part 2, all 17 speakers read the same sentence list. Text content is therefore balanced between real and VITS, and is not a shortcut.
- Part 1 and Part 2 reuse file IDs (65 shared IDs per speaker), but the IDs refer to different sentences.
- Tacotron file IDs do not match real or VITS content. Tacotron files with the same ID across speakers are somewhat alike (DTW: same ID closer in 69% of cases), so Tacotron probably uses its own sentence order, or its outputs are unreliable. Text pairing for Tacotron cannot be confirmed without transcripts.

---

## 5. IndicSynth fakes vs CSALT bona fide (cross-dataset pairing)

Sources: `results/indicsynth_vs_csalt_real_*.csv`.

Pairing IndicSynth fakes with CSALT real speech is itself a shortcut, and a trivial one:
- **Sample rate** alone separates them perfectly (24 kHz vs 16/20 kHz, AUC 1.000), and xtts_v2 is also stored as FLOAT32 WAV.
- **freevc24:** peak 1.000 [0.999, 1.000] (also peak-normalised), RMS 0.960, duration 0.851 (shorter clips).
- **xtts_v2:** `exact_zero_share` 1.000 (no exact zeros), duration 0.781, peak 0.773.
- **Speaker-disjoint classifiers** with level and sample-rate features removed still reach AUC 0.97–1.00 (HGB 0.988 for freevc24 and 1.000 for xtts_v2).

Any "Urdu detector" built by mixing IndicSynth fakes with another corpus's real speech would mostly learn which corpus a clip came from.

## 6. MSS Urdu sample (2,400 clips)

Sources: `results/mss_*.csv`, `figures/mss_ltas_by_class.png`.

| System | Format | Share with peak ≥ −0.1 dBFS | Strongest single feature (sep) |
|---|---|---|---|
| bona fide | 16 kHz PCM_16 | 7.9% | n/a |
| FreeVC | **24 kHz** PCM_16 | 100% | sr 1.000; 60 dB cutoff 1.000 |
| HierVC | 16 kHz PCM_16 | 100% | peak 0.936; trailing silence 0.880 |
| HierSpeechVC | 16 kHz PCM_16 | 100% | peak 0.936; trailing silence 0.850 |
| KnnVC | 16 kHz **PCM_24** | 96.7% | exact-zero share 1.000; peak 0.971 |
| SeedVC | **22.05 kHz PCM_24** | 15% | sr 0.998; HF flatness 0.993 (band-limited at about 7.7 kHz) |

- Bona fide vs all spoof: peak 0.901 [0.887, 0.913], |DC offset| 0.813, RMS 0.777 (spoofs about 4 dB louder).
- Trivial-feature classifier trained on the official Training split and tested on Evaluation (disjoint speakers):
  - HGB, all features: **0.999 / 0.7%**. LR: 0.969 / 9.0%.
  - With level and sample-rate features removed: HGB 0.978 / 6.6%.
- Bit depth (`subtype`) was not used as a classifier feature. It alone flags KnnVC and SeedVC perfectly.

## 7. Access table

| Dataset | Anonymous download? | What access needs | Done here |
|---|---|---|---|
| CSALT `CSALT/deepfake_detection_dataset_urdu` (HF) | **Yes**: not gated, CC BY-NC 4.0 | None | Downloaded in full (6,794 files) |
| IndicSynth `vdivyasharma/IndicSynth`, Urdu (HF) | **Yes**: not gated, CC BY-NC 4.0, 48 shards of about 37 GB | None | 2 shards, 2,000 clips sampled |
| MSS Urdu, Kaggle `mssdataset/mss-urdu` | **Yes**: the public Kaggle API download URL redirects to a signed GCS URL without login. One 41.7 GB zip; license listed as "Unknown". | None (only size). Licence terms are unclear, so check with the authors before redistributing. | Range-read 2,400 clips + protocols (0.9 GB) |
| URFV (Ahmad et al., IEEE Access 2025, DOI 10.1109/ACCESS.2025.3571293) | **No public copy found.** The paper (open access, CC BY 4.0) has no data-availability statement or link. Searches of HF, Kaggle, Zenodo, Figshare and GitHub found nothing. | Contact the corresponding author (Salman Jan, salman.jan@aou.org.bh). The paper describes 300+300 / 300+300 / 200+200 clips of 5/10/15 s from YouTube podcasts with RVC fakes, "normalised to standardise volume levels" plus noise reduction. | Not downloaded |

## 8. Interpretation (plain English)

- **There is a shortcut in CSALT, and it is severe.** The fake files were all scaled so that their loudest sample hits the digital maximum. The real recordings were left at their recorded level, peaking around −11 dBFS. Checking "does this file touch 0 dBFS?" classifies about 99% of the corpus correctly. A tiny model on simple level and silence statistics reaches EER 0% on speakers it has never seen.
- The fakes are also about 10–12 dB louder on average.
- VITS files end with about 0.6 s of padded digital silence. Every VITS file has it, and only about 17% of real files have more than 0.3 s.
- Tacotron files are stored at 20 kHz while real files are at 16 kHz. Tacotron's spectrum is band-limited to about 7.5 kHz, with deep holes above 3 kHz.
- None of these properties has anything to do with whether the voice is synthetic.
- Bandwidth or codec history is a weak cue here, unlike in FoR. Real and VITS have practically identical long-term spectra at 16 kHz, and there is no MP3-like 11 or 16 kHz cutoff in any class: all CSALT audio is band-limited to about 7.5–8 kHz by the 16 kHz sampling.
- MSS Urdu and IndicSynth show the same peak-normalisation pattern, and they add sample-rate and bit-depth differences per system.

## 9. Implications

**For evaluating Urdu detectors**
- Published CSALT and MSS Urdu numbers, including near-perfect EERs, cannot be taken as evidence of artefact detection. A model can reach them through file-level level statistics alone. This applies especially to models on raw waveforms or un-normalised spectrograms, where absolute level is visible.
- Before training or evaluating, apply all of the following to **both** classes:
  - per-file peak or loudness normalisation (or RMS normalisation followed by a random gain);
  - VAD trimming of leading and trailing silence, or matched padding;
  - resampling to a common rate and bit depth (16 kHz, PCM_16);
  - removal of Tacotron clips shorter than 2 s.
- After those steps, run this audit again. The `no_level_no_samplerate` rows show that silence and duration cues alone still give AUC about 0.97, so trimming is essential, not optional.
- Use speaker-disjoint splits. Random splits inflate results where per-speaker channel cues exist (§4.2). CSALT sentences are shared across speakers, so a speaker-disjoint split is not text-disjoint. Text is matched for real Part 2 and VITS, so this is acceptable.
- Report a "trivial-feature baseline" next to every detector result.
- Do not pair corpora, such as IndicSynth fakes with CSALT or other real speech. Sample rate alone separates them perfectly.

**For a codec study**
- Lossy compression applied to both classes will partly remove the shortcuts. It changes the absolute level only slightly. It does fill or smear digital silence (padding, exact zeros) and imposes the same band limit on both classes, which removes Tacotron's resampling and spectral-hole signature.
- Expect detector accuracy on CSALT to drop after compression partly because shortcuts are removed, not only because artefacts are degraded. That would be misread as "codec robustness loss".
- To separate the two effects, compare three conditions: (a) raw; (b) shortcut-neutralised (normalised, trimmed, resampled), uncompressed; (c) neutralised + codec. The codec effect is (b) → (c), not (a) → (c).
- Peak normalisation interacts with codecs. Fakes at 0 dBFS will clip after MP3/Opus decoding (inter-sample peaks), which creates a new label-correlated artefact unless levels are normalised first.
- Real and VITS already share the same 16 kHz bandwidth. CSALT therefore does not show the FoR-style "real = MP3 history" confound, but the level confound is worse.

## 10. Limitations

- CSALT on Hugging Face is a subset of about 20% of the described corpus (100 files per speaker per part). The full Google Drive version mentioned in the README may differ.
- No transcripts were available. Text matching relies on duration correlation and MFCC-DTW proxies.
- Only 17 CSALT speakers. Speaker-cluster CIs are therefore wide for loudness (e.g. 0.835–0.992), but not for peak level.
- IndicSynth: only 2 of 48 shards, covering 2 generators (freevc24, xtts_v2). Other generators in other shards were not checked. The xtts_v2 shard covers only 3 target speakers.
- MSS: a 2,400-clip sample. Bona fide speaker IDs are unrecoverable because of file-name collisions, so the bona fide side of the split could not be checked by speaker. The Training/Evaluation split is speaker-disjoint according to the protocols.
- Codec-history detection uses LTAS and STFT heuristics (cutoff, steep drop, holes), not a trained codec classifier. Sub-band-limited codec history inside the 8 kHz band would not be detected.
- `clip_share` measures samples at full scale, which comes from normalisation, not real clipping (see §2).
- URFV was not available, so its shortcut risk is unknown. Its paper reports volume normalisation, which may avoid the level shortcut, and fixed-length clips, which would avoid a duration shortcut.

## 11. Reproduce

```
cd /projects/sandbox/experiments/urdu_shortcut_audit
PY=/projects/sandbox/.venv_an/bin/python
$PY features.py            # CSALT (all) + IndicSynth sample -> features_*.csv, ltas_*.npz  (~40 s on 8 CPUs)
$PY analysis.py            # results/*.csv, figures/*.png (~18 min, bootstrap-heavy)
$PY text_match_dtw.py      # results/text_match_dtw.csv
$PY mss_sample.py          # MSS zip listing + protocols (range requests)
$PY -c "import mss_sample as M; M.build_sample(); M.fetch_parallel()"
$PY mss_features.py        # features_mss.csv, results/mss_*.csv, figures/mss_ltas_by_class.png
```

Data download for CSALT: `huggingface_hub.snapshot_download('CSALT/deepfake_detection_dataset_urdu', repo_type='dataset', local_dir='/projects/sandbox/experiments/data/audit/csalt')`. IndicSynth shards 00000 and 00030 were fetched with `hf_hub_download` into `.../data/audit/indicsynth/`.
