# Pilot: do transmission codecs hurt deepfake detection more on Urdu than on English?

Date: 31 Dec 2026. CPU-only pilot, frozen detectors, no training. Code and per-clip scores are in `experiments/codec_language_pilot/`.

## Questions
- **RQ1 / H1:** After codecs and messaging channels, does detection (EER) degrade more for Urdu than for English?
- **RQ2 / H2:** At a threshold fixed on clean English, do false alarms on real speech rise more for Urdu?

## Data
| Language | Source | Real | Fake | Speakers |
|---|---|---|---|---|
| Urdu | CSALT (Munir et al. 2024), HF `CSALT/deepfake_detection_dataset_urdu` | 400 | 200 VITS + 200 Tacotron | 17 |
| English | In-the-Wild (Müller et al. 2022), HF `mueller91/In-The-Wild` | 400 | 400 (mixed real-world generators) | 54 |

Sampling was round-robin over speakers with seed 42 (`results/manifest.csv`). All clips were resampled to 16 kHz mono.

## Two audio variants
- **Original:** the files as released.
- **Normalized (shortcut-removed):** edge silence trimmed (top_db 40, 50 ms margin), RMS set to −26 dBFS, peak limited to −1 dBFS, and all clips at 16 kHz.
  - This removes the shortcuts found in `07-urdu-shortcut-audit.md`.
  - The check is in `results/normalize_log.csv`. For Urdu, the AUC of peak level alone fell from 0.995 to 0.61, and of RMS from 0.935 to 0.57.

## Channel conditions
Each condition was applied to real and fake clips alike, then decoded back to 16 kHz PCM. I used a static ffmpeg 7.0.2 build.

| Name | Settings |
|---|---|
| opus16, opus24 | libopus 16 / 24 kbps, 16 kHz, `-application voip`. This approximates WhatsApp voice notes; the exact WhatsApp bitrate isn't officially documented (see `05-lit-review-round3.md`). |
| mp3_32 | libmp3lame 32 kbps |
| tel_g711 | 300–3400 Hz band-pass, 8 kHz, G.711 μ-law |
| amrnb_12k2 | AMR-NB 12.2 kbps (8 kHz) |
| amrwb_12k65 | AMR-WB 12.65 kbps |
| opus16_loss5 / loss10 | opus16, then 5% / 10% of 20 ms frames dropped at random (zero-fill, 2 ms fades, no codec PLC) |

## Detectors
| Detector | Details | Trained on |
|---|---|---|
| VoxShield v1.0 (attention and top-3) | ResNet18 on log-mel, this repo's release | FoR + ASVspoof 2019 LA (English) |
| AntiDeepfake mms-300m | `nii-yamagishilab/mms-300m-anti-deepfake` (Ge et al., arXiv 2506.21090), CC BY-NC-SA 4.0; weights remapped to HF Wav2Vec2; first 10 s of each clip | Large multilingual mix (see model card) |

**Metrics**
- EER and AUC.
- At the EER threshold of clean English for each detector: false-alarm rate on real clips (FAR), miss rate on fakes, and HTER.
- 1,000 stratified bootstrap resamples, paired across conditions, give 95% CIs.

## Results (EER %, [95% CI]; FAR = real flagged as fake, %)

### AntiDeepfake

| Condition | Original EER en | Original EER ur | Normalized EER en | Normalized EER ur | Normalized FAR en | Normalized FAR ur |
|---|---|---|---|---|---|---|
| clean | 5.6 [3.7, 7.0] | 2.0 [1.0, 3.0] | 6.0 [4.5, 7.8] | 2.6 [1.2, 3.5] | 6.0 | 0.0 |
| opus16 | 8.6 [6.0, 10.0] | 3.5 [2.0, 4.5] | 8.8 [6.5, 10.5] | 3.6 [2.2, 4.7] | 18.5 | 3.5 |
| mp3_32 | 6.1 | 2.1 | 7.3 | 2.2 | 5.8 | 0.0 |
| tel_g711 | 6.2 | 3.8 | 7.4 | 1.9 | 4.5 | 0.0 |
| amrwb_12k65 | 10.4 | 6.2 | 10.8 [8.8, 13.2] | 3.9 [2.7, 5.5] | 34.3 | 5.3 |
| opus16_loss10 | 11.3 | 6.8 | 10.6 | 4.5 | 24.5 | 4.3 |

The normalized run covers 6 of the 9 conditions, to bound CPU time. The original run covers all 9 (see `results/metrics.csv`).

**Urdu minus English change vs clean (normalized):**
- **EER:** −1.6 to −3.5 points. AMR-WB is significant (CI −5.8 to −0.7).
- **FAR:** −9 to −23 points for Opus, AMR-WB and packet loss. All are significant.

### VoxShield (attention)

| Condition | Normalized EER en | Normalized EER ur | Normalized FAR en | Normalized FAR ur |
|---|---|---|---|---|
| clean | 30.0 | 30.2 | 29.8 | 63.8 |
| opus16 | 36.0 | 32.5 | 26.0 | 50.3 |
| mp3_32 | 32.8 | 35.6 | 59.0 | 89.0 |
| tel_g711 | 30.0 | 30.8 | 10.3 | 41.8 |
| amrwb_12k65 | 30.8 | 36.4 | 14.5 | 45.0 |
| opus16_loss10 | 40.6 | 35.5 | 26.3 | 47.0 |

- **Urdu minus English EER change:** +5.4 for AMR-WB (CI 0.5 to 9.7), but −5 to −6.5 for Opus and packet loss (significant).
- **Direction depends on the codec.** The original-audio results are almost identical.

## Interpretation (plain English)
1. **H1 is not supported for the strong detector.** AntiDeepfake degrades *less* on Urdu than on English under every codec, on both original and normalized audio. English false alarms rise sharply after Opus (6% → 18.5%) and AMR-WB (6% → 34%). Urdu false alarms stay at 0–5%.
2. **Removing the shortcuts barely changed AntiDeepfake** (clean Urdu EER 2.0 → 2.6). So this detector does not seem to rely on the peak, loudness or silence shortcuts in CSALT. It separates CSALT's VITS and Tacotron fakes almost perfectly (AUC ≥ 0.98 in every condition; `urdu_by_system_norm.csv`).
3. **The likeliest reason is the data, not the language.**
   - The Urdu fakes come from older TTS (VITS, Tacotron), which are easy for modern detectors.
   - The English fakes (In-the-Wild) are harder real-world fakes.
   - The real speech also differs: Urdu is read speech, English is in-the-wild.
   - So this pilot compares datasets as much as languages. It cannot answer RQ1 cleanly.
4. **VoxShield is not usable on Urdu.** It flags 64% of real Urdu clips as fake before any codec, and 89% after MP3. This is a real but expected failure of a small English-trained model. Its codec effects on EER go both ways.
5. **Shared finding across detectors:** codecs raise false alarms on *real English* speech far more than misses on fakes. This matches the asymmetry reported by Abdullah et al. 2026 and Kim et al. 2026.

## What this means for the gap
- The Urdu × channel question is still open. But a fair test needs **generator-matched** data: the same modern TTS/VC systems producing fakes in both languages, and comparable real speech (for example, read speech in both).
- **Candidate data (from the access audit):**
  - MSS Urdu + English: same voice-conversion systems in both languages. Free Kaggle login needed.
  - IndicSynth Urdu (XTTS v2) with English XTTS v2 fakes, plus FLEURS Urdu/English real speech.
- **The shortcut audit stands on its own.** CSALT and MSS contain trivial real/fake cues. The strong detector seems robust to them, but simple models and published Urdu accuracy numbers may not be.

## Limitations
- The languages are not generator- or style-matched (the main limitation).
- 800 clips per language, with 17 Urdu speakers.
- The channels are simulated, not a real WhatsApp round-trip. Packet loss has no codec concealment.
- AntiDeepfake scores only the first 10 s of each clip. The normalized run covers 6 of the 9 conditions.
- Both detectors are frozen and were never trained on Urdu.

## Files
`results/metrics.csv`, `metrics_norm.csv`, `deltas_vs_clean*.csv`, `urdu_minus_english*.csv`, `urdu_by_system*.csv`, `scores_*.csv`, `normalize_log.csv`.
