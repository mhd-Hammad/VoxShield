# Do the CSALT shortcuts mislead a trained detector?

Date: 1 Jan 2027. CPU only. Code: `experiments/shortcut_training/run.py`. Results: `experiments/shortcut_training/results/`.

## Setup
- **Data:**
  - **CSALT Urdu, all 6,794 clips, split by speaker.** Speakers 01–11 are used for training (4,395 clips), and 12–17 for testing (2,399 clips).
  - **MSS Urdu sample,** 2,400 clips (voice-conversion fakes), used for testing only.
- **Three versions of every clip:**
  - `orig`: as released, resampled to 16 kHz.
  - `norm`: shortcuts removed (edge-silence trim, RMS −26 dBFS, peak ≤ −1 dBFS), identical to the pilot.
  - `inject`: the normalized clip with CSALT's fake-file properties added back (peak scaled to 0 dBFS, plus 0.6 s of trailing digital silence). The speech content is unchanged.
- **Detectors:** typical lightweight countermeasures of the kind used in published Urdu work.
  - **Features:** LFCC (20 coefficients + deltas, c0 kept) or 40-band log-mel, summarized as mean and standard deviation over the clip.
  - **Classifiers:** logistic regression, or gradient-boosted trees.
  - **Training:** each combination is trained twice, once on `orig` and once on `norm`.
- **Metric:** EER with 500-resample bootstrap CIs (in `eer.csv`). For the injection test, the threshold is the EER threshold of the model's own matched test set.

## Result 1: shortcut-trained models collapse when the shortcut is removed (EER %)

| Features | Model | Trained on | Test CSALT orig | Test CSALT norm | Test MSS orig | Test MSS norm |
|---|---|---|---|---|---|---|
| LFCC | gbdt | orig | **3.5** | **31.4** | 30.0 | 30.6 |
| LFCC | gbdt | norm | 19.1 | 25.1 | 29.6 | 28.1 |
| LFCC | logreg | orig | **8.1** | **37.2** | 33.3 | 37.6 |
| LFCC | logreg | norm | 12.3 | 26.8 | 38.1 | 28.9 |
| log-mel | gbdt | orig | **13.3** | **36.7** | 30.3 | 48.3 |
| log-mel | gbdt | norm | 41.5 | 34.9 | 34.0 | 40.0 |
| log-mel | logreg | orig | **19.9** | **36.8** | 34.7 | 40.5 |
| log-mel | logreg | norm | 38.0 | 37.5 | 47.7 | 40.6 |

- **The original files make the task look easy.** The best model gets 3.5% EER on unseen speakers. On the same speakers and speech with the file-property differences removed, it gets 31.4%.
- **The real difficulty is much higher.** Models trained on normalized data reach only 25–37% EER.

## Result 2: changing only file properties flips the verdict

Models trained on `orig`, scored at their own threshold, on the 1,199 real and 1,200 fake CSALT test clips:

| Features | Model | Real flagged fake (norm → inject) | Fakes detected (norm → inject) |
|---|---|---|---|
| LFCC | logreg | 3.7% → **88.2%** | 42.8% → 94.8% |
| LFCC | gbdt | 3.3% → **90.1%** | 38.8% → 92.9% |
| log-mel | logreg | 13.8% → **71.3%** | 30.4% → 82.4% |
| log-mel | gbdt | 0.0% → **87.7%** | 1.9% → 87.1% |

- **The speech doesn't change, but the verdict does.** Setting a real Urdu recording's peak to 0 dBFS and adding 0.6 s of silence makes these detectors call 71–90% of real clips fake.
- **Without those properties, the same detectors call most fakes real.** The log-mel gbdt detects just 1.9% of them.
- **So the models learned the file properties, not the speech.** This is causal evidence.

**Caveat:** models trained on `norm` also change under injection (25–37% → 69–95% of real clips flagged). For them, the injected files are out of distribution: they never saw 0 dBFS peaks or digital silence. So the injection test is only diagnostic for the `orig`-trained models.

## Result 3: cross-dataset (MSS)
- Every model is poor on MSS (EER 28–48%), whether trained on the original or the normalized files.
- Normalized training helps LFCC slightly (for example gbdt 30.6 → 28.1), but the CIs overlap.
- MSS uses different generators (voice conversion), so this mainly shows the usual cross-generator gap. It says little about shortcuts.

## Interpretation
1. The CSALT shortcuts **mislead lightweight detectors in practice**, not just in theory. Published Urdu results of 95–99% accuracy with MFCC/CNN models on CSALT-derived data may be inflated for this reason. *This is untested on those exact models.*
2. A strong SSL detector (AntiDeepfake, from the pilot) did **not** depend on these shortcuts. So the risk depends on the model.
3. **Practical recommendation:**
   - level-normalize, trim and resample every clip before training or evaluating on CSALT or MSS;
   - report results on the normalized version.

## Limitations
- Two feature types and two simple classifiers. No CNN or SSL model was trained.
- 17 speakers, one split of 11 training and 6 test speakers. No cross-validation over speaker folds.
- The injection copies the two strongest properties only (peak and trailing silence), not the Tacotron sample rate.
- The MSS speaker IDs for bona fide speech are unreliable (see `07-urdu-shortcut-audit.md`).

## Status for a paper
Together with `07` (the audit) and `08` (the novelty check), this gives:
- the measured shortcuts;
- a model that exploits them;
- an intervention that proves it;
- a fix (normalization).

That is the core of a short dataset-audit paper. Natural additions would be speaker-fold cross-validation, one small CNN, and the same test on MSS with its own train split.
