# Experiment log

Each run states the problem it addressed, the change, the result and the notebook. Settings were chosen on validation only. Test sets were scored once at the end.

## Summary

| Run | Change | FoR val EER | ASVspoof dev EER | Notebook |
|---|---|---|---|---|
| 1 | ResNet18 frozen, new head only | 8.56% | - | `2.0-mh-run1-frozen-backbone-training` |
| 2 | Fine-tune layer3 and layer4 | 1.27% | 30.25% | `2.1-mh-run2-finetune-layer3-layer4` |
| 3 | Add ASVspoof 2019 LA, trimming, length-matched sampling, noise floor, time shift | 0.64% | 6.26% | `3.0-mh-run3-fake-or-real-asvspoof-training` |
| 4 | Phone-band augmentation and phone-copy validation | 0.53% | 5.59% | `3.1-mh-run4-phone-band-training` |
| + attention | Learned pooling over windows, run 4 frozen | - | partly fake clips: 19.63% to 5.50% | `3.3-mh-attention-pooling-training` |

## Data analysis (1.0-1.6)

Findings that shaped the training setup:

- About 90% of FoR train and validation fakes have an MP3 history. No real clip and no test fake does. The real-fake spectral gap is 4.8 dB above 4 kHz and 1.6 dB below.
- Fakes are 1.6 dB louder (loudness AUC 0.70), so every spectrogram is normalised on its own.
- Digital silence: 17.7% of FoR fakes contain frames below -80 dBFS, against 0.6% of real clips.
- ASVspoof: real clips start with 0.79 s of silence against 0.49 s for fakes. Fakes are 3 times more often under 2 s.

## Run 1: frozen backbone

Validation accuracy plateaued at about 91% from epoch 20, and training and validation loss fell together. This is the limit of frozen ImageNet features on spectrograms, not underfitting. Test EER was 15.99%, and 51% of real test clips were called fake.

## Run 2: partial fine-tuning (Milestone 1 baseline)

Training layer3 and layer4 at a learning rate 10x lower than run 1 brought validation EER from 8.56% to 1.27% and test EER from 15.99% to 7.44%. Opus raised test EER to 10.20%.

**Probing** with 40 hard clips and controlled edits showed what run 2 had learned:

| Shortcut | Evidence |
|---|---|
| Silent pauses mean fake | Larynx fake scored 0.009; silencing only its pauses raised it to 0.880 |
| Speaker or source | 45% of modern fakes missed. Piper voices built from FoR's real-speech sources scored 0.003-0.092 |
| MP3 history | Real clips with MP3 history scored higher than real 8 kHz clips |

## Run 3: fake-or-real + ASVspoof

ASVspoof provides real and fake speech from the same speakers, so speaker identity cannot separate the classes. Its own artefacts were removed first, as described under data analysis. ASVspoof dev EER fell from 30.25% to 6.26%.

**New problem.** All six real 8 kHz phone clips were called fake (0.62-0.78). Band-limiting real clips to 8 kHz raised their score by up to 0.29. The model had learned that missing high frequencies mean fake.

Note: the probe-set check used the run 3 checkpoint saved after 3 epochs. The finished run 3 model was not kept.

## Run 4: phone-band augmentation (final window model)

Low-pass was applied to 50% of training windows in both classes: half with a phone-band cut (3-4 kHz) and half at 4-7.5 kHz, each with a soft 200-1000 Hz edge. The best epoch was chosen on pooled clean and phone-copy EER. Real phone clips went to 18/18 correct, and the band-limit test changed real scores by at most 0.03. Probe AUC rose from 0.69 to 0.86.

## Attention pooling

The clip rule (mean of the top 3 window scores) was replaced by a learned layer trained on "bags" of window embeddings. Bags were real, fake, or partly fake (a short fake block inside real speech). On partly fake validation bags, EER fell from 19.63% to 5.50%, and 94% of the attention weight landed on the fake windows. On fully fake real-world audio it matched the top-3 rule: In-the-Wild EER 32.66% vs 31.80%.

## Final evaluation (4.0, 4.1)

| Test set | Run 2 | Run 4 |
|---|---|---|
| FoR test clean / Opus | 7.44% / 10.20% | 10.39% / 13.42% |
| ASVspoof 2019 eval | 33.48% | 19.32% |
| ASVspoof eval, phone copy | 36.07% | 23.02% |
| In-the-Wild | - | 31.80% |
| Held-out modern TTS (AUC) | 0.50 | 0.55 |

**What worked.** Training on same-speaker real and fake data. The phone-band augmentation. Attention pooling for partly fake clips.

**What did not.** The validation threshold did not transfer: about 36% of fakes were missed on test. FoR test got worse because the MP3 cue was never removed. No run detects modern neural TTS.
