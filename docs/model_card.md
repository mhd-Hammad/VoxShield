# Model card: VoxShield

Format after Mitchell et al., *Model Cards for Model Reporting* (FAT* 2019).

## Model details

| | |
|---|---|
| Task | Binary classification of speech: real or AI-generated |
| Input | Mono audio, resampled to 16 kHz, edge silence trimmed, cut into 2 s windows every 1 s; each window a 128 x 126 log-mel spectrogram |
| Window model | ResNet18 (ImageNet weights, KerasHub `resnet_18_imagenet`), layer3 and layer4 fine-tuned, 10.5 M trainable of 11.2 M parameters (run 4) |
| Clip model | Attention pooling with weighted mean and standard deviation over window embeddings, 66,818 parameters, run 4 frozen |
| Output | Calibrated score in [0, 1]: attention temperature 1.29, threshold 0.506. Fallback rule: mean of the 3 highest window scores, temperature 1.76, threshold 0.58 |
| Explanations | Grad-CAM on layer3 for each window, attention weight for each window |
| Framework | Keras 3 / TensorFlow |
| Version | Run 4 + attention layer, December 2026 |

## Intended use

- Screening voice notes (WhatsApp-style Opus, phone-quality audio) for signs of speech synthesis.
- Research and teaching on audio deepfake detection and shortcut learning.

**Out of scope.** Legal, forensic or identity decisions; non-English speech; music or overlapping speakers; proof that a recording is genuine.

## Training data

| Dataset | Use | Size |
|---|---|---|
| Fake-or-Real (FoR) for-2sec, York University | train / validation / test | 13,949 / 2,826 / 1,088 clips, balanced; 40% of train and validation Opus-encoded at 24 kbps |
| ASVspoof 2019 LA, University of Edinburgh | train / dev / eval | 28,402 / 27,848 / 82,004 windows after trimming; attack systems A01-A06 in train, A07-A19 in eval |

ASVspoof fakes are sampled to match the trimmed length of the real clips in every epoch. Training augmentation: random time shift, noise floor 50-75 dB below the peak, low-pass on 50% of windows (half at phone band, 3-4 kHz).

## Evaluation data

- **In-distribution:** FoR test (clean and Opus), ASVspoof 2019 eval (11 of 13 attack systems unseen in training).
- **Out-of-distribution:** In-the-Wild (Müller et al. 2022), 31,609 real-world clips of 54 speakers. A held-out set of 47 clips from modern TTS and voice-cloning systems.
- **Stress test:** phone-band copy of every set (3.4 kHz cut).

All test sets were scored once, after every setting had been fixed on validation data.

## Metrics

Equal error rate (EER) at clip level, plus missed fakes and real clips called fake at the validation threshold. Missed fakes are treated as the costlier error.

## Results

| Test set | Baseline (run 2) EER | Final EER | Real called fake | Fakes missed |
|---|---|---|---|---|
| FoR test, clean | 7.44% | 10.39% | 0.74% | 36.40% |
| FoR test, Opus 24 kbps | 10.20% | 13.42% | 3.31% | 27.39% |
| ASVspoof 2019 eval | 33.48% | 19.32% (attention 18.61%) | 6.63% | 35.68% |
| ASVspoof 2019 eval, phone copy | 36.07% | 23.02% | 18.52% | 27.10% |
| In-the-Wild | - | 31.80% (attention 32.66%) | 1.06% | 78.49% |

| Clip set | Final result |
|---|---|
| Probe set, 40 hard clips | AUC 0.86, real 18/18, fakes 11/22 |
| Held-out set, 47 modern TTS clips | AUC 0.55, real 18/18, fakes 1/29 |

ASVspoof eval EER per attack system ranges from 1.88% (A09) to 33.95% (A12). Systems A10, A11, A12 and A15 exceed 27%.

Inference on a laptop CPU takes 0.55 s for a 9 s voice note and 1.52 s for a 40 s note, with Grad-CAM included.

## Ethical considerations

- A missed fake can let a scam through, and a false alarm can wrongly accuse a real speaker. The score is shown together with its limits.
- Training speech is English, mostly studio quality and from a limited set of speakers. Performance on other languages, accents and devices is unknown.
- Audio datasets are used under their licences. No third-party audio is redistributed in this repository.

## Caveats and recommendations

- **A high score is strong evidence of synthesis. A low score is weak evidence of authenticity.** On In-the-Wild only about 1% of real clips are flagged, but 77-78% of fakes are missed.
- The model does not generalise to modern neural TTS (StyleTTS 2, VALL-E, NaturalSpeech and others).
- A residual MP3-history cue from FoR remains: WAV-origin fakes are harder (95.2% vs 99.4% on validation).
- Scores are over-confident on unseen data. The validation threshold that misses 5% of fakes on validation misses about 36% on test.
- Recommended next steps: train on modern fakes with matched real speech (MLAAD, ASVspoof 5), MP3-encode both FoR classes, and test a linear-spectrogram front end.
