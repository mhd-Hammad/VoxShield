# 0005 Noise floor and random time shift

**Status:** accepted

**Context.** Digital silence occurs almost only in fakes: 17.7% of FoR fakes against 0.6% of real clips, and only fakes in ASVspoof. After trimming, every window still starts at the speech onset, and real speech starts more softly (4.11 dB vs 2.06 dB quieter in the first 0.25 s).

**Decision.** For training windows only, in both classes: add a noise floor 50-75 dB below the window peak, and roll the spectrogram by a random offset along the time axis.

**Consequences.** No training window contains digital silence, and the onset is no longer at a fixed position. Rolling moves the onset but does not remove it, so a weak onset cue may remain.
