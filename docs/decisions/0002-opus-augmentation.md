# 0002 Opus 24 kbps on 40% of clips, test set in two versions

**Status:** accepted

**Context.** Voice notes are usually Opus-compressed. A 100-clip pilot showed that Opus at 24 kbps removes about 3 dB above 4 kHz from real clips and 2 dB from fakes. That narrows, but does not remove, the real-vs-fake gap caused by MP3 history.

**Decision.** Re-encode 40% of the training and validation clips of each class with Opus 24 kbps, using a fixed seed. Keep the test set twice: clean and fully Opus-encoded. Add random low-pass augmentation for the MP3 cue that Opus alone does not remove.

**Consequences.** Robustness to compression can be measured directly: run 2 test EER is 7.44% clean and 10.20% Opus, and 7.3% of verdicts flip. The encoder used libopus defaults (`-application audio`), which may differ from the settings real messaging apps use.
