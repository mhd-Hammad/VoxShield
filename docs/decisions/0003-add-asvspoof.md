# 0003 Add ASVspoof 2019 LA to break the speaker shortcut

**Status:** accepted

**Context.** Run 2 missed 45% of modern fakes on the probe set, against 13.6% on the FoR test set. Fakes built from FoR's own real-speech sources scored almost 0. In FoR the speaker, or the recording source, partly reveals the label.

**Decision.** Train on FoR together with ASVspoof 2019 LA, in which all 20 training speakers have both real and fake clips. Choose the model on the mean EER of FoR validation and a fixed ASVspoof dev subset.

**Consequences.** ASVspoof dev EER fell from 30.25% to 6.26%, and ASVspoof eval EER from 33.48% to 19.32% (run 4). ASVspoof brought its own artefacts, handled in 0004 and 0005, and a bandwidth shortcut, handled in 0006.
