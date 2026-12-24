# 0004 Trim edges, drop clips under 1 s, length-matched sampling

**Status:** accepted

**Context.** In ASVspoof, real clips start with more silence (0.79 s vs 0.49 s), and fakes are 3 times more often under 2 s. Real clips are 1 in 9. Dropping every clip under 2 s would have removed about 40% of the real clips.

**Decision.** Trim leading and trailing silence (`librosa.effects.trim`, top_db 40). Drop clips under 1 s after trimming, and loop clips of 1-2 s to 2 s. In every epoch, sample as many fakes as there are real windows, matched by trimmed length and spread evenly over the attack systems. Rejected alternatives: dropping only short fakes (creates a "short means real" cue), zero padding, class weights, permanent undersampling.

**Consequences.** Length, looping and edge silence no longer separate the classes: looped and full clips score alike in every run since. The app applies the same trimming and looping, so training and inference match.
