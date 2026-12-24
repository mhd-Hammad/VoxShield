# 0007 Temperature and threshold from validation only

**Status:** accepted

**Context.** Scores were over-confident: many errors had scores near 0 or 1. A missed fake is the costlier error. Test sets must stay independent of every choice.

**Decision.** Fit a temperature on validation scores (log-loss, every dataset and label weighted equally): T = 1.76 for run 4 windows, 1.29 for the attention layer. Pick the highest threshold that misses at most 5% of fakes in every validation group: 0.58 for the top-3 rule and 0.506 for attention. Score each test set once, after these values are fixed.

**Consequences.** The test numbers are unbiased. On unseen data the threshold does not transfer: about 36% of fakes are missed on FoR test and ASVspoof eval, while 0.7-6.6% of real clips are flagged. This is reported, not retuned.
