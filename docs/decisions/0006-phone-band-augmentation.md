# 0006 Phone-band augmentation

**Status:** accepted

**Context.** The run 3 checkpoint called all six real 8 kHz phone clips fake (0.62-0.78). Band-limiting real clips to 8 kHz raised their score by up to 0.29. Real phone audio rolls off from about 3 kHz with a soft edge, while the earlier low-pass cut hard at 4 kHz or above, on 30% of windows.

**Decision.** Low-pass 50% of training windows in both classes: half at phone band (3-4 kHz), half at 4-7.5 kHz, each with a soft 200-1000 Hz edge. Validate on a phone-band copy as well, and choose the epoch on pooled clean and phone EER.

**Consequences.** Real phone clips 18/18. Band-limiting now moves real scores by at most 0.03. ASVspoof eval EER on the phone copy fell from 36.07% (run 2) to 23.02%. Probe AUC rose from 0.69 to 0.86.
