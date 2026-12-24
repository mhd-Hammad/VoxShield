# 0008 Attention pooling over windows

**Status:** accepted

**Context.** A clip's verdict was a fixed rule: the mean of its 3 highest window scores. That rule misses partly faked notes and gives no clip-level explanation. A plain LSTM was considered, but almost every training clip is 1-3 windows long, so window order carries little information.

**Decision.** Train a small head on run 4's 512-number window embeddings, with run 4 frozen: attention pooling (Ilse et al. 2018) plus a weighted mean and standard deviation (Okabe et al. 2018), 66,818 parameters. Train on bags of windows from one speaker: real, fake, or partly fake. Use 3 seeds, and choose the layer on validation bags. Keep the top-3 rule as a switch (`VOX_AGG=top3`).

**Consequences.** On partly fake validation bags, EER fell from 19.63% to 5.50%, and 94% of the weight went to the fake windows. The app shows the attention weight of every window. On fully fake real-world audio it matches the top-3 rule (In-the-Wild 32.66% vs 31.80%). The partly fake bags combine windows from different recordings, so truly spliced recordings were not tested.
