# Decision records

One file per significant design decision: its context, the decision and its consequences.

| # | Decision | Stage |
|---|---|---|
| [0001](0001-keras-resnet18.md) | ResNet18 in Keras, no Audio Spectrogram Transformer | baseline |
| [0002](0002-opus-augmentation.md) | Opus 24 kbps on 40% of clips, test set in two versions | baseline |
| [0003](0003-add-asvspoof.md) | Add ASVspoof 2019 LA to break the speaker shortcut | run 3 |
| [0004](0004-trimming-and-length-matching.md) | Trim edges, drop clips under 1 s, length-matched sampling | run 3 |
| [0005](0005-noise-floor-and-time-shift.md) | Noise floor and random time shift | run 3 |
| [0006](0006-phone-band-augmentation.md) | Phone-band augmentation | run 4 |
| [0007](0007-threshold-from-validation.md) | Temperature and threshold from validation only | final model |
| [0008](0008-attention-pooling.md) | Attention pooling over windows | final model |
