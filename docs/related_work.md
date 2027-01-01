# Related work: shortcuts in audio deepfake detection

Status: draft. Based on abstracts and introductions found by web search, not full reads. Verify every claim and number against the paper before citing.

## 1. Papers on shortcuts

| Paper | What it shows | Datasets / models | Overlap with VoxShield |
|---|---|---|---|
| [Müller et al., "Speech is Silver, Silence is Golden" (2021)](https://arxiv.org/html/2106.12914) | Bona fide clips have longer leading and trailing silence than spoofs in ASVspoof 2019. A model trained only on leading-silence duration reaches EER 15.1%. RawNet2 EER rises from 3.6% to 15.5% when silence is trimmed. | ASVspoof 2019 LA; FCNN, ResNet, LSTM, CNN-GRU, RawNet2 | Same silence shortcut in ASVspoof. VoxShield trims edge silence too. |
| [Shim et al., "Beyond Silence" (2024)](https://arxiv.org/html/2406.17246) | Bona fide training loss is much lower than spoof loss, which suggests a shortcut on the bona fide class. Uses asymmetric interventions (one class, one phase). | ASVspoof 2019; RawBoost | Related to the class asymmetry VoxShield saw (real phone clips called fake). |
| [Müller et al., "Right for the Wrong Reasons" (AAAI 2027)](https://arxiv.org/abs/2612.07089) | Audit of 20 corpora (2.9M files): duration, silence, loudness and spoken content each predict the label. AASIST, TCM-ADD and Nes2Net show higher false positives when bona fide test speech is truncated. A commercial detector's false positives rise from 2.1% to 20.1% when audio is cut from 4 s to 1 s. | 20 corpora; AASIST, TCM-ADD, Nes2Net, one black-box detector | Covers silence, duration and loudness. Does not mention MP3 history or bandwidth in the abstract. |
| [Intervention-based shortcut diagnosis (Odyssey 2026)](https://arxiv.org/abs/2607.03150v1) | Controlled perturbations of non-speech structure, spectral content and signal energy. Non-speech interventions cause the largest shifts. | ASVspoof datasets; XLS-R-300M with RawGAT-ST | Same method as VoxShield's probing. Tested on one model family. |
| [Leading silence in audio-visual datasets (2024)](https://arxiv.org/html/2412.00175v2) | Leading silence nearly separates real from fake in two audio-visual datasets. | Audio-visual deepfake datasets | Different task (audio-visual). Same shortcut. |
| [Speaker-invariant learning, gradient reversal + VIB (2026)](https://arxiv.org/html/2606.08678) | Suppresses voice-identity cues. Reports a 25.7% relative EER reduction vs. an MHFA baseline over nine datasets. | Nine datasets; MHFA | Model-side fix for speaker leakage. VoxShield uses a data-side fix (same-speaker pairs). |

## 2. Papers on generalization, codecs and channels

- [Müller et al., "Does Audio Deepfake Detection Generalize?" (Interspeech 2022)](https://arxiv.org/abs/2203.16263): introduces In-the-Wild. Reports degradation of up to one thousand percent on real-world data.
- [Harder or Different? (2024)](https://arxiv.org/html/2406.03512): argues that more model capacity may not fix generalization.
- [Benchmarking ADD robustness in real-world communication (2025)](https://arxiv.org/html/2504.12423v4): codec compression and channel effects hurt generalization.
- [Exposing and mitigating neural codec vulnerabilities](https://arxiv.org/abs/2610.07216): detectors are evaluated on MP3/AAC applied separately from generation.
- [Training against worst-case filters](https://arxiv.org/html/2611.28718), [RealComm](https://arxiv.org/html/2610.27459), [Why Speech Deepfake Detectors Won't Generalize](https://arxiv.org/html/2509.20405), [Large-scale study across foundation models, data and benchmarks](https://arxiv.org/html/2612.23279v1): not read beyond the abstract.
- [ASVspoof 5 overview](https://arxiv.org/pdf/2601.03944v2): detectors degrade under adversarial attacks and neural codecs.

## 3. Partial fakes and explanations

- [What does an audio deepfake detector focus on?](https://arxiv.org/pdf/2501.13887): compares Grad-CAM and SHAP with faithfulness metrics and a partial-spoof test.
- [How do neural spoofing countermeasures detect partially spoofed audio?](https://arxiv.org/pdf/2406.02483): detectors focus on transition regions at splice points.
- [Robust localization of partially fake speech](https://arxiv.org/html/2507.03468): out-of-domain performance for partial fakes is unclear.

## 4. How much of VoxShield's findings are already published?

| VoxShield finding | Published? | Notes |
|---|---|---|
| Silence (pauses, leading silence) as a fake cue | Yes, several papers (2021, 2024, 2026) | Not novel. Cite and position against it. |
| Duration / length as a fake cue | Yes ([Right for the Wrong Reasons](https://arxiv.org/abs/2612.07089)) | Not novel. |
| Loudness as a fake cue | Yes (same paper) | Not novel. |
| Intervention-based probing | Yes ([Odyssey 2026](https://arxiv.org/abs/2607.03150v1)) | Method exists. Tested on XLS-R + RawGAT-ST only. |
| Speaker identity as a shortcut | Partly (speaker-invariant learning) | I did not find a paper on FoR source-speaker leakage. Not confirmed absent. |
| MP3 history correlated with the label (FoR) | Not found | Codec papers study robustness, not label-correlated codec history in training data. Not confirmed absent. |
| Missing high frequencies read as fake (real phone clips flagged) | Not found | Channel papers study degraded fakes and reals. I did not find one on bandwidth as a fake prior. Not confirmed absent. |
| Attention pooling for partly fake clips | Related work exists on localization | Faithfulness of attention weights vs. Grad-CAM/SHAP is a possible test. |
| Failure on modern neural TTS | Yes, widely reported | Not novel. |

## 5. Possible gaps

1. **FoR codec-history shortcut.** Quantify how MP3 history correlates with the label and how it changes detector behavior. Needs a targeted search and a controlled experiment.
2. **Bandwidth as a fake prior.** Test whether detectors treat narrowband bona fide speech as fake across several models, not only a ResNet18.
3. **Cross-model, cross-dataset intervention study.** The Odyssey paper uses one model family and ASVspoof data. A comparison across CNN and SSL models on FoR, ASVspoof 2019/5 and MLAAD would extend it.
4. **Faithful explanations for partial fakes.** Compare attention weights and Grad-CAM against the faithfulness metrics from the time-domain paper.

## 6. To do before claiming novelty

- Read the full text of the papers in section 1.
- Search for FoR-specific bias analyses and for bandwidth or narrowband false-positive studies.
- Check Google Scholar and Semantic Scholar citations of the section 1 papers for follow-ups.
