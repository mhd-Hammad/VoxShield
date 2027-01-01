# Novelty check: Urdu dataset shortcut audit

Date: 1 Jan 2027. Goal: has anyone already reported the shortcuts we found in the Urdu datasets (`07-urdu-shortcut-audit.md`)?

## Closest prior work (full text searched)

| Paper | What it audits | Urdu datasets? | Features used | Link |
|---|---|---|---|---|
| Müller et al., "Right for the Wrong Reasons" (AAAI 2027) | 20 corpora, 2.9M files. Non-English: CFAD (Mandarin), ArA-DF-2026 (Arabic), HAV-DF (Hindi) | **No** ("Urdu", "CSALT", "MSS" and "IndicSynth" each have 0 hits in the full text) | Duration, silence (WebRTC VAD), integrated loudness (LUFS), transcript content | [arXiv 2612.07089](https://arxiv.org/abs/2612.07089) |
| Stanek et al., "Ethical and Technical Limits of Deepfake Speech Datasets" (2026) | 39 datasets: documentation, demographics, languages, bona fide sources | **No** (0 hits) | Metadata only, no acoustic shortcut measurement | [arXiv 2606.10911](https://arxiv.org/abs/2606.10911) |
| Müller et al. 2021, "Speech is Silver, Silence is Golden" | ASVspoof 2019 silence | No | Silence | [arXiv 2106.12914](https://arxiv.org/abs/2106.12914) |
| Smeu et al., CVPR 2025 | Audio-visual datasets, leading silence | No | Silence | [CVPR open access](https://openaccess.thecvf.com/content/CVPR2025/html/Smeu_Circumventing_Shortcuts_in_Audio-visual_Deepfake_Detection_Datasets_with_Unsupervised_Learning_CVPR_2025_paper.html) |
| Munir et al. 2024 (the CSALT paper, full text) | Its own dataset | — | Does not mention level normalization, padding or sample-rate differences | [ACL Anthology](https://aclanthology.org/2024.findings-acl.861/) |

## Comparison of effect sizes

| Corpus | Best single trivial feature | EER of that feature alone |
|---|---|---|
| FakeOrReal (Müller 2026, Table 1) | content | 9.6% |
| MLAAD + M-AILABS (Müller 2026, Table 1) | silence | 2.9% (the strongest of their 20) |
| **CSALT Urdu (ours)** | **peak level** | AUC 0.995 (EER about 1–2%); a trivial classifier gets **EER 0.0%** on held-out speakers |
| **MSS Urdu (ours, sample)** | several | a trivial classifier gets **EER 0.7%** (speaker-disjoint) |

## What looks new
1. **The first shortcut audit of Urdu (and Pakistani-language) deepfake datasets.** None of the 20 audited corpora is Urdu.
2. **Shortcut types the AAAI audit doesn't measure:**
   - **Peak normalization:** fakes at 0 dBFS, real around −11 dBFS. They measure LUFS loudness, not peak.
   - **Sample-rate mismatch by class:** Tacotron 20 kHz vs real 16 kHz.
   - **Fixed padding:** about 0.6 s of trailing silence on VITS.
3. **A shortcut at least as strong as the strongest in the AAAI audit.** The CSALT trivial classifier reaches 0% EER on held-out speakers.
4. **Our pilot adds a detector-side finding.** A strong SSL detector (AntiDeepfake) barely changes after normalization, while simple models exploit the cues. So the risk is mainly to the simple-model results published on Urdu (MFCC / CNN, 95–99% accuracy).

## Verdict: OPEN (medium-high confidence)
- **Risks:**
  - Papers that cite neither CSALT nor MSS were only searched by keyword.
  - The MIMER group might note this in a later paper.

## Missing piece for a complete study
We have shown that the shortcuts exist, and that one strong detector ignores them. We have **not** shown that they hurt a model trained on the data. The next experiment:
- train a simple detector (for example the VoxShield ResNet18 head, or LFCC + logistic regression) on CSALT **original** vs CSALT **normalized**;
- test on an independent Urdu set (MSS sample, speaker-disjoint) and on normalized CSALT.

If the model trained on the original data falls apart when the shortcut is removed, that is the causal evidence. It's CPU-feasible because the features are small.
