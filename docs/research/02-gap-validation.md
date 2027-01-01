# Gap validation: Gap 1 (Urdu / Pakistani languages)

Method: BTAJI Crew Research Lab, Session 3, Prompt 2 (skeptical reviewer). The job was to prove Gap 1 is already done.
Date: 31 Dec 2026. Input: Gap 1 from `01-landscape-sweep.md`.

## The gap as submitted
*Everyone tests Urdu deepfake detection on fakes from two or three older TTS systems in clean audio, but nobody has tested it against modern voice cloning sent as compressed voice notes, because no such Urdu benchmark exists.*

## Verdict: PARTIALLY taken

The generator half of the gap is already covered: modern Urdu fakes exist, including voice conversion and zero-shot TTS. The channel half (compression and real transmission) is still open as far as I can find, along with the languages that have no data at all (Saraiki, Pashto, Sindhi).

## Evidence table

| Paper / resource | Date | Link | Closeness | Quote or source of the fact | What they did vs what Gap 1 wants |
|---|---|---|---|---|---|
| MSS: A Multilingual Spoofed Speech Dataset with Code-Switching (Hamza et al., UET Taxila + Glasgow) | CBMI 2025 (Oct 2025) | [DOI 10.1109/CBMI66578.2025.11339326](https://doi.org/10.1109/CBMI66578.2025.11339326); [Kaggle Urdu subset](https://www.kaggle.com/datasets/mssdataset/mss-urdu) | **PARTIAL** (closest) | Kaggle card, opened through the Kaggle API: spoofing methods "FreeVC, Diff-HierVC, HierSpeech++, KNN-VC, SeedVC"; Urdu eval split 5,431 bona fide / 59,500 spoofed, 35 speakers | Modern Urdu **voice conversion** with bona fide speech and code-switching. **Kills the "only older TTS" half of the gap.** Paper full text not read, so I can't say whether it tests compression. |
| Why Do Audio Deepfake Detectors Fail OOD? (Umar et al., COMSATS) | Nov 2026 | [arXiv 2612.06349](https://arxiv.org/abs/2612.06349) | **PARTIAL** | Abstract: "four languages (English, Urdu, Arabic, and German), and three synthesis architectures (Bark, XTTS-v1.1, and XTTS-v2)" | Urdu with **zero-shot TTS** fakes. Full text searched: no compression or channel conditions tested. |
| IndicSynth (Sharma et al.) | ACL 2025 | [ACL Anthology](https://aclanthology.org/2025.acl-long.1070/) | **PARTIAL** | GitHub README lists generative models "xtts_v2 / vits / freevc24"; dataset card lists `ur` and `pa` | Urdu and Punjabi fakes from XTTS v2 (zero-shot cloning). Synthetic only, clean. |
| Deepfake Defense: Urdu Deepfake Audio Dataset (Munir et al., LUMS) | Findings of ACL 2024 | [ACL Anthology](https://aclanthology.org/2024.findings-acl.861/) | ADJACENT | Abstract: "Evaluation with AASIST-L model shows EERs of 0.495 and 0.524" | Tacotron and VITS only, clean. Useful motivation: the detector was at chance on Urdu. |
| MLAAD v12 | 2024–26 | [arXiv 2401.09512](https://arxiv.org/abs/2401.09512) | ADJACENT | HF file listing `fake/ur`: Edge-TTS, drama-3 (2 systems); Hindi has 11 | Synthetic only, clean. |
| ML-ITW (Li et al.) | Mar 2026 | [arXiv 2603.05852](https://arxiv.org/abs/2603.05852) | ADJACENT | Full text lists languages: English, Chinese, Japanese, German, Portuguese, Korean, Spanish, Turkish, Hindi, Russian, French, Hungarian, Ukrainian, Hebrew | In-the-wild **platform** audio, but **no Urdu**. |
| RADAR 2026 challenge | 2026 | [arXiv 2605.09568](https://arxiv.org/abs/2605.09568) | ADJACENT | Challenge site: evaluation speech in English, Mandarin, Japanese and Vietnamese | Media transformations (codecs, resampling, noise), **no Urdu**. |
| LRLspoof (66 languages) | Interspeech 2026 | [arXiv 2603.02364](https://arxiv.org/abs/2603.02364) | ADJACENT | Dataset card language list has no `ur`, `pa`, `ps`, `sd` or `skr` | Spoof-only, no Pakistani languages. |
| DeepFakeX (Salman et al., FAST Karachi) | Jun 2026 | [MDPI Data 11(6):141](https://www.mdpi.com/2306-5729/11/6/141) | ADJACENT | Abstract: "The dataset includes videos in both English and Urdu"; 800 videos | Audio-visual, 800 videos, encoded H.264 MP4. Not a speech anti-spoofing benchmark. |
| Codec and channel robustness papers (C1–C8 in the sweep) | 2025–26 | see `01-landscape-sweep.md` | ADJACENT | Full-text search of 2503.17577, 2504.12423, 2610.27459 for "Urdu" found 0 hits | Channel effects studied, but not on Urdu. |
| AASIST4 (26,000 h, 42 corpora) | Dec 2026 | [arXiv 2612.23279](https://arxiv.org/abs/2612.23279) | ADJACENT | Full-text search for "Urdu", "CSALT", "MSS" and "Pakistan": 0 hits | The largest training mix found doesn't mention Urdu. |

### Leads to check (not used as evidence)
1. **MSS full paper (CBMI 2025).** The IEEE page didn't load and Crossref has no abstract. It could include compression or channel conditions. **This is the biggest risk to the rewritten gap.** Ask the authors (contacts are on the Kaggle card) or get the PDF through a library.
2. **UET Taxila PDF** (`msplab.uettaxila.edu.pk/.../2026/06/paper.pdf`). Unreachable from this sandbox. Its snippet describes Urdu/Hindi data with code-switching into English. It is probably an MSS extension from the same lab, and might add channel conditions.
3. **NUML journal paper (2023)** on Urdu deepfakes made with the Real-Time Voice Cloning tool ([link](https://nijec.numl.edu.pk/index.php/nijec/article/download/37/54)). Not opened. Probably adjacent (older cloning, clean).
4. **Saraiki bona fide or TTS data** (Mozilla Data Collective snippet: "Saraiki TTS, 23.1 h"). Not verified.

## The closest paper
**MSS (Hamza et al., CBMI 2025)** has bona fide and spoofed Urdu, Hindi and English speech, with five modern voice-conversion systems and code-switching. A study under Gap 1 would still differ if MSS does not test transmission channels:
- WhatsApp/Opus voice notes and phone or VoIP codecs, applied to both real and fake Urdu speech;
- false alarms on genuine Urdu speech after compression.

This must be confirmed by reading the MSS paper.

## Rewritten gap (narrowed to survive the near-misses)
*Urdu deepfake detection has been benchmarked on clean audio from TTS (Tacotron, VITS, XTTS v2, Bark, Edge-TTS) and modern voice conversion (MSS: FreeVC, kNN-VC, SeedVC and others). But nobody has measured how detectors behave on Urdu speech after the channels it actually travels through, such as WhatsApp/Opus voice notes and phone codecs, for both real and fake speech. That's because existing Urdu sets are clean, and the channel and in-the-wild benchmarks (ML-ITW, RADAR) don't include Urdu.*

## Nearby angle still open
**Saraiki, Pashto and Sindhi have no anti-spoofing data at all** in anything I found. Voice-conversion systems like kNN-VC and SeedVC work across languages, so fakes could be built from genuine Saraiki speech. This is a dataset contribution, not an evaluation one, and needs a source of genuine Saraiki recordings.

## Audit
11 resources checked as evidence (all opened), 4 leads not opened. No DIRECT match found.

---

# Round 2 (31 Dec 2026): resolving the MSS lead and searching citing papers

**Method**
- Got the MSS abstract from Semantic Scholar (by DOI).
- Found the MSS journal version on the University of Glasgow repository.
- Listed papers citing MSS and papers citing Munir 2024, through the Semantic Scholar citations API, and read their abstracts.
- Full texts are still unread: the Elsevier accepted version is embargoed until Oct 2027, and the IEEE papers are paywalled.

## New evidence

| Paper | Venue | Link | Closeness | What the abstract says | Channel / codec tested? |
|---|---|---|---|---|---|
| MSS: Multilingual Spoofed Speech Dataset (Hamza et al.) | CBMI 2025 | [DOI](https://doi.org/10.1109/CBMI66578.2025.11339326) | PARTIAL | 472,486 utterances, 154 speakers; Urdu/Hindi bona fide with code-switching; voice-conversion spoofs; WavSpeech-AASIST (wav2vec + UniSpeech) | Not mentioned |
| Multilingual code-switched spoofed speech detection using SSL models (Ilyas et al.) | Eng. Appl. of AI 184(2), 2026 | [Glasgow eprints](https://eprints.gla.ac.uk/396724/) | PARTIAL | MSS journal version; EER 0.38% / 0.99% / 2.46% on ASVspoof 2019 LA / 2021 LA / 2021 DF; multilingual training improves code-switched robustness | Only through ASVspoof 2021 LA (English telephony). Not on Urdu |
| On the Vulnerability of ADD to Adversarial Attacks in Code-Switched Urdu (Ilyas et al.) | IBCAST 2026 | [DOI](https://doi.org/10.1109/IBCAST71075.2026.11762257) | PARTIAL (robustness) | FGSM, PGD, C&W, DeepFool attacks on MSS-Urdu; noise, pitch and time-stretch augmentation as a defense | Adversarial perturbations only, no codecs |
| Deepfake Audio Detection in Low-Resource Languages: A Case Study of Urdu | IEEE Access, 2026 | [DOI](https://doi.org/10.1109/ACCESS.2026.3654621) | PARTIAL (robustness) | First structured Urdu benchmark; LCNN, CNN-LSTM, Whisper; EER as low as 0.50%; robustness under noise, pitch, tempo | Noise, pitch, tempo only. No codecs |
| Deepfake Audio Detection for Urdu Language Using DNNs (URFV dataset) | IEEE Access, 2025 | [DOI](https://doi.org/10.1109/ACCESS.2025.3571293) | ADJACENT | Real audio from YouTube podcasts, fakes from RVC voice conversion; 125 speakers; accuracy up to 98.89% | No |
| Spoof-Aware Cross-Lingual Speaker Recognition (VeriVoice-V1) | IBCAST 2026 | [DOI](https://doi.org/10.1109/IBCAST71075.2026.11761771); [dataset](https://ieee-dataport.org/documents/verivoice-v1-dataset) | ADJACENT | Urdu-English speaker verification; 80 speakers × 7 clips per language; voice-conversion spoofs; ASV degrades on Urdu | No |
| Deepfake Urdu Audio Detection using Spectral Features | INMIC 2024 | [DOI](https://doi.org/10.1109/INMIC64792.2024.11004326) | ADJACENT | CNNs on spectrograms of the Munir dataset | No |

## Who is active in this space
- **The MIMER project (EPSRC EP/Y002288/1), led by Ahmed Zoha (University of Glasgow) with UET Taxila and a fintech partner,** produced MSS, the EAAI journal paper, VeriVoice-V1 and both IBCAST papers.
  - Project period: Jun 2024 to 31 Dec 2026. *(Dates come from the IEEE DataPort grant line, a Glasgow eprint and a search snippet of UK Parliament written evidence DID0007. The Parliament page returned 403, so it is a lead.)*
  - The Parliament snippet says MIMER found that spoof detectors "lose accuracy when recording conditions change". That suggests the group may be studying channel effects. **Their published abstracts don't show it yet.**

## Updated verdict: still PARTIALLY taken, and narrower
- **Urdu robustness is no longer untouched.** Noise, pitch, tempo [IEEE Access 2026] and adversarial attacks [IBCAST 2026] have been tested.
- **Still not found in any abstract:**
  1. codec and transmission conditions (Opus, AMR-WB, SILK, packet loss, a real WhatsApp round-trip) on Urdu;
  2. a matched English-vs-Urdu comparison under identical channels;
  3. false alarms on compressed genuine Urdu speech at a transferred threshold.
- **Scoop risk is real.** MIMER has the data, the people and a stated interest in recording conditions.

### Rewritten gap (round 2)
*Urdu deepfake detection has been benchmarked on clean audio and under noise, pitch, tempo and adversarial perturbations. But no study measures it after the codecs and messaging channels Urdu audio actually passes through (Opus voice notes, AMR-WB and SILK calls, packet loss), against a matched English control and on both real and fake speech, because all Urdu robustness tests so far are signal-level perturbations, not transmission.*

### A new angle (hypothesis, not checked)
- URFV takes real Urdu audio from **YouTube** (already compressed by YouTube) and fakes from RVC. If the fakes were saved without that compression, codec history may separate real from fake.
- That is the same kind of shortcut found in FoR during the VoxShield work (MP3-origin fakes).
- Testing it needs the URFV files. It would be a **dataset-audit** contribution that uses your existing shortcut experience.

## Remaining leads (not opened)
1. UK Parliament written evidence DID0007 (403 from this sandbox): what exactly "recording conditions" means.
2. Full texts of the EAAI 2026 and IEEE Access 2026 papers: their robustness sections may include codecs not named in the abstracts.
3. "Lightweight MFCC-EffNet for Spoofing Detection in Low-Resource South Asian Languages": no abstract or venue in Semantic Scholar.
4. Papers that cite neither MSS nor Munir 2024 were not covered by the citation search.

## Practical options this opens
- **A. Contact MIMER.** The group is active, nearby (UET Taxila) and the project is ending. A collaboration or a data request may beat competing with them.
- **B. Move fast on the narrow gap** (codecs × Urdu × English control) before MIMER publishes something similar.
- **C. Take the URFV audit angle** (codec-history shortcut). It's smaller, but closer to your proven skills.
