# Landscape sweep: audio deepfake detection

Method: BTAJI Crew Research Lab, Session 3, Prompt 1 (landscape sweep), run by hand with web search.
Date: 31 Dec 2026.

**How to read this file**
- "Verified" means I opened the paper's record this session: the arXiv API returned the title, date and abstract, or the ACL Anthology page loaded. It does not mean I read the full paper.
- Problem, contribution and limitation come from abstracts only. Limitations are the scope the abstract states, not weaknesses found by reading the paper. Read the PDF before citing any of them.
- Audit: 75 papers found / 73 opened and verified / 2 moved to the unverified list.

---

## Output 1: main table, grouped by sub-theme

### A. Surveys, benchmarks and toolkits

| # | Title | First author | Year | Venue | Problem | Contribution | Limitation (from abstract) | Link |
|---|---|---|---|---|---|---|---|---|
| A1 | A Survey on Speech Deepfake Detection | Li | 2024 | ACM Computing Surveys | No full map of the field | Survey of methods, datasets and challenges | Pre-2025; misses SSL-era benchmarks | [2404.13914](https://arxiv.org/abs/2404.13914) |
| A2 | A Comprehensive Survey with Critical Analysis for Deepfake Speech Detection | Pham | 2024 | Computer Science Review | Surveys list techniques without analysis | Survey with critical analysis | Survey; no new experiments | [2409.15180](https://arxiv.org/abs/2409.15180) |
| A3 | Does Audio Deepfake Detection Generalize? | Müller | 2022 | Interspeech 2022 | Unclear why detectors work; unknown real-world transfer | In-the-Wild dataset (37.9 h, celebrities and politicians) | English only | [2203.16263](https://arxiv.org/abs/2203.16263) |
| A4 | Speech DF Arena | Dowerah | 2025 | arXiv | No standard benchmark | Leaderboard and toolkit across 14 datasets | Language coverage not stated in abstract | [2509.02859](https://arxiv.org/abs/2509.02859) |
| A5 | AUDDT: A Unified Benchmark Toolkit | Zhu | 2025 | arXiv | Benchmarks use few datasets | Reviews 31 datasets; open toolkit | Evaluates existing data only | [2509.21597](https://arxiv.org/abs/2509.21597) |
| A6 | AASIST4: A Large-Scale Study across Foundation Models, Data and Benchmarks | Borodin | 2026 | Tech report | Detectors break on new generators, languages, channels | W2V-BERT 2.0 + AASIST on 26,000 h, 42 corpora; pooled EER 4.05% on 15 tests; Arena with 76 systems on 34 datasets | Remaining hard cases: unseen generator families, adversarial filtering, commercial voices | [2612.23279](https://arxiv.org/abs/2612.23279) |
| A7 | Bona fide Cross Testing Reveals Weak Spot | Kwok | 2025 | Interspeech 2025 | Pooled EER over-weights big synthesizers; bona fide speech lacks diversity | Cross-testing with nine bona fide speech types, 150+ synthesizers | Bona fide languages not stated in abstract | [2509.09204](https://arxiv.org/abs/2509.09204) |
| A8 | Harder or Different? | Müller | 2024 | arXiv | Why detectors fail to generalize | Separates "harder" vs "different" test data | — | [2406.03512](https://arxiv.org/abs/2406.03512) |
| A9 | Why Speech Deepfake Detectors Won't Generalize | Berisha | 2025 | arXiv | Open-world deployment shifts | Position on limits of detection | Position paper | [2509.20405](https://arxiv.org/abs/2509.20405) |
| A10 | TwinShift | Hong | 2025 | ICASSP 2026 (submitted) | Generalization when generator and speaker both change | Benchmark from six synthesizers with disjoint speakers | — | [2510.23096](https://arxiv.org/abs/2510.23096) |
| A11 | AUDETER | Wang | 2025 | arXiv | Need large open-world data | 4,500+ h from 11 TTS and 10 vocoders | Language coverage not stated | [2509.04345](https://arxiv.org/abs/2509.04345) |

### B. Front-ends and training methods

| # | Title | First author | Year | Venue | Problem | Contribution | Limitation (from abstract) | Link |
|---|---|---|---|---|---|---|---|---|
| B1 | Unmasking Deepfakes: Augmentations and Feature Variability | Rimon | 2025 | arXiv | Robust detection on ASVspoof 5 | SSL + augmentations; EER 4.08%, 2.71% fused | ASVspoof 5 only | [2501.05545](https://arxiv.org/abs/2501.05545) |
| B2 | MoLEx: Mixture of LoRA Experts | Pan | 2025 | arXiv | Full SSL fine-tuning is costly | LoRA + mixture-of-experts router | — | [2509.09175](https://arxiv.org/abs/2509.09175) |
| B3 | Post-training for Deepfake Speech Detection | Ge | 2025 | arXiv | Generalization to unseen deepfakes | Post-training SSL models | — | [2506.21090](https://arxiv.org/abs/2506.21090) |
| B4 | AASIST2: Short Utterance Anti-Spoofing | Zhang | 2023 | ICASSP | Performance drops on short utterances | AASIST2 for variable length | — | [2309.08279](https://arxiv.org/abs/2309.08279) |
| B5 | Multiple Instance Learning for Interpretable Frame-Dependent Detection | Roselló | 2026 | TIFS (submitted) | Utterance score hides which frames decide | MIL with per-frame scores; locality enforced with same-speaker partial bags | Trained on ASVspoof 2019 | [2612.07309](https://arxiv.org/abs/2612.07309) |
| B6 | When Normality Shifts: Multi-Level WavLM | Niekurzak | 2026 | OWAD @ ICDM 2026 | Attack-specific shortcuts | Bona-fide-only normality model; 8.45% EER on ASVspoof 2019 | Drops to 22.12% under 2021 DF shift | [2611.11465](https://arxiv.org/abs/2611.11465) |

### C. Robustness: codecs, channels, noise

| # | Title | First author | Year | Venue | Problem | Contribution | Limitation (from abstract) | Link |
|---|---|---|---|---|---|---|---|---|
| C1 | Measuring Robustness under Real-World Corruption | Li | 2025 | arXiv | Corruptions hurt detection | 10 models × 18 corruption types; compression and neural codecs hurt most | Language coverage not stated | [2503.17577](https://arxiv.org/abs/2503.17577) |
| C2 | Benchmarking ADD Robustness in Real-world Communication | Shi | 2025 | EUSIPCO 2025 | Codec and channel degradation | Communication-channel benchmark | — | [2504.12423](https://arxiv.org/abs/2504.12423) |
| C3 | Neural Audio Codec for Robust ADD | Kim | 2026 | arXiv | Low-bitrate coding effects | Errors rise at lower rates; asymmetric failures by codec | — | [2609.39651](https://arxiv.org/abs/2609.39651) |
| C4 | Exposing and Mitigating Neural Codec Vulnerabilities | Abdullah | 2026 | arXiv | Detectors built for vocoders | ANC-Spoof dataset; compressed bona fide often called fake | — | [2610.07216](https://arxiv.org/abs/2610.07216) |
| C5 | Which Acoustic Features Survive Compression? | Sukhdeve | 2026 | arXiv | Degradation after compression | Small formant feature set degrades 5.9 pp vs 14 pp | Small feature set | [2611.13258](https://arxiv.org/abs/2611.13258) |
| C6 | How to Label Resynthesized Audio | Xiao | 2026 | ICASSP 2026 | Codec-resynthesized audio label ambiguity | ASVspoof 5 extension | — | [2602.16343](https://arxiv.org/abs/2602.16343) |
| C7 | Training against Worst-Case Filters | Alavi | 2026 | arXiv | Filter robustness | Worst-case filter training gains and costs | — | [2611.28718](https://arxiv.org/abs/2611.28718) |
| C8 | RealComm | Wang | 2026 | arXiv | Real call channels | Benchmark and adaptation over real channels | — | [2610.27459](https://arxiv.org/abs/2610.27459) |
| C9 | Audio Deepfake Detection at the First Greeting: "Hi!" | Shi | 2026 | ICASSP 2026 | Ultra-short inputs under degradation | 0.5–2.0 s detection | — | [2601.19573](https://arxiv.org/abs/2601.19573) |
| C10 | Fake Speech Wild | Xie | 2025 | arXiv | Social-media audio | 254 h from four platforms; 3.54% avg EER after augmentation | Languages not stated in abstract | [2508.10559](https://arxiv.org/abs/2508.10559) |
| C11 | Perturbed Public Voices (P²V) | Gao | 2025 | arXiv | Robustness to perturbations | 22 detectors lose 43% performance | — | [2508.10949](https://arxiv.org/abs/2508.10949) |
| C12 | What Counts as Real? | Bokkahalli Satish | 2026 | SLT 2026 (submitted) | Benign processing confuses labels | Factorizes source authenticity vs processing status | — | [2603.14033](https://arxiv.org/abs/2603.14033) |

### D. Shortcuts, bias and evaluation protocol

| # | Title | First author | Year | Venue | Problem | Contribution | Limitation (from abstract) | Link |
|---|---|---|---|---|---|---|---|---|
| D1 | Speech is Silver, Silence is Golden | Müller | 2021 | arXiv | Silence correlates with label in ASVspoof | Silence-only model: EER 15.1%; RawNet2 3.6% → 15.5% after trimming | ASVspoof only | [2106.12914](https://arxiv.org/abs/2106.12914) |
| D2 | Beyond Silence: Bias Analysis | Shim | 2024 | Interspeech 2024 workshop | Class-wise bias beyond silence | Loss analysis, asymmetric interventions | ASVspoof only | [2406.17246](https://arxiv.org/abs/2406.17246) |
| D3 | Right for the Wrong Reasons | Müller | 2026 | AAAI 2027 | Trivial shortcuts in corpora | Audit of 20 corpora (2.9M files); commercial detector false positives 2.1% → 20.1% when cut to 1 s | — | [2612.07089](https://arxiv.org/abs/2612.07089) |
| D4 | Intervention-Based Shortcut Diagnosis | Rubio | 2026 | Odyssey 2026 | Which properties a model exploits | Causal intervention framework | One model family; ASVspoof only | [2607.03150](https://arxiv.org/abs/2607.03150) |
| D5 | Beyond Silence: Duration and Input Padding | Tovarek | 2026 | arXiv | Padding exposed by class | Non-speech share alone: 3.6% EER vs 4.7% best of 14 CMs | English corpus | [2612.14852](https://arxiv.org/abs/2612.14852) |
| D6 | Speaker-Invariant Representation Learning | Dao | 2026 | arXiv | Speaker identity leakage | Gradient reversal + VIB; 25.7% relative EER reduction over nine datasets | — | [2606.08678](https://arxiv.org/abs/2606.08678) |
| D7 | Probing Speaker Identity Sensitivity | Dar | 2026 | IJCB 2026 | Speaker reliance | Identity Sensitivity Score; predicts errors with AUC up to 0.954 | Two detectors, two datasets | [2607.21820](https://arxiv.org/abs/2607.21820) |
| D8 | What You Train Is What You Get: Gender Bias | Fursule | 2026 | IEEE T-Rel (under review) | Group disparities | Gender composition predicts bias; calibration leaves EER gap unchanged | ASVspoof 5 only | [2607.09891](https://arxiv.org/abs/2607.09891) |
| D9 | When EER Hides Deployment Failure | Zhou | 2026 | arXiv | EER uses an oracle threshold | SSL-AASIST: 0.21% in-domain EER, 39.5% HTER on In-the-Wild at transferred threshold | One detector | [2606.21584](https://arxiv.org/abs/2606.21584) |
| D10 | ASVspoof2019 vs ASVspoof5 | Weizman | 2025 | Interspeech 2025 | Dataset condition shift | 2019 mismatches attacks only; 5 mismatches bona fide too | — | [2505.15911](https://arxiv.org/abs/2505.15911) |

### E. Multilingual and low-resource languages (focus area)

| # | Title | First author | Year | Venue | Problem | Contribution | Limitation (from abstract) | Link |
|---|---|---|---|---|---|---|---|---|
| E1 | MLAAD: Multi-Language Audio Anti-Spoofing Dataset | Müller | 2024 | IJCNN 2024 | Datasets are English-centric | v12: 242 TTS models, 1,565.7 h, 82 languages | Synthetic only; uneven per language (see Output 4) | [2401.09512](https://arxiv.org/abs/2401.09512) |
| E2 | Are audio DeepFake detection models polyglots? | Marek | 2024 | arXiv | English-trained models on other languages | Multilingual benchmark; target-language data matters | — | [2412.17924](https://arxiv.org/abs/2412.17924) |
| E3 | Quantifying and Reducing Language Mismatch | Liu | 2024 | SLT 2024 | Language mismatch effects | ACCENT TTS data expansion; 12 languages; >15% reduction | — | [2409.08346](https://arxiv.org/abs/2409.08346) |
| E4 | When Spoof Detectors Travel: 66 Languages (LRLspoof) | Borodin | 2026 | Interspeech 2026 | Cross-lingual spoof detection | 2,732 h, 24 TTS, 66 languages; rejection varies by language | Spoof-only, no bona fide; no Urdu, Punjabi, Pashto, Sindhi or Saraiki (checked dataset card) | [2603.02364](https://arxiv.org/abs/2603.02364) |
| E5 | Language Orthogonalization for Zero-Shot Cross-Lingual ADD | Kim | 2026 | ICASSP 2027 (submitted) | SSL encodes language structure | Ridge map removes language-ID variation; gains larger for distant languages | Six languages | [2609.16458](https://arxiv.org/abs/2609.16458) |
| E6 | Segmented vs Contextual Phoneme Encoding | Nallaguntla | 2026 | arXiv | Cross-language cues | Contextual phoneme encoding wins; trained on 3, tested on 5 unseen | MLAAD only | [2611.35283](https://arxiv.org/abs/2611.35283) |
| E7 | Why Do Detectors Fail Out-of-Distribution? Mechanistic analysis | Umar | 2026 | arXiv | Cause of OOD failure | SAE features; "representation deficit"; English, Urdu, Arabic, German | Generators: Bark, XTTS v1.1, XTTS v2 | [2612.06349](https://arxiv.org/abs/2612.06349) |
| E8 | ML-ITW: Multilingual In-the-Wild Benchmark | Li | 2026 | ICASSP 2027 (submitted) | Real-world multilingual conditions | 14 languages, seven platforms, 180 public figures, 28.39 h | Language list not checked | [2603.05852](https://arxiv.org/abs/2603.05852) |
| E9 | SEA-Spoof | Wu | 2025 | arXiv | South-East Asian languages sparse | 300+ h real and fake: Tamil, Hindi, Thai, Indonesian, Malay, Vietnamese | No Pakistani languages | [2509.19865](https://arxiv.org/abs/2509.19865) |
| E10 | HAV-DF: Hindi Audio-Video Deepfake Dataset | Kaur | 2024 | arXiv | Hindi deepfakes | Hindi audio-video dataset | Audio-visual | [2411.15457](https://arxiv.org/abs/2411.15457) |
| E11 | Tell me Habibi, is it Real or Fake? (ArEnAV) | Kuckreja | 2025 | arXiv | Code-switching | Arabic-English audio-visual dataset, 765 h | Arabic only | [2505.22581](https://arxiv.org/abs/2505.22581) |
| E12 | Deepfake Defense: Specialized Urdu Deepfake Audio Dataset | Munir et al. | 2024 | Findings of ACL 2024 | No Urdu deepfake data | Urdu dataset with Tacotron and VITS fakes | Two older TTS systems | [ACL Anthology](https://aclanthology.org/2024.findings-acl.861/) |
| E13 | IndicSynth | Sharma et al. | 2025 | ACL 2025 | Indian languages lack data | 4,000+ h synthetic, 12 languages incl. Urdu and Punjabi | Generators: XTTS v2, VITS, FreeVC24; synthetic only | [ACL Anthology](https://aclanthology.org/2025.acl-long.1070/) |
| E14 | Multilingual Source Tracing of Speech Deepfakes | Xuan | 2025 | SPSC 2025 | Source tracing across languages | First multilingual source-tracing benchmark | — | [2508.04143](https://arxiv.org/abs/2508.04143) |
| E15 | Deepfake Speech Detection in German | Skryjová | 2026 | arXiv | Bona fide source differences | Bona fide diversity and threshold choice matter | German only | [2612.25574](https://arxiv.org/abs/2612.25574) |

### F. Partial fakes and explainability

| # | Title | First author | Year | Venue | Problem | Contribution | Limitation | Link |
|---|---|---|---|---|---|---|---|---|
| F1 | What Does an Audio Deepfake Detector Focus on? | Grinberg | 2025 | ICASSP 2025 | Which time regions drive decisions | Compares Grad-CAM and SHAP with faithfulness metrics | — | [2501.13887](https://arxiv.org/abs/2501.13887) |
| F2 | How Do CMs Detect Partially Spoofed Audio? | Liu | 2024 | Interspeech 2024 | Partial-spoof cues | Detectors focus on transition regions | — | [2406.02483](https://arxiv.org/abs/2406.02483) |
| F3 | Splicing Artifacts in Partially Fake Speech | Negroni | 2024 | ASVspoof 5 Workshop | Dataset bias from concatenation | Splicing alone: EER 6.16% (PartialSpoof), 7.36% (HAD) | — | [2408.13784](https://arxiv.org/abs/2408.13784) |
| F4 | Robust Localization of Partially Fake Speech | Luong | 2025 | APSIPA 2025 | Real-world utility of localization | Metrics and OOD evaluation | — | [2507.03468](https://arxiv.org/abs/2507.03468) |

### G. Source tracing, continual learning, efficiency

| # | Title | First author | Year | Venue | Link |
|---|---|---|---|---|---|
| G1 | STOPA: Systematic Variation for Open-Set Source Tracing | Firc | 2025 | Interspeech 2025 | [2505.19644](https://arxiv.org/abs/2505.19644) |
| G2 | Open-Set Source Tracing of Audio Deepfake Systems | Klein | 2025 | Interspeech 2025 | [2507.06470](https://arxiv.org/abs/2507.06470) |
| G3 | Advancing Zero-Shot Open-Set Source Tracing | Chhibber | 2025 | Odyssey 2026 | [2509.24674](https://arxiv.org/abs/2509.24674) |
| G4 | Continual ADD via Universal Adversarial Perturbation | Li | 2025 | arXiv | [2511.19974](https://arxiv.org/abs/2511.19974) |
| G5 | Rehearsal with Auxiliary-Informed Sampling | Febrinanto | 2025 | Interspeech 2025 | [2505.24486](https://arxiv.org/abs/2505.24486) |
| G6 | Evolving Benchmark for Continual Learning | Zhang | 2024 | arXiv | [2405.08596](https://arxiv.org/abs/2405.08596) |
| G7 | RF-Prompt for Continual ADD | Xie | 2026 | arXiv | [2609.37586](https://arxiv.org/abs/2609.37586) |
| G8 | Detecting Audio Deepfakes on the Edge (browser plugin) | Pascu | 2026 | arXiv | [2606.30780](https://arxiv.org/abs/2606.30780) |
| G9 | Task-Aware Joint Pruning and Distillation | He | 2026 | Interspeech 2026 | [2610.05264](https://arxiv.org/abs/2610.05264) |
| G10 | Can External Sources Help the Knowledge Cut-off Issue? | Wang | 2025 | WIFS 2026 | [2509.21728](https://arxiv.org/abs/2509.21728) |

Not analyzed yet (verified, not summarized above): ASVspoof 5 data paper [2502.08857](https://arxiv.org/abs/2502.08857).

---

## Output 2: competitions and benchmarks

| Name | Year | Host / venue | Task | Status (31 Dec 2026) | Link |
|---|---|---|---|---|---|
| ASVspoof 5 | 2024–25 | ASVspoof / TASLP | Speech deepfake and SASV | Closed; data on Zenodo | [2601.03944](https://arxiv.org/abs/2601.03944) |
| RADAR 2026 | 2026 | APSIPA | Detection under media transformations (en, zh, ja, vi) | Closed; data on Zenodo | [2605.09568](https://arxiv.org/abs/2605.09568) |
| AT-ADD | 2026 | ACM MM | Speech and all-type audio | Closed | [2608.14249](https://arxiv.org/abs/2608.14249) |
| ESDD2 | 2026 | ICME | Component-level speech and sound | Closed | [2606.10791](https://arxiv.org/abs/2606.10791) |
| ArA-DF 2026 | 2026 | ArabicNLP @ EMNLP | Arabic dialects and robustness | Closed; labels public | [site](https://huggingface.co/spaces/ArabicSpeech/ara-df-2026) |
| RTC-SDD 2027 | 2026 | ICASSP 2027 | Real-time communication | Closed (final submissions 16 Nov 2026) | [ICASSP page](https://2027.ieeeicassp.org/sp-grand-challenges/) |
| Speech Anti-Spoofing Arena | ongoing | lab260 / Hugging Face | Open leaderboard | Open | [README](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/README) |

Scores are not listed because I didn't read the official results pages this session.

---

## Output 3: sub-themes map (paper counts in this file)

| Sub-theme | Papers | Crowded or thin |
|---|---|---|
| Robustness: codecs, channels, noise | 12 | Crowded |
| Shortcuts, bias, evaluation protocol | 10 | Crowded and growing fast in 2026 |
| Surveys, benchmarks, toolkits | 11 | Crowded |
| Multilingual / low-resource | 15 | Busy for big languages; thin for Pakistani languages |
| Front-ends and training | 6 | Crowded (most papers in the field are here; underrepresented in this sweep) |
| Partial fakes, explainability | 4 | Moderate |
| Source tracing, continual, efficiency | 10 | Moderate |

Key datasets: ASVspoof 2019 / 5, In-the-Wild, MLAAD, LRLspoof, ML-ITW, IndicSynth, SEA-Spoof, CSALT Urdu.
Beginner tooling: Speech DF Arena, AUDDT, Speech Anti-Spoofing Arena (`speech-spoof-bench`).

---

## Output 4: negative space

### What I checked directly (dataset cards and file listings, opened 31 Dec 2026)

| Resource | Urdu | Punjabi | Pashto | Sindhi | Saraiki | Note |
|---|---|---|---|---|---|---|
| MLAAD v12 (82 languages) | Yes, **2 TTS systems** (Edge-TTS, drama-3) | Yes, 1 TTS system | No | No | No | Hindi has 11 TTS systems |
| LRLspoof (66 languages) | No | No | No | No | No | Has Hindi, Gujarati, Marathi, Nepali, Rajasthani |
| IndicSynth (12 languages) | Yes | Yes | No | No | No | XTTS v2, VITS, FreeVC24; synthetic only |
| CSALT Urdu (ACL Findings 2024) | Yes | — | — | — | — | Tacotron and VITS only |
| SEA-Spoof | No | No | No | No | No | — |

### Candidate gaps

**Gap 1. Pakistani languages: few, older generators, no bona fide stress tests.** Confidence: medium-high.
- *Directly read:* the table above. Urdu fakes in public data come from 2–3 TTS families per dataset (Tacotron, VITS, XTTS v2, FreeVC24, Edge-TTS, drama-3). LRLspoof, the biggest low-resource benchmark, has none of the five languages. I found no anti-spoofing data for Pashto, Sindhi or Saraiki.
- *Inferring:* no published test of Urdu detection against modern zero-shot voice cloning delivered the way Pakistanis actually receive it, as WhatsApp voice notes. I haven't searched exhaustively.
- Grandma Test form: *Everyone tests Urdu deepfake detection on fakes from two or three older TTS systems in clean audio, but nobody has tested it against modern voice cloning sent as compressed voice notes, because no such Urdu benchmark exists.*
- Saraiki variant: *Saraiki has tens of millions of speakers and no anti-spoofing data at all.* A search snippet suggests Saraiki TTS training data exists (Mozilla Data Collective, 23.1 h), which would make building fakes feasible. Unverified.

**Gap 2. Language × channel interaction.** Confidence: medium.
- *Directly read:* multilingual papers (E2–E9) mostly test clean audio, and codec papers (C1–C8) don't state their languages in the abstracts. ML-ITW (E8) combines languages and platforms, so this is partly taken.
- *Inferring:* nobody has measured whether codec damage hurts low-resource languages more than English. Needs full-text checks of C1, C3, C8 and E8.

**Gap 3. The bona fide side in low-resource languages.** Confidence: medium.
- *Directly read:* LRLspoof is spoof-only, and IndicSynth is synthetic-only. So false positives on genuine low-resource speech go unmeasured in those datasets.
- *Inferring:* genuine Urdu or Saraiki speech recorded on cheap phones may be flagged as fake. That would match VoxShield's own finding that real phone-band audio gets flagged. "Bona fide cross testing" (A7) may cover part of this, which needs a full-text check.

**Gap 4. Urdu-English code-switching.** Confidence: low.
- ArEnAV (E11) covers Arabic-English. A UET Taxila paper (unverified, see below) claims an Urdu/Hindi code-switching dataset. Likely partly taken.

### Contradictions or unreplicated claims noticed
- Gender-bias paper (D8): calibration can't fix the EER gap. Threshold-transfer paper (D9): calibration methods don't change EER. Both agree with each other and with VoxShield's per-speaker result.
- Detection quality for the same "Urdu" label differs by dataset generator. No cross-dataset Urdu comparison found.

---

## Unverified (not used as evidence)

| Item | Reason |
|---|---|
| UET Taxila paper on Urdu/Hindi code-switched spoofed speech (`msplab.uettaxila.edu.pk/.../2026/06/paper.pdf`) | PDF did not load from this sandbox; snippet only |
| Mozilla Data Collective "Saraiki TTS, 23.1 h, 1 male voice" | Search snippet only |

---

## Next step (Session 3, Prompt 2)
Run the skeptical gap-validation prompt on Gap 1, in a fresh session or with a different tool, and try to prove it is already done before committing.
