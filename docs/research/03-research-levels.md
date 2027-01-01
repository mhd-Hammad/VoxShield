# From motivation to methodology: the nine levels

Method: the nine-level literature map from BTAJI Crew Research Lab, Session 2 (Zulqarnain Ali's walkthrough), combined with the Session 3 sweep and validation.
Inputs: `01-landscape-sweep.md` (73 verified papers) and `02-gap-validation.md` (verdict PARTIAL, rewritten gap).
Date: 31 Dec 2026.

**Evidence rules used here**
- Every claim cites a source whose page I opened. `[A3]`-style codes point to rows in `01-landscape-sweep.md`. New sources added in this file have full links.
- Most summaries come from abstracts. Where I read the full text, the entry says "full text".
- News and industry sources are marked *(news)*. They support motivation only, never a technical claim.
- "Not found" means not found in my searches, not proven absent.

---

## Level 1: Research motivation

### 1.1 Interest: voice cloning is a real, growing threat that people can't detect by ear
- **People can't tell by ear.**
  - Munir et al. (Findings of ACL 2024, full text) ran a human study on Urdu clips. They found an AUC of 0.63, meaning "approximately 1 in 3 fake audio samples are regarded as real". [E12]
  - Ali et al. (Interspeech 2025) report a human misclassification rate of 61.9% on public-figure deepfakes. [link](https://www.isca-archive.org/interspeech_2025/ali25_interspeech.html)
- **Scams are happening.**
  - McAfee's 2023 survey of 7,054 people in seven countries found that 1 in 4 adults had experienced or knew someone hit by an AI voice scam *(news; McAfee's page blocks automated access, open it in a browser to check)*.
  - In Pakistan, the NCCIA warned the public about AI voice-cloning scams in which callers pose as relatives and ask for urgent transfers. *(news)* [PhoneWorld](https://www.phoneworld.com.pk/nccia-warns-pakistanis-ai-voice-cloning-scams-cyber-safety/)

### 1.2 Specific domain: low-resource languages are under-served, and Urdu is one of them
- **Urdu is under-resourced in speech technology in general.**
  - The UrduSpeech corpus paper says Urdu, "despite 230 million speakers", is "critically under-resourced in speech technology". [arXiv 2605.17846](https://arxiv.org/abs/2605.17846)
  - A survey of Urdu ASR attributes the lag to limited speech data, text resources and research tools. [arXiv 2411.14493](https://arxiv.org/abs/2411.14493)
- **Deepfake detection is English-centric.**
  - IndicSynth notes that most available datasets are English or Chinese. [E13]
  - "Are audio DeepFake detection models polyglots?" shows that limiting training to English hurts other languages. [E2]
- **Measured imbalance.** I counted this myself from the dataset file listings:
  - MLAAD v12 has 2 TTS systems for Urdu, against 11 for Hindi.
  - LRLspoof's 66 languages include no Urdu, Punjabi, Pashto, Sindhi or Saraiki. [E1, E4]

### 1.3 Motivation: two research lines meet in one real-world use case
- **Line A, multilingual detection.**
  - Language is "an independent source of domain shift". [E4]
  - Detectors degrade on unseen languages. [E2, E3, E5, E9]
- **Line B, channel robustness.**
  - Codecs and transmission degrade detection. [C1, C2, C8]
  - Compressed genuine speech is often called fake. [C4]
- **Synergy.** Urdu speakers receive audio mostly through messaging apps and phone calls, so both lines apply at once. The literature studies each line separately.
  - Multilingual benchmarks test clean audio, or leave Urdu out: ML-ITW has 14 languages without Urdu, from its full text [E8].
  - Channel benchmarks test English or other big languages: ADD-C builds on ASVspoof [C2]; RADAR uses English, Mandarin, Japanese and Vietnamese.

---

## Level 2: Search strategy by category

| Code | Category | Focus | Representative papers (verified) |
|---|---|---|---|
| 2.1 | Audio deepfake detection overview | Where the field stands: SSL front-ends plus graph back-ends dominate | Li 2024 [A1], Pham 2024 [A2], AASIST4 2026 [A6] |
| 2.2 | Multilingual / low-resource detection | Language as a domain shift | Marek 2024 [E2], Liu 2024 [E3], Borodin 2026 [E4], Kim 2026 [E5], Umar 2026 [E7], Wu 2025 [E9] |
| 2.3 | Channel and codec robustness | Distribution mismatch from transmission | Shi 2025 [C2], Li 2025 [C1], RealComm 2026 [C8], Abdullah 2026 [C4], Kim 2026 [C3], ASVspoof 2021 ([arXiv 2210.02437](https://arxiv.org/abs/2210.02437)) |
| 2.4 | Self-supervised front-ends | Representations that transfer across languages | XLS-R ([arXiv 2111.09296](https://arxiv.org/abs/2111.09296)), WavLM ([arXiv 2110.13900](https://arxiv.org/abs/2110.13900)), Tak 2022 wav2vec 2.0 + AASIST ([arXiv 2202.12233](https://arxiv.org/abs/2202.12233)) |
| 2.5 | Robustness training | Augmentation for channels | RawBoost ([arXiv 2111.04433](https://arxiv.org/abs/2111.04433)), Cohen 2021 compression and channel augmentation ([arXiv 2110.10491](https://arxiv.org/abs/2110.10491)), Shi 2025 data augmentation [C2] |
| 2.6 | Evaluation protocol | Deployment-faithful metrics | Zhou 2026 threshold transfer [D9], Kwok 2025 bona fide cross-testing [A7], Fursule 2026 [D8], Müller 2026 shortcuts [D3] |
| 2.7 | Urdu resources | What data exists | Munir 2024 [E12], MSS 2025 (see `02-gap-validation.md`), IndicSynth [E13], MLAAD-ur [E1], UrduSpeech ([arXiv 2605.17846](https://arxiv.org/abs/2605.17846)) |

**Why each category is needed**
- **2.2 and 2.3** are the two lines in 1.3.
- **2.4** chooses the detectors, since multilingual SSL models are the strongest starting point.
- **2.5** gives the fix to test.
- **2.6** decides what "works" means in deployment.
- **2.7** tells us whether the study is feasible without new recordings.

---

## Levels 3–4: Paper selection and extraction

### Four core papers (one per pillar)

**Munir et al. 2024: Urdu deepfake dataset** (Findings of ACL 2024, full text) [E12]
- *Selection:* the first peer-reviewed Urdu deepfake corpus.
- *Problem:* no Urdu deepfake data.
- *Finding:* AASIST-L gives EER 0.495 (VITS) and 0.524 (Tacotron), which is chance level. Humans reach AUC 0.63.
- *Lesson:* English-trained detectors fail on Urdu, and Urdu needs its own evaluation. The authors list two TTS methods, a gender imbalance, and logical-access only as their own limitations.

**Umar et al. 2026: mechanistic OOD analysis across languages** (arXiv, full text) [E7]
- *Selection:* the only analysis found of a modern SSL detector on Urdu.
- *Problem:* why detectors fail out of distribution.
- *Finding:* the WavLM detector on clean Urdu reaches EER 1.00% with a 12.7% false-negative rate (Table 1). Failures come from a "representation deficit".
- *Lesson:* clean Urdu is close to solved by SSL detectors. The open question is what happens after degradation. The paper tests no codec or channel conditions (full-text search).

**Shi et al. 2025: ADD-C communication benchmark** (EUSIPCO 2025, full text) [C2]
- *Selection:* the clearest channel-simulation protocol.
- *Problem:* codecs and packet loss degrade detection.
- *Finding:* six codecs (AMR-WB, EVS, IVAS, Opus, Speex, SILK) and five packet-loss rates (0–20%) cause "a significant decline in robustness" for GMM, LCNN and AASIST. Their augmentation strategy helps.
- *Lesson:* a reusable channel bank. It was never applied to a low-resource language.

**Borodin et al. 2026: LRLspoof, 66 languages** (Interspeech 2026) [E4]
- *Selection:* the largest low-resource benchmark.
- *Problem:* cross-lingual spoof detection.
- *Finding:* spoof rejection varies a lot by language. Language is an independent domain shift. Thresholds are transferred from pooled external benchmarks.
- *Lesson:* use threshold transfer, not oracle EER. But it is spoof-only, so false alarms on real speech go unmeasured, and it has no Pakistani languages.

### Extraction table (14 columns from the session notes)

| Ref key | Title (short) | Authors | Year | Research theme | Mind-map level | Purpose of reading | Questions we wanted answered | Knowledge extracted | Figure to remember | Table to remember | Main limitation | Gap revealed | Methodology component influenced |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Munir2024 | Urdu deepfake dataset | Munir, Sajjad, Raza, et al. | 2024 | Urdu data | L1.1, L2.7, L3 | Prove Urdu data scarcity and detector failure | Do English detectors work on Urdu? | AASIST-L near chance; humans AUC 0.63 | ROC of human study | EER per speaker and attack | 2 TTS, gender imbalance, clean only | No channel conditions | C1 test set |
| Hamza2025 (MSS) | Multilingual Spoofed Speech | Hamza, Ilyas, Mir, Javed, Yousaf, Zoha | 2025 | Urdu data | L2.7, L7 | Closest competitor | Is modern Urdu cloning covered? | 5 VC systems, Urdu/Hindi/English, code-switching | — (full text not read) | Kaggle split counts | Unknown (not read) | Possibly channel | C1 test set |
| Umar2026 | Mechanistic OOD analysis | Umar, …, Zia, Iqbal | 2026 | Multilingual | L3, L6 | Is clean Urdu solved? | How does an SSL detector do on Urdu? | EER 1.00% on clean Urdu | SAE feature activations | Table 1 baseline per language | No channel conditions | Urdu × channel | C4 detector panel |
| Shi2025 | ADD-C | Shi et al. | 2025 | Channel robustness | L2.3, L3 | Borrow a channel protocol | Which codecs and loss rates? | 6 codecs × 5 PLRs | Fig. 1 EER/AUC/F1 vs condition | Table I codec bitrates | English source data | Not tested cross-lingually | C2 channel bank, C6 augmentation |
| Borodin2026 | LRLspoof | Borodin et al. | 2026 | Multilingual | L2.2, L3 | Prove language is a domain shift | Does language alone shift scores? | Rejection varies by language | Per-language SRR | — | Spoof-only; no Pakistani languages | Bona fide side unmeasured | C5 protocol |
| Li2026 (ML-ITW) | Multilingual in-the-wild | Li et al. | 2026 | Multilingual × platform | L1.3, L7 | Closest multilingual-channel work | Does it include Urdu? | 14 languages, 7 platforms; no Urdu | — | Table 2 per-platform counts | No Urdu; no controlled codec sweep | Urdu × channel | C2, C3 |
| Zhou2026 | EER hides deployment failure | Zhou et al. | 2026 | Evaluation | L2.6, L6 | Pick the metric | Does EER predict deployment? | 0.21% EER in-domain, 39.5% HTER transferred | — | HTER table | One detector | — | C5 protocol |
| Abdullah2026 | Neural codec vulnerabilities | Abdullah, Khan, Malik | 2026 | Channel robustness | L6 | Bona fide side of codecs | Is compressed real speech flagged? | Compressed bona fide often called fake | — | — | Language not stated | Bona fide × language | C5 per-class errors |
| Tak2022 | wav2vec 2.0 + augmentation | Tak et al. | 2022 | SSL front-end | L2.4, L5 | Standard strong baseline | Which detector to use? | SSL + RawBoost: ~90% relative gain | — | — | English data | — | C4, C6 |
| Liu2024 | Language mismatch (ACCENT) | Liu et al. | 2024 | Multilingual | L2.2 | Matched-language comparison | How to quantify language mismatch? | 12 languages; >15% reduction | — | — | Clean audio | Language × channel | C3 English control |
| Kwok2025 | Bona fide cross-testing | Kwok et al. | 2025 | Evaluation | L2.6 | Real-speech diversity | Does bona fide type matter? | 9 bona fide types change EER | — | — | Languages not stated | Low-resource bona fide | C5 |
| Cohen2021 | Data augmentation study | Cohen et al. | 2021 | Robustness training | L2.5 | Augmentation recipe | Does codec augmentation help? | Compression and channel augmentation for ASVspoof 2021 | — | — | English | Cross-lingual transfer | C6 |

Rows with "—" in the figure and table columns still need the full paper read before they can be filled.

---

## Level 5: Intellectual pathway connections

1. **Tak 2022 (wav2vec 2.0 + AASIST) → AASIST4 2026 [A6] → Umar 2026 [E7].** The SSL detector line. It became the standard detector, scaled to 42 corpora, and was finally tested on Urdu. It is clean only.
2. **ASVspoof 2021 (codec and transmission conditions) → Shi 2025 ADD-C [C2] → RealComm 2026 [C8].** The channel line. It moved from challenge conditions to real codec banks and then real calls. English and big languages only.
3. **MLAAD [E1] → Marek 2024 [E2] → Borodin 2026 LRLspoof [E4].** The multilingual line. It grew to 66 languages, but Pakistani languages dropped out at the largest scale.
4. **Munir 2024 [E12] → MSS 2025 → Umar 2026 [E7].** The Urdu line. It moved from data, to modern voice conversion, to SSL analysis. It never touched channels.
5. **Zhou 2026 [D9] + Kwok 2025 [A7] → our evaluation.** The protocol line. Report operating-point errors and real-speech diversity, not just EER.

The study sits where lines 2 and 4 cross, and it uses line 5's protocol.

---

## Level 6: Evidence-based findings

| Finding | Support |
|---|---|
| **F1. Language is an independent domain shift for detectors.** | Borodin 2026 [E4]; Marek 2024 [E2]; Liu 2024 [E3]; Wu 2025 SEA-Spoof [E9] |
| **F2. Codecs and channels degrade detection, and compressed genuine speech is often called fake.** | Shi 2025 [C2]; Li 2025 [C1]; Abdullah 2026 [C4]; Kim 2026 [C3] |
| **F3. Multilingual SSL front-ends transfer best.** | Tak 2022; AASIST4 [A6] ("the front-end matters most"); XLS-R |
| **F4. EER hides deployment failure; operating-point metrics are needed.** | Zhou 2026 [D9]; Fursule 2026 [D8]; LRLspoof uses threshold transfer [E4] |
| **F5. Clean Urdu is close to solved by SSL detectors, while English-trained lightweight detectors are at chance.** | Umar 2026 Table 1: EER 1.00% [E7]; Munir 2024: EER ~0.5 for AASIST-L [E12] |
| **F6. Codec augmentation helps on English data.** | Shi 2025 [C2]; RawBoost; Cohen 2021 |

F5 and F6 together lead straight to the question of whether those gains survive the channel for Urdu.

---

## Levels 7–8: Gap discovery and research-question lineage

| Gap | Exposed by | Research question |
|---|---|---|
| **G1. No evaluation of Urdu detection after real transmission channels.** | Munir 2024, Umar 2026 (clean only); ML-ITW, RADAR (no Urdu); Shi 2025 (English) | **RQ1.** How much do detectors degrade on real and fake Urdu speech after WhatsApp-style Opus and telephone codecs, compared with English under identical conditions? |
| **G2. False alarms on compressed genuine speech are unmeasured for low-resource languages.** | Borodin 2026 (spoof-only); IndicSynth (synthetic only); Abdullah 2026 (English) | **RQ2.** At a threshold transferred from clean data, are compressed genuine Urdu recordings flagged as fake more often than English ones? |
| **G3. Channel-robustness training has never been tested across languages.** | Shi 2025, RawBoost, Cohen 2021 (all English) | **RQ3.** Does codec augmentation learned on English data transfer to Urdu, or does it need Urdu channel data? |
| **G4. Saraiki, Pashto and Sindhi have no anti-spoofing data.** | MLAAD, LRLspoof, IndicSynth language lists | **RQ4 (future work).** Can language-agnostic voice conversion (kNN-VC, SeedVC) build a usable Saraiki benchmark from genuine recordings? |

**Lineage.** RQ1 measures the problem. RQ2 measures the harm to genuine users. RQ3 tests a fix. RQ4 extends to languages with no data.

**Hypotheses** (each one can be shown wrong)
- H1: EER degrades more for Urdu than for English under the same codec.
- H2: Real-speech false alarms rise more for Urdu than for English after compression.
- H3: English-only codec augmentation recovers less of the gap for Urdu than Urdu-inclusive augmentation.

---

## Level 9: Literature-inspired methodology

| Component | Inspired by | RQ addressed |
|---|---|---|
| **C1. Urdu evaluation set** (real: CSALT bona fide, MSS bona fide, UrduSpeech; fake: CSALT Tacotron/VITS, MSS voice conversion, IndicSynth XTTS v2, MLAAD-ur Edge-TTS/drama-3) | Munir 2024, Hamza 2025, Sharma 2025, Müller 2024 | RQ1, RQ2 |
| **C2. Channel bank:** Opus at messaging bitrates, AMR-WB, SILK, 0–20% packet loss, plus a small real WhatsApp round-trip subset | Shi 2025 ADD-C, ASVspoof 2021, RealComm 2026 | RQ1, RQ2 |
| **C3. Matched English control** (same codecs on ASVspoof 2019 / In-the-Wild) | Liu 2024, Borodin 2026 | RQ1 |
| **C4. Detector panel:** VoxShield ResNet18 (baseline), wav2vec 2.0-AASIST, a public AASIST4 checkpoint, a WavLM detector | Tak 2022, Borodin 2026 AASIST4, Umar 2026 | RQ1 |
| **C5. Evaluation protocol:** EER, plus HTER and per-class errors at a threshold transferred from clean data, sliced per codec and per language | Zhou 2026, Kwok 2025, Fursule 2026 | RQ2 |
| **C6. Augmentation transfer:** RawBoost + codec augmentation trained on English only vs English + Urdu | Tak RawBoost, Shi 2025, Cohen 2021 | RQ3 |

### Pipeline (steps)
1. Collect the C1 sources and check their licenses (MLAAD and IndicSynth are CC BY-NC; CSALT's license isn't stated on its card).
2. Split by speaker so no voice is in both training and test (Session 4 leakage rule).
3. Build the English control set at the same size and duration.
4. Smoke test: one clip, one codec, one detector (Session 4–5 habit).
5. Apply the C2 channel bank to every clip, both real and fake.
6. Score with every C4 detector, frozen, with no training. This can run on CPU but slowly.
7. Fix thresholds on clean English data and transfer them (C5).
8. Report EER, HTER and per-class errors per language × codec (RQ1, RQ2).
9. Baseline ladder (Session 5): VoxShield ResNet18 → wav2vec 2.0-AASIST → AASIST4.
10. Fine-tune with C6 augmentation variants. **This step needs a GPU.**
11. Ablation: augmentation off, English-only, English + Urdu (RQ3).
12. Save all scores and tables, and write the per-slice results into the paper template.

### Open risks
- **MSS full text unread.** If it tests channels, G1 narrows to "real WhatsApp round-trip and English-matched comparison".
- **Real WhatsApp settings.** The exact Opus parameters WhatsApp uses are not documented in anything I verified. A real round-trip subset is safer than guessing.
- **Licenses.** CSALT's license isn't stated, and MLAAD and IndicSynth are non-commercial. That's fine for research, but must be stated.
- **Compute.** Steps 1–9 are inference only. Step 10 needs a GPU, which this sandbox doesn't have.
