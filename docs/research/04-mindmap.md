# Research mind map (text version)

Same content as `mindmap.html`. Open the HTML file in a browser for the collapsible view. Numbers in brackets point to the reference list at the bottom.

**Urdu deepfake detection under real transmission channels**

## Level 1: Research Motivation

- **Interest: Voice cloning fools people, and scams are rising**
  - Support: Munir [1] (human AUC 0.63; 1 in 3 fakes judged real) · Ali [7] (61.9% human misclassification) · Müller [34] (real-world deepfakes break detectors)
  - News: McAfee 2023 survey, 1 in 4 adults hit by or know an AI voice scam · NCCIA Pakistan warning on voice-clone scams
- **Preliminary Lit: Urdu and low-resource languages are under-served**
  - Support: ul Haq [5] (230M speakers, critically under-resourced) · Sharif [6] (Urdu ASR survey) · Sharma [3] (datasets mostly English or Chinese) · Marek [9] (English-only training hurts) · Müller [4] (MLAAD: Urdu 2 TTS systems vs Hindi 11)
- **Motivation: Multilingual detection × channel robustness, never combined for Urdu**
  - Support: Borodin [11] (language is an independent domain shift) · Li [14] (ML-ITW: 14 languages, no Urdu) · Shi [15] (codec bank, English) · Abdullah [18] (compressed real speech called fake) · Luong [21] (RADAR: no Urdu)

## Level 2: Search Strategy by Category

- **2.1 Deepfake detection overview**
  - Focus: where the field stands, SSL front-ends + graph back-ends
  - Papers: Li [32] · Pham [33] · Borodin [25] · Müller [34]
- **2.2 Multilingual / low-resource detection**
  - Focus: language as a domain shift
  - Papers: Marek [9] · Liu [10] · Borodin [11] · Kim [12] · Wu [13]
- **2.3 Channel and codec robustness**
  - Focus: distribution mismatch from transmission
  - Papers: Shi [15] · Li [16] · Wang [17] · Abdullah [18] · Liu [20]
- **2.4 Self-supervised front-ends**
  - Focus: representations that transfer across languages
  - Papers: Tak [22] · Babu [23] · Chen [24] · Borodin [25]
- **2.5 Robustness training**
  - Focus: augmentation for channels
  - Papers: Tak [26] · Cohen [27] · Shi [15] · Alavi [35]
- **2.6 Evaluation protocol**
  - Focus: deployment-faithful metrics
  - Papers: Zhou [28] · Kwok [29] · Fursule [30] · Müller [31]
- **2.7 Urdu resources**
  - Focus: what data exists
  - Papers: Munir [1] · Hamza [2] · Sharma [3] · Müller [4] · ul Haq [5]

## Level 3 & 4: Paper Selection & Extraction

- **Munir (2024) [1]: Urdu Deepfake Dataset**
  - Selection: first peer-reviewed Urdu deepfake corpus
  - Problem: no Urdu deepfake data
  - Finding: AASIST-L EER 0.495 (VITS), 0.524 (Tacotron), chance level
  - Lesson: English-trained detectors fail on Urdu; authors list 2 TTS, gender imbalance, logical access only
- **Umar (2026) [8]: Mechanistic OOD Analysis**
  - Selection: only SSL-detector analysis on Urdu found
  - Problem: why detectors fail out of distribution
  - Finding: WavLM detector EER 1.00% on clean Urdu (Table 1); 'representation deficit'
  - Lesson: clean Urdu is near-solved; no codec or channel conditions tested
- **Shi (2025) [15]: ADD-C Communication Benchmark**
  - Selection: clearest channel-simulation protocol
  - Problem: codecs and packet loss degrade detection
  - Finding: 6 codecs (AMR-WB, EVS, IVAS, Opus, Speex, SILK) × 5 loss rates cut robustness
  - Lesson: reusable channel bank, never applied to a low-resource language
- **Borodin (2026) [11]: LRLspoof, 66 Languages**
  - Selection: largest low-resource benchmark
  - Problem: cross-lingual spoof detection
  - Finding: spoof rejection varies by language under threshold transfer
  - Lesson: use transferred thresholds; spoof-only, no Pakistani languages

## Level 5: Intellectual Pathway Connections

- **Tak (2022) [22] & Babu (2021) [23] (SSL detectors)**
  - Influenced: scaled detector AASIST4, Borodin [25] → Urdu SSL analysis, Umar [8]
- **Liu (2023) [20] (ASVspoof 2021 codec conditions)**
  - Influenced: codec bank ADD-C, Shi [15] → real calls, Wang [17] → media transforms, Luong [21]
- **Müller (2024) [4] (MLAAD)**
  - Influenced: polyglot benchmark, Marek [9] → 66-language LRLspoof, Borodin [11] → SEA-Spoof, Wu [13]
- **Munir (2024) [1] (Urdu data)**
  - Influenced: Urdu voice conversion, Hamza [2] → Urdu XTTS, Sharma [3] → Urdu SSL analysis, Umar [8]
- **Zhou (2026) [28] (threshold transfer)**
  - Influenced our protocol together with Kwok [29] and Fursule [30]

## Level 6: Evidence-Based Findings

- **Finding: Language is an independent domain shift**
  - Support: Borodin [11] · Marek [9] · Liu [10] · Wu [13]
- **Finding: Codecs degrade detection; compressed real speech gets flagged**
  - Support: Shi [15] · Li [16] · Abdullah [18] · Kim [19]
- **Finding: Multilingual SSL front-ends transfer best**
  - Support: Tak [22] · Borodin [25] · Babu [23] · Chen [24]
- **Finding: EER hides deployment failure**
  - Support: Zhou [28] · Fursule [30] · Borodin [11] · Kwok [29]
- **Finding: Clean Urdu is near-solved by SSL; lightweight English-trained detectors are at chance**
  - Support: Umar [8] (EER 1.00%) · Munir [1] (EER ~0.5) · Marek [9] (target-language data matters)
- **Finding: Codec augmentation helps on English data**
  - Support: Shi [15] · Tak [26] · Cohen [27] · Alavi [35]

## Level 7 & 8: Gap Discovery & RQ Lineage

- **Gap: No Urdu evaluation after real transmission channels**
  - Exposed by: Munir [1] · Umar [8] · Li [14] · Luong [21] · Shi [15]
  - RQ1: How much do detectors degrade on real and fake Urdu speech after Opus and phone codecs, compared with English?
- **Gap: False alarms on compressed real speech unmeasured for low-resource languages**
  - Exposed by: Borodin [11] (spoof-only) · Sharma [3] (synthetic only) · Abdullah [18] (English) · Kwok [29]
  - RQ2: At a transferred threshold, is compressed genuine Urdu flagged as fake more often than English?
- **Gap: Channel-robustness training never tested across languages**
  - Exposed by: Shi [15] · Tak [26] · Cohen [27] · Alavi [35]
  - RQ3: Does codec augmentation learned on English transfer to Urdu?
- **Gap: Saraiki, Pashto, Sindhi have no anti-spoofing data**
  - Exposed by: Müller [4] · Borodin [11] · Sharma [3] · Wu [13] (language lists)
  - RQ4 (future): Can cross-language voice conversion build a Saraiki benchmark?

## Level 9: Literature-Inspired Methodology

- **Component: Urdu Evaluation Set (C1)**
  - Inspired by: Munir [1] · Hamza [2] · Sharma [3] · Müller [4] · ul Haq [5]
  - RQ addressed: RQ1, RQ2
- **Component: Channel Bank, Opus / AMR-WB / SILK / packet loss (C2)**
  - Inspired by: Shi [15] · Liu [20] · Wang [17] · Luong [21]
  - RQ addressed: RQ1, RQ2
- **Component: Matched English Control (C3)**
  - Inspired by: Liu [10] · Borodin [11] · Müller [34] · Kim [12]
  - RQ addressed: RQ1
- **Component: Detector Panel (C4)**
  - Inspired by: Tak [22] · Borodin [25] · Umar [8] · Chen [24]
  - RQ addressed: RQ1
- **Component: Transferred-Threshold Protocol (C5)**
  - Inspired by: Zhou [28] · Kwok [29] · Fursule [30] · Borodin [11]
  - RQ addressed: RQ2
- **Component: Augmentation Transfer (C6)**
  - Inspired by: Tak [26] · Shi [15] · Cohen [27] · Alavi [35]
  - RQ addressed: RQ3

## References

1. Munir et al. (2024). Deepfake Defense: Constructing and Evaluating a Specialized Urdu Deepfake Audio Dataset. Findings of ACL. https://aclanthology.org/2024.findings-acl.861/
2. Hamza et al. (2025). MSS: A Multilingual Spoofed Speech Dataset with Code-Switching for Anti-Spoofing Measures. CBMI 2025. (Full text not read.) https://doi.org/10.1109/CBMI66578.2025.11339326
3. Sharma et al. (2025). IndicSynth: A Large-Scale Multilingual Synthetic Speech Dataset for Low-Resource Indian Languages. ACL. https://aclanthology.org/2025.acl-long.1070/
4. Müller et al. (2024). MLAAD: The Multi-Language Audio Anti-Spoofing Dataset. IJCNN. https://arxiv.org/abs/2401.09512
5. ul Haq et al. (2026). UrduSpeech: A 156-Hour Urdu Speech Corpus with 12-Dimension Paralinguistic Annotations. https://arxiv.org/abs/2605.17846
6. Sharif et al. (2024). From Statistical Methods to Pre-Trained Models: A Survey on ASR for Resource Scarce Urdu Language. https://arxiv.org/abs/2411.14493
7. Ali et al. (2025). Collecting, Curating, and Annotating Good Quality Speech Deepfake Dataset for Famous Figures. Interspeech. https://www.isca-archive.org/interspeech_2025/ali25_interspeech.html
8. Umar et al. (2026). Why Do Audio Deepfake Detectors Fail Out-of-Distribution? A Mechanistic Analysis Across Languages and Generators. https://arxiv.org/abs/2612.06349
9. Marek et al. (2024). Are audio DeepFake detection models polyglots? https://arxiv.org/abs/2412.17924
10. Liu et al. (2024). Towards Quantifying and Reducing Language Mismatch Effects in Cross-Lingual Speech Anti-Spoofing. SLT. https://arxiv.org/abs/2409.08346
11. Borodin et al. (2026). When Spoof Detectors Travel: Evaluation Across 66 Languages (LRLspoof). Interspeech. https://arxiv.org/abs/2603.02364
12. Kim et al. (2026). Language Orthogonalization for Zero-Shot Cross-Lingual Audio Deepfake Detection. https://arxiv.org/abs/2609.16458
13. Wu et al. (2025). SEA-Spoof: Bridging the Gap in Multilingual Audio Deepfake Detection for South-East Asian. https://arxiv.org/abs/2509.19865
14. Li et al. (2026). ML-ITW: A Multilingual In-the-Wild Benchmark for Speech Deepfake Detection. https://arxiv.org/abs/2603.05852
15. Shi et al. (2025). Benchmarking Audio Deepfake Detection Robustness in Real-world Communication Scenarios (ADD-C). EUSIPCO. https://arxiv.org/abs/2504.12423
16. Li et al. (2025). Measuring the Robustness of Audio Deepfake Detection under Real-World Corruption. https://arxiv.org/abs/2503.17577
17. Wang et al. (2026). RealComm: Benchmarking and Adapting Audio Deepfake Detection over Real Communication Channels. https://arxiv.org/abs/2610.27459
18. Abdullah, Khan, Malik (2026). Exposing and Mitigating Neural Codec Vulnerabilities in Audio Deepfake Detection. https://arxiv.org/abs/2610.07216
19. Kim et al. (2026). Neural Audio Codec for Robust Audio Deepfake Detection. https://arxiv.org/abs/2609.39651
20. Liu et al. (2023). ASVspoof 2021: Towards Spoofed and Deepfake Speech Detection in the Wild. IEEE/ACM TASLP. https://arxiv.org/abs/2210.02437
21. Luong et al. (2026). RADAR Challenge 2026: Robust Audio Deepfake Recognition under Media Transformations. https://arxiv.org/abs/2605.09568
22. Tak et al. (2022). Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation. Odyssey. https://arxiv.org/abs/2202.12233
23. Babu et al. (2021). XLS-R: Self-supervised Cross-lingual Speech Representation Learning at Scale. https://arxiv.org/abs/2111.09296
24. Chen et al. (2021). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. https://arxiv.org/abs/2110.13900
25. Borodin et al. (2026). AASIST4: A Large-Scale Study of Speech Deepfake Detection across Foundation Models, Data and Benchmarks. https://arxiv.org/abs/2612.23279
26. Tak et al. (2022). RawBoost: A Raw Data Boosting and Augmentation Method applied to ASV Anti-Spoofing. ICASSP. https://arxiv.org/abs/2111.04433
27. Cohen et al. (2021). A Study On Data Augmentation In Voice Anti-Spoofing. https://arxiv.org/abs/2110.10491
28. Zhou et al. (2026). When EER Hides Deployment Failure: Auditing Threshold Transfer and Unlabeled Score Calibration. https://arxiv.org/abs/2606.21584
29. Kwok et al. (2025). Bona fide Cross Testing Reveals Weak Spot in Audio Deepfake Detection Systems. Interspeech. https://arxiv.org/abs/2509.09204
30. Fursule et al. (2026). What You Train Is What You Get: Gender Bias, Training Composition, and Post-Hoc Mitigation. https://arxiv.org/abs/2607.09891
31. Müller et al. (2026). Right for the Wrong Reasons: Trivial Shortcuts in Audio Deepfake Datasets. AAAI 2027. https://arxiv.org/abs/2612.07089
32. Li et al. (2024). A Survey on Speech Deepfake Detection. ACM Computing Surveys. https://arxiv.org/abs/2404.13914
33. Pham et al. (2024). A Comprehensive Survey with Critical Analysis for Deepfake Speech Detection. Computer Science Review. https://arxiv.org/abs/2409.15180
34. Müller et al. (2022). Does Audio Deepfake Detection Generalize? Interspeech. https://arxiv.org/abs/2203.16263
35. Alavi et al. (2026). Training speech deepfake detectors against worst-case filters: Gains, Costs and Limits. https://arxiv.org/abs/2611.28718
