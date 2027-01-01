# Literature review, round 3: channel papers, messaging codecs, Pakistani-language resources, access

Date: 31 Dec 2026. Method: reading and searching only (arXiv API and HTML, publisher pages, Semantic Scholar, Crossref, Zenodo, Hugging Face and Kaggle metadata APIs, web search). No experiments, no logins, no access requests.
Inputs: `01-landscape-sweep.md`, `02-gap-validation.md`, `03-research-levels.md`.

**Gap under test (round-2 wording).** Urdu deepfake detection has been benchmarked on clean audio and under noise, pitch, tempo and adversarial perturbations. No study measures it after the codecs and messaging channels Urdu audio actually passes through (Opus voice notes, AMR-WB and SILK calls, packet loss), against a matched English control and on both real and fake speech.

**Evidence rules used here**
- A source counts only if I opened its record this session. Each fact is marked **(full text)**, **(abstract)**, **(official doc)**, **(metadata)** or **(news/blog)**.
- Quotes are at most about 25 words. Everything else is paraphrased.
- News, blogs and GitHub issues support motivation or hints only. They are labelled as unofficial.
- "Not found" means not found in my searches. It does not prove absence.

---

## Summary

- **The codec half of the gap still holds.** I read the full text of all eight channel and codec papers. None evaluates Urdu or any South Asian language. They use English corpora (ASVspoof 2019/2021, In-the-Wild, FoR, WaveFake/LJSpeech, M-AILABS/MLAAD English), plus Mandarin in RealComm and Chinese platform audio in Fake Speech Wild.
- **Both IEEE Access Urdu papers are open access (CC BY 4.0), not paywalled as round 2 assumed.** I read both full texts.
  - The 2026 Urdu case study (Owais et al.) uses the CSALT/Munir data with Gaussian noise, ±1.5-semitone pitch shift and 0.9–1.1 time stretch. It applies no codec.
  - URFV (Ahmad et al. 2025) has 600/600/400 clips from YouTube podcasts with RVC fakes. It applies no codec, and I found no data-availability statement.
- **New closest paper on the channel side:** Ahmed et al., "Robust Deepfake Voice Detection Under Opus Compression…" (FAIA, Nov 2026) (abstract). They test an Opus 20 kbps channel that they checked against real WhatsApp voice-note metadata. The data is English only (LJSpeech/WaveFake), so it does not touch Urdu. It does give a citable WhatsApp-matched Opus setting.
- **Nobody cites the two Urdu papers yet.** Semantic Scholar lists 0 citing papers for Umar et al. (arXiv 2612.06349) and for the EAAI 2026 MSS journal paper. An arXiv full-text search for Urdu/Pakistani/Punjabi/Pashto with deepfake or spoofing returned only Umar et al. I found no new 2025–2026 Urdu anti-spoofing paper outside the Munir/MSS lines.
- **WhatsApp settings are only partly documented.** Meta's official Cloud API docs require Ogg/Opus, mono, for voice messages, but state no bitrate or sample rate. The 16 kHz voice-note sample rate comes from a peer-reviewed phonetics paper (Passetti et al. 2022). The 16 kbps figure comes only from unofficial sources.
- **VoLTE codec requirements are official.** GSMA IR.92 requires VoLTE phones to support AMR and AMR-WB, and EVS if super-wideband or fullband calls are offered. I found no source on which codec Pakistani operators actually negotiate.
- **Pakistani-language bona fide speech exists openly for all five target languages.** Common Voice has ur, ps, sd and skr (pa-IN is Gurmukhi). FLEURS has ur_pk, ps_af, sd_in and pa_in. A Habib University LID corpus on Zenodo has 7 Pakistani languages under CC BY 4.0.
  - Meta MMS-TTS has public checkpoints for Urdu, Punjabi (pan) and **Southern Balochi (bcc)**. I found none for Pashto, Sindhi or Saraiki.
  - I found no anti-spoofing work for Saraiki, Pashto, Sindhi, Shahmukhi Punjabi or Balochi.
- **Updated verdict: OPEN for the narrowed round-2 wording (medium confidence).** No Urdu codec or messaging-channel study was found, and no matched Urdu–English channel comparison either. The broader Gap 1 stays PARTIAL because the generator side is covered (MSS, IndicSynth, Umar). Three risks remain:
  - the MSS CBMI full text is unread (paywalled);
  - the EAAI accepted manuscript is embargoed until 3 Oct 2027;
  - the UET Taxila PDF and UK Parliament evidence DID0007 could not be opened.

---

## Task 1: full-text language check of the channel and codec papers

All rows come from the arXiv full text (HTML), opened this session. RealComm's HTML render was truncated, so I read its arXiv PDF. A keyword search for Urdu, Hindi, Punjabi, Pashto, Sindhi, Bengali, Tamil, "South Asia" and "Pakistan" returned **0 hits in all eight papers**.

| Paper | Languages / datasets | Codecs & bitrates | Bona fide also compressed? | Source | Link |
|---|---|---|---|---|---|
| Li et al., Measuring Robustness under Real-World Corruption | English only: WaveFake (six vocoders) with LJSpeech real speech; one dataset "to isolate corruption effects" | Opus 16–256 kbps; MP3 8–40 kbps; EnCodec bandwidth 1.5–24; DAC, FACodec and AudioDec at defaults; quantization 2–10 bits | Implied but not stated. The corrupted test set is scored with EER/AUROC, which needs both classes | Full text | [arXiv 2503.17577](https://arxiv.org/abs/2503.17577) |
| Shi et al., ADD-C (EUSIPCO 2025) | FoR, WaveFake+LJSpeech, MLAAD+M-AILABS, ASVspoof 2021 LA. Table II labels **all four "English"** | AMR-WB 6.6–23.85 kbps (16 kHz); EVS 5.9–128; IVAS 13.2–512; Opus 6–510; Speex-WB 2–44; SILK 6–40. Packet loss 0/1/5/10/20% | Yes. Each test condition has 500 real and 500 fake utterances | Full text | [arXiv 2504.12423](https://arxiv.org/abs/2504.12423) |
| Wang et al., RealComm | 2,800 digital utterances balanced by language: **English (Common Voice) and Mandarin (DiDiSpeech-2)** from Seed-TTS Eval. Fakes from CosyVoice2, F5-TTS, FlexiVoice, Vevo2 and others | Real mobile calls; the negotiated codec and bitrate are **not logged**. Exports are AAC 44.1/48 kHz and MP3 16 kHz. The RealComm-Aug simulation draws GSM 13 kb/s, Opus 4–30 kb/s, Speex 3.95–34.2 kb/s, G.711 and G.723.1 6.3 kb/s, plus MP3/AAC/Vorbis file coding and packet-loss masks | Yes. Bona fide and synthetic speech go through the same calls. Per-language result: EER rises after calls in both English and Mandarin | Full text (PDF) | [arXiv 2610.27459](https://arxiv.org/abs/2610.27459) |
| Kim et al., Neural Audio Codec for Robust ADD (FP-NAC) | ASVspoof 2019 LA only (English) | DAC (down to 0.5 kbps), EnCodec, X-Codec, Opus, MP3. Conventional-codec bitrates appear in figures that I did not extract | Yes. A mixed-pair protocol codes bona fide and spoof separately and finds that low-rate DAC/EnCodec mainly push bona fide toward "spoof" | Full text | [arXiv 2609.39651](https://arxiv.org/abs/2609.39651) |
| Abdullah et al., ANC-Spoof | ASVspoof 2019 LA, In-the-Wild, FoR (English). Also CodecFake+ and CDD for generalization | Seven neural codecs: BigCodec (~1 kbps), DAC, Higgs V2 tokenizer, Mimi, SNAC, SpeechTokenizer, WavTokenizer. Conventional MP3/AAC/Opus at 12k/24k/48k/96k | Yes. The full text says compression is applied "to both real and fake samples" | Full text | [arXiv 2610.07216](https://arxiv.org/abs/2610.07216) |
| Alavi et al., Worst-case filters | ASVspoof 2019 LA, ASVspoof 2021 LA subset, In-the-Wild, ASVspoof 5 dev (English) | Validation: MP3, AAC, Vorbis. Test: Opus narrowband 8 kbit/s, G.726 16 kbit/s, EnCodec 6 kbit/s on 14,710 ASVspoof 2019 LA eval utterances, plus 2021 LA telephony/VoIP | Yes. Codecs are applied to the eval set, which contains both classes | Full text | [arXiv 2611.28718](https://arxiv.org/abs/2611.28718) |
| Xie et al., Fake Speech Wild | **Chinese** speech from Bilibili, YouTube, Douyin, Ximalaya. Also ASVspoof 2019 LA, Codecfake, CFAD (Mandarin), In-the-Wild | No controlled codec sweep. Platform processing is implicit. Augmentation: MUSAN+RIR and RawBoost | Yes, implicitly. Real and fake both come from the platforms | Full text | [arXiv 2508.10559](https://arxiv.org/abs/2508.10559) |
| Shi et al., "Hi!" ultra-short detection | Training: FoR, WaveFake, LJSpeech, MLAAD-EN, M-AILABS, ASVspoof 2021 LA. Test: ADD-C (English) | The ADD-C codecs and packet-loss rates (above) | Yes, through ADD-C | Full text | [arXiv 2601.19573](https://arxiv.org/abs/2601.19573) |

**Result: confirmed.** No codec or channel paper in this set includes Urdu or any South Asian language. The only non-English languages are Mandarin (RealComm) and Chinese platform audio (FSW). RealComm is the only paper that reports a per-language breakdown under real channels.

---

## Task 2: real messaging-channel parameters

Source-quality labels:
- **OFFICIAL**: vendor or standards document.
- **PEER-REVIEWED**: published paper.
- **UNOFFICIAL**: GitHub issue, blog or news.

| Channel | Parameter | What the source says | Quality | Link |
|---|---|---|---|---|
| WhatsApp voice notes | Codec and container | Voice messages require .ogg files encoded with Opus. The supported-formats table says "OPUS codecs only; … mono input only". No bitrate or sample rate is given. This applies to the Business Cloud API, so consumer-app defaults are inferred, not stated | OFFICIAL (Meta for Developers) | [Meta docs](https://developers.facebook.com/documentation/business-messaging/whatsapp/messages/audio-messages) |
| WhatsApp voice notes | Sample rate | The authors recorded WhatsApp voice messages "at 16 kHz (i.e. the WhatsApp's default sample rate)". They state this; they do not measure it against a spec. Brazilian Portuguese, 10 speakers | PEER-REVIEWED (Speech Prosody 2022) | [Passetti et al. PDF](https://www.isca-archive.org/speechprosody_2022/passetti22_speechprosody.pdf) |
| WhatsApp voice notes | Opus 20 kbps "channel" | The authors say their Opus20 condition was checked against real WhatsApp voice-note metadata for codec, sampling rate, channels and bitrate (abstract). Exact values beyond "20" are not in the abstract | PEER-REVIEWED (FAIA vol., Nov 2026), abstract only | [DOI 10.3233/FAIA261169](https://ebooks.iospress.nl/doi/10.3233/FAIA261169) |
| WhatsApp voice notes | Bitrate ~16 kbps | A user in a Signal GitHub issue says "WhatsApp Android uses 16kbps apparently". Blogs repeat 16 kbps. A converter blog warns there is no universal 16 kHz/16 kbps spec | UNOFFICIAL | [Signal-Android #12475](https://github.com/signalapp/Signal-Android/issues/12475) |
| WhatsApp calls | Codec | Reverse-engineering of decrypted call signalling identified the audio codec as Opus (abstract). From 2015, so it may be outdated. A news summary adds "8 or 16 kHz", but I could not open the paper PDF (Cloudflare block) | PEER-REVIEWED (Digital Investigation 15, 2015), abstract via Semantic Scholar; the 8/16 kHz detail is news | [DOI 10.1016/j.diin.2015.09.002](https://doi.org/10.1016/j.diin.2015.09.002) |
| Telegram voice messages | Codec | Bot API sendVoice: audio must be an .OGG file encoded with OPUS, or .MP3/.M4A. No bitrate stated | OFFICIAL (Telegram Bot API 10.5 page) | [core.telegram.org/bots/api](https://core.telegram.org/bots/api#sendvoice) |
| Telegram calls | Codec | Not verified. The libtgvoip repository exists ("VoIP library for Telegram clients"), but I could not open its README | — | [GitHub](https://github.com/telegramdesktop/libtgvoip) |
| Signal voice notes | Codec and bitrate | A user measured with ffprobe: Android AAC ~36 kbps, iPhone AAC ~128 kbps, Desktop (Linux) MP3 ~160 kbps | UNOFFICIAL (GitHub issue, 2022) | [Signal-Android #12475](https://github.com/signalapp/Signal-Android/issues/12475) |
| Signal calls | Stack | RingRTC README: calling is "built on top of WebRTC". RFC 7874 says WebRTC endpoints must implement Opus and G.711 | OFFICIAL (README + IETF RFC) | [RingRTC](https://github.com/signalapp/ringrtc), [RFC 7874](https://www.rfc-editor.org/rfc/rfc7874) |
| VoLTE (any operator) | Mandatory codecs | IR.92 §3.2.1: the UE must support AMR (all 8 modes) and AMR-WB (all 9 modes). If super-wideband or fullband is offered, the UE must support EVS | OFFICIAL (GSMA IR.92; the file is labelled v20.0) | [GSMA IR.92 PDF](https://www.gsma.com/newsroom/wp-content/uploads/IR.92-v20.0-1.pdf) |
| HD Voice over LTE | Codec | GSMA Annex F (2016): HD Voice requires AMR-WB, or EVS in WB modes with AMR-WB support | OFFICIAL | [GSMA Annex F](https://www.gsma.com/solutions-and-impact/technologies/networks/wp-content/uploads/2013/04/Annex-F-Version-3.0.pdf) |
| Pakistan, Zong | VoLTE status | Zong launched VoLTE on 23 Oct 2023 in Karachi, Lahore, Islamabad, Rawalpindi and Peshawar. No codec named | OFFICIAL (operator press release) | [Zong press release](https://www.zong.com.pk/press-release/zong-customers-can-now-experience-unmatched-voice-quality-through-volte-voice-over-lte) |
| Pakistan, Jazz | 3G sunset | A news site cites the PTA Annual Report 2025: Jazz finished its 3G shutdown. Not opened at PTA | UNOFFICIAL (news, search snippet) | [pakera.pk](https://pakera.pk/check-phone-3g-shutdown-jazz-ufone-4g-pakistan/) |
| Pakistan, any operator | Negotiated codec and bitrate | **Not found.** No source on which AMR-WB/EVS mode Pakistani operators negotiate, or how much traffic still uses 2G AMR-NB | — | — |

**Practical reading.**
- Opus in Ogg, mono, is the documented WhatsApp and Telegram voice-note format.
- 16 kHz is the best-supported sample rate for WhatsApp notes.
- About 16–20 kbps is the likely bitrate. That figure rests on one peer-reviewed abstract and unofficial reports.
- A small real WhatsApp round-trip (record, send, export, `ffprobe`) is still the only way to confirm the settings for Pakistan. It falls outside this reading-only task.

---

## Task 3: Urdu papers not yet found

**Semantic Scholar citation queries (metadata, opened):**
- arXiv 2612.06349 (Umar et al.): **0 citing papers** returned.
- DOI 10.1016/j.engappai.2026.116398 (MSS journal version): record found, `citationCount: 0`, citations list empty.
- So no citing paper tests codecs, channels or compression.

**arXiv API searches** (Urdu+deepfake, Urdu+spoofing, Pakistani+deepfake, Punjabi+spoofing, Pashto+deepfake, Urdu+synthetic speech detection) returned only 2612.06349. Web searches found no other 2025–2026 Urdu anti-spoofing paper outside the Munir/MSS citation trees.

| Title | Venue | Year | Link | What it tests | Codecs? | Closeness |
|---|---|---|---|---|---|---|
| Deepfake Audio Detection in Low-Resource Languages: A Case Study of Urdu (Owais et al., GIKI/COMSATS) | IEEE Access 14 | 2026 | [DOI 10.1109/ACCESS.2026.3654621](https://doi.org/10.1109/ACCESS.2026.3654621) | **Full text read this round.** Uses CSALT/Munir data. Baseline, augmented (noise σ=0.005, pitch ±1.5 semitones, stretch 0.9–1.1) and an "extended" set with extra Urdu speech plus the same TTS pipelines. Models: LCNN, CNN-LSTM, Whisper | **No.** "Compression" appears only as future work on model compression | PARTIAL (already in round 2; now confirmed from full text) |
| Deepfake Audio Detection for Urdu Language Using DNNs, URFV (Ahmad et al., UET Mardan) | IEEE Access 13 | 2025 | [DOI 10.1109/ACCESS.2025.3571293](https://doi.org/10.1109/ACCESS.2025.3571293) | **Full text read.** Real audio from YouTube podcasts, 125 speakers; RVC fakes. Clip sets: 600 (5 s), 600 (10 s), 400 (15 s). Preprocessing includes noise reduction and volume normalization. MFCC classifier | **No** | ADJACENT |
| Robust Deepfake Voice Detection Under Opus Compression, Environmental Noise, and Generator Mismatch (Ahmed, Tabassum, Das, Liu) | Frontiers in AI and Applications (Intelligent Digital Forensics and Cybersecurity) | 2026 | [DOI 10.3233/FAIA261169](https://ebooks.iospress.nl/doi/10.3233/FAIA261169) | **Not Urdu.** 8,000 LJSpeech real and 8,000 WaveFake fake clips under Clean, Opus20, Babble10+Opus20 and Environment10+Opus20; Bark held out (abstract) | **Yes** (Opus 20, WhatsApp-matched) | PARTIAL for the channel half; English only |
| AudioFakeNet: A Model for Reliable Speaker Verification in Deepfake Audio (Islamia Univ. Bahawalpur / NFC IET Multan) | Algorithms 18(11):716 (MDPI) | 2025 | [MDPI](https://www.mdpi.com/1999-4893/18/11/716) | FoR training; validation on a self-collected set of 105 recordings, made fake with a pitch/formant voice-changer app (full text, partly read). Language of the self-collected set not stated in the part I read | No | ADJACENT |
| Sachai Check: Urdu audio deepfake detector (FAST-NUCES Lahore final-year project) | Hugging Face model card (grey literature) | 2026 | [HF model](https://huggingface.co/Ikhlas125/sachai-check-urdu-audio-deepfake) | XLS-R 300M on CSALT, speaker-disjoint split. Test EER 8.57%, but 32.2% of bona fide test clips called synthetic (`metrics.json`) | No robustness tables in `metrics.json` | ADJACENT (not a paper; shows the bona fide false-alarm problem on Urdu) |

The last two rows do not cite Munir 2024 or MSS in the parts I read. The two IEEE Access papers cite Munir 2024. They are listed because round 2 had read only their abstracts.

---

## Task 4: Pakistani-language resources (Saraiki, Pashto, Sindhi, Punjabi Shahmukhi, Balochi, plus Urdu where relevant)

| Resource | Languages | Type | License | Access | Source quality | Link |
|---|---|---|---|---|---|---|
| Mozilla Common Voice | ur, ps, sd, skr (Saraiki) contributable; pa-IN is Gurmukhi; bal listed but not yet contributable | Bona fide read speech (crowd) | CC0 per CV terms (search snippet only; terms page not opened) | Mozilla Data Collective account and acceptance of new terms of service, from Oct 2025 | Language list from the CV API (metadata); access rule from Mozilla's official HF README | [CV languages API](https://commonvoice.mozilla.org/api/v1/languages), [Mozilla README](https://huggingface.co/spaces/mozilla-foundation/README) |
| Pashto Common Voice paper | Pashto | Bona fide; 147 h total, 1,483 speakers; MCV23 has 82.33 validated hours | (CV) | As above | Abstract | [arXiv 2603.27021](https://arxiv.org/abs/2603.27021) |
| FLEURS | ur_pk, ps_af, sd_in, pa_in (no Saraiki or Balochi) | Bona fide read speech | CC BY 4.0 | Free, not gated | Metadata (HF API) | [google/fleurs](https://huggingface.co/datasets/google/fleurs) |
| Pakistan Multilingual Speech Corpus (Habib University) | Urdu, Punjabi, Pashto, Sindhi, Saraiki, Balochi, Kashmiri; ~35,000 clips, 8.3 GB | Bona fide, built for language ID; mixes public sources with manual collection | CC BY 4.0 | Open on Zenodo | Record page + API | [Zenodo 19323537](https://zenodo.org/records/19323537) |
| Meta MMS-TTS checkpoints | Urdu (Arabic, Devanagari, Latin scripts), Punjabi `pan`, **Southern Balochi `bcc`** (Arabic and Latin scripts). None found for Pashto, Sindhi, Saraiki or Western Punjabi `pnb` | TTS (VITS) that could generate fakes | CC BY-NC 4.0 (checked on bcc) | Free, not gated | Metadata (HF API) | [mms-tts-bcc-script_arabic](https://huggingface.co/facebook/mms-tts-bcc-script_arabic) |
| Punjabi Shahmukhi and Urdu TTS (Naseem et al., KICS UET Lahore) | Punjabi Shahmukhi, Urdu | TTS (Tacotron 1/2 + WaveGlow); new Shahmukhi speech corpus and lexicon; about 32 h male data per language | The Zenodo record holds only supplementary files (phonetic inventory, test design), CC BY 4.0 | **Corpus release not found**; probably a request to KICS | Full text | [Interspeech 2025](https://www.isca-archive.org/interspeech_2025/naseem25_interspeech.pdf), [Zenodo 15532968](https://zenodo.org/records/15532968) |
| Pashto Ghag YourTTS | Pashto, 11 speakers, 44.15 h training set (card snippet) | Multi-speaker TTS (YourTTS can clone voices) | Apache-2.0 | Free, not gated | Metadata (HF API) | [HF model](https://huggingface.co/Nasimbahar/pashto-ghag-yourtts) |
| IndicSynth | Includes Urdu and Punjabi | Synthetic only (XTTS v2, VITS, FreeVC24) | CC BY-NC 4.0 | Free, not gated | Metadata (HF API) | [vdivyasharma/IndicSynth](https://huggingface.co/datasets/vdivyasharma/IndicSynth) |
| MLAAD | Urdu (2 TTS systems), Punjabi (1) | Synthetic only | CC BY-NC 4.0 | HF gated (`auto`): login and accept conditions | Metadata (HF API) | [mueller91/MLAAD](https://huggingface.co/datasets/mueller91/MLAAD) |
| Anti-spoofing work for Saraiki, Pashto, Sindhi, Shahmukhi Punjabi, Balochi | — | — | — | — | **Not found** | — |

**Feasibility note.** Bona fide speech exists openly for all five languages, through Common Voice, FLEURS or the Zenodo LID corpus. Open TTS exists for Urdu, Punjabi, Southern Balochi and Pashto (YourTTS). Language-agnostic voice conversion (kNN-VC, SeedVC, per round 2) could cover Saraiki and Sindhi. So a first Balochi or Saraiki spoof set is technically possible without new recordings. Licenses are mixed: CC0 or CC BY for real speech, CC BY-NC for MMS.

---

## Task 5: code-switching and multilingual robustness under channels

- **VoxENES 2026** ([arXiv 2607.11706](https://arxiv.org/abs/2607.11706)): **English and Spanish only**. Abstract and full text agree. Real speech comes from LibriSpeech (1,500 clips) and VoxPopuli (1,528). The 10 post-processing conditions include MP3 64 kbps, AAC 128 kbps, 8 kHz downsampling, noise, speed and normalization.
  - The full text says "Each original synthetic sample was subjected to one post-processing operation". Bona fide audio appears **not** to be processed, so codec state may correlate with the label.
  - No code-switching.
- **GenVariSpoof** ([arXiv 2612.35993](https://arxiv.org/abs/2612.35993)): the abstract does not state the language. The full text shows **English only**: LJSpeech, plus Obama-YouTube and Obama-Audiobook from Famous Figures.
  - The variable is sampling temperature; there is no codec sweep.
  - Relevant point: a higher temperature carries more of an in-the-wild prompt's channel into autoregressive outputs (abstract).
- **RealComm** ([arXiv 2610.27459](https://arxiv.org/abs/2610.27459)): the only paper found with a per-language result under real channels.
  - English and Mandarin both degrade after calls. Which language does better depends on the detector: AASIST is better on English, DF Arena on Mandarin (full text).
  - This is the closest "language × channel" evidence, and it covers two high-resource languages.
- **SAFE challenge system** ([arXiv 2508.20983](https://arxiv.org/abs/2508.20983)): trains on 9 languages (M-AILABS languages plus Hindi from MLAAD). It is evaluated on SAFE tasks that include compression (AAC/MP3/Opus/Vorbis 16k, phone audio, neural codecs) and laundering (full text).
  - My keyword search did not find a per-language × per-codec breakdown.
- **SEA-Spoof** ([arXiv 2509.19865](https://arxiv.org/abs/2509.19865)): Tamil, Hindi, Thai, Indonesian, Malay, Vietnamese. The full text mentions codecs only in references, so no channel conditions were found.
  - **SEA-CF** ([arXiv 2606.15968](https://arxiv.org/abs/2606.15968), abstract) covers codec-*synthesized* fakes in SEA languages. That is a generator, not a channel.
- **ArEnAV** ([arXiv 2505.22581](https://arxiv.org/abs/2505.22581)): Arabic–English code-switching, audio-visual. Compression terms were not found in the HTML, which was only partly extracted (~2,000 words).
- **MSS / EAAI 2026** (round 2): Urdu/Hindi code-switching. Channel conditions appear only through ASVspoof 2021 LA (English telephony).
- **SpeechFake** ([arXiv 2507.21463](https://arxiv.org/abs/2507.21463)): 46 languages; Hindi is one of 9 primary languages. Training uses English and Chinese only. Codec appears only in passing; no channel sweep was found.

**Finding.** I found no paper that combines code-switched speech with controlled codec or channel degradation, in any language. Multilingual channel evidence is limited to English–Mandarin (RealComm) and English–Spanish with fake-only processing (VoxENES).

---

## Task 6: access audit

Categories:
- **(a)** freely downloadable;
- **(b)** free login or click-through;
- **(c)** request to authors or controlled access;
- **(d)** paywalled, subscription or embargoed.

| Resource | Type | Access | Exactly what is needed | Link |
|---|---|---|---|---|
| CSALT Urdu (Munir et al. 2024) | Dataset | a | Nothing. HF dataset not gated, 6,796 files. License not set on the card (a third-party card says CC BY-NC 4.0) | [HF](https://huggingface.co/datasets/CSALT/deepfake_detection_dataset_urdu) |
| MSS Urdu (Kaggle) | Dataset, 42.5 GB | b | Kaggle account login to download. License field "Unknown"; the card has a contact section | [Kaggle](https://www.kaggle.com/datasets/mssdataset/mss-urdu) |
| MSS CBMI 2025 paper | Paper | d | IEEE Xplore subscription or purchase (Crossref shows no open license) | [DOI](https://doi.org/10.1109/CBMI66578.2025.11339326) |
| EAAI 2026 MSS journal paper | Paper | d | Elsevier subscription. The Glasgow accepted version is "Restricted to Repository staff only until 3 October 2027" | [DOI](https://doi.org/10.1016/j.engappai.2026.116398), [Enlighten](https://eprints.gla.ac.uk/396724/) |
| URFV (IEEE Access 2025) | Paper / dataset | Paper a; data c | Paper is CC BY 4.0 open access. No data-availability statement or download link found in the full text, so the authors would need to be asked | [DOI](https://doi.org/10.1109/ACCESS.2025.3571293) |
| IEEE Access 2026 Urdu case study | Paper | a | CC BY 4.0 open access. Its "extended" dataset release was not found | [DOI](https://doi.org/10.1109/ACCESS.2026.3654621) |
| VeriVoice-V1 | Dataset (80 speakers, Urdu + English, 1,120 bona fide clips) | d | The page says "This dataset requires an IEEE DataPort Subscription to access" | [IEEE DataPort](https://ieee-dataport.org/documents/verivoice-v1-dataset) |
| IBCAST 2026 adversarial Urdu paper | Paper | d | IEEE Xplore. Enlighten: "Full text not currently available" | [Enlighten](https://eprints.gla.ac.uk/398458/) |
| IndicSynth | Dataset | a | Nothing (HF not gated). CC BY-NC 4.0 | [HF](https://huggingface.co/datasets/vdivyasharma/IndicSynth) |
| MLAAD | Dataset | b | HF login and accept the gating conditions (`gated: auto`). CC BY-NC 4.0 | [HF](https://huggingface.co/datasets/mueller91/MLAAD) |
| DeepFakeX | Dataset (audio-visual, English + Urdu) | c | Request access on Zenodo; the creators review each request. CC BY-NC 4.0 | [Zenodo DOI 10.5281/zenodo.14202454](https://doi.org/10.5281/zenodo.14202454), [paper](https://www.mdpi.com/2306-5729/11/6/141) |
| UrduSpeech (arXiv 2605.17846) | Corpus (156 h) | unclear | The paper says the corpus and code are open-sourced. I found only a demo page, with no download link | [arXiv](https://arxiv.org/abs/2605.17846), [demo](https://interspeech-urdu-demo.github.io/Urdu-corpus-demo/) |
| Mozilla Common Voice Urdu | Dataset | b | Mozilla Data Collective account and acceptance of the terms of service (since Oct 2025) | [Mozilla README](https://huggingface.co/spaces/mozilla-foundation/README) |
| FLEURS Urdu (ur_pk) | Dataset | a | Nothing. CC BY 4.0, not gated | [HF](https://huggingface.co/datasets/google/fleurs) |
| In-the-Wild | Dataset | a | Download link on the project page. CC BY-NC 4.0 | [deepfake-total.com](https://deepfake-total.com/in_the_wild) |
| ASVspoof 2019 LA | Dataset | a | Edinburgh DataShare page loads publicly. License text not extracted (JS page) | [DataShare 10283/3336](https://datashare.ed.ac.uk/handle/10283/3336) |
| ASVspoof 2021 LA / DF | Dataset | a | Zenodo, open. LA eval is ODC-By; DF eval is ODC-ODbL | [LA](https://zenodo.org/records/4837263), [DF](https://zenodo.org/records/4835108) |
| ADD-C (arXiv 2504.12423) | Test dataset | b | Hosted on Kaggle (link from the paper's abstract); Kaggle login to download | [Kaggle](https://www.kaggle.com/datasets/anthoneys/add-caudio-deepfake-detection-communication) |
| RealComm (RealCommBench + digital sources) | Dataset | a | Public GitHub repository. No license file detected by the GitHub API | [GitHub](https://github.com/AmphionTeam/RealComm) |
| ML-ITW | Dataset | unclear (b or c) | The paper names `huggingface.co/datasets/chlo1/ML-ITW`. The HF API returned 401 without login, so the repo is private, gated or renamed. Not verified | [arXiv 2603.05852](https://arxiv.org/abs/2603.05852) |
| UK Parliament written evidence DID0007 | Document | a (in principle) | Public parliamentary page, but it returned 403 to this sandbox (HTML and PDF). Open it in a normal browser | [HTML](https://committees.parliament.uk/writtenevidence/169924/html/) |
| Pakistan Multilingual Speech Corpus | Dataset | a | Zenodo, open, CC BY 4.0 | [Zenodo](https://zenodo.org/records/19323537) |
| KICS Punjabi Shahmukhi speech corpus | Dataset | c (probably) | Only supplementary files are public; the corpus release was not found | [Zenodo 15532968](https://zenodo.org/records/15532968) |
| Meta MMS-TTS (urd, pan, bcc) | TTS models | a | Nothing. CC BY-NC 4.0 | [HF](https://huggingface.co/facebook/mms-tts-urd-script_arabic) |

---

## Unverified leads (could not open)

| Lead | Why it matters | What blocked it |
|---|---|---|
| UET Taxila MFCC-EffNet PDF (`msplab.uettaxila.edu.pk/wp-content/uploads/2026/06/paper.pdf`) | Urdu/Hindi code-switched spoofed-speech dataset plus a lightweight detector. Could add channel conditions | Connection timed out from the sandbox (again) |
| UK Parliament DID0007 | Snippet: MIMER "found that spoof detectors lose accuracy when recording conditions change" | HTTP 403 |
| MSS CBMI 2025 full text | Biggest remaining scoop risk | IEEE paywall |
| Karpisek et al. 2015 full PDF | WhatsApp call sample rates (8/16 kHz per news) | Cloudflare challenge on the repository PDF |
| ML-ITW Hugging Face repo | Dataset access category | HTTP 401 |
| Telegram call codec (libtgvoip / tgcalls) | Telegram call parameters | README not retrievable (404 on raw path) |
| Nexdata Pashto telephone conversational speech (8 kHz, 8-bit) | Possible real-telephony Pashto bona fide | HF returned 401; commercial |
| speech-data.ai Saraiki and Balochi datasets; Mozilla Data Collective "Saraiki TTS 23.1 h" | Saraiki/Balochi bona fide or TTS data | Search snippets only; not opened |
| Aynkader/Balochi_STT (~3 h), BuzzASR Sindhi (arXiv 2609.09554) | Balochi and Sindhi ASR resources | Snippets only |
| PTA Annual Report 2025 (3G sunset) | Share of 2G/3G vs VoLTE calls in Pakistan | Only a news summary seen |
| ArA-DF 2026 challenge details | Dialect × robustness conditions | The HF Space page returned only a shell |

---

## Audit

- **Found:** 72 candidate sources across the six tasks.
- **Opened and used as evidence:** 58. That covers 8 channel papers (full text), 4 Urdu or adjacent papers (2 full text, 2 abstract or partial), 11 channel-parameter documents, 2 Semantic Scholar citation queries, 9 multilingual and code-switching papers, and 24 dataset, model or access records.
- **Unverified (could not open, not used as evidence):** 14, listed above.

Scratch files (downloaded HTML/PDF text and API responses) are in `/projects/sandbox/an_tmp/lit3/`.
