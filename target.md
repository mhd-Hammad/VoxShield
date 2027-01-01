# Targets

Recorded Dec 25, 2026. Dates come from search results and aggregator sites. Confirm each on the official site before relying on it.

## 1. Interspeech 2027

- **What:** Speech conference. Target for the evaluation-protocol paper.
- **Location and dates:** São Paulo, Brazil, Aug 29 – Sep 2, 2027.
- **Paper deadline:** Feb 9, 2027 (portal opens Jan 19, 2027).
- **Later dates:** Updates by Feb 16, rebuttal Apr 13–20, notification Jun 2, camera-ready Jun 9, 2027.
- **Source:** https://mldeadlines.com/conference/interspeech-2027/ (aggregator, not the official site).
- **Status:** Not confirmed on the official Interspeech page. Paper length and format rules not yet checked.
- **Risk:** About six weeks from today. The experiments need the audio (FoR, ASVspoof, In-the-Wild) and a GPU, and none of that is in the repo.

## 3. Speech Anti-Spoofing Arena

- **What:** Open, reproducible leaderboard for speech deepfake detectors on Hugging Face.
- **Scale:** 30+ detectors, 24 core datasets (includes ASVspoof 2019 LA, 2021 LA/DF, ASVspoof 5 and In-the-Wild).
- **Metric:** EER. Models are tiered by how many core datasets they cover (Gold, Silver, Bronze, Unpublished/Proprietary).
- **How to enter:** Run the `speech-spoof-bench` toolkit and open a pull request on each dataset repo. CI rescores the submitted per-utterance scores. No self-reported numbers.
- **Links:** https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/README and https://github.com/lab260ai/speech_spoof_bench
- **Use for VoxShield:** A labelled baseline with comparable numbers across datasets.
- **Status:** Not yet tried. Toolkit requirements and submission format not yet checked.
