# VoxShield

Detecting AI-cloned voice notes with a fine-tuned ResNet18, Grad-CAM explanations and attention pooling over time.

VoxShield is a university project for **AIC380 Artificial Neural Networks and Deep Learning** at **COMSATS University Islamabad**. It covers the full cycle of a deep learning project: data analysis, a transfer-learning baseline, finding and fixing shortcut learning, calibrated evaluation on unseen data, and a working web app.

![Grad-CAM heatmap of a detected AI voice](reports/figures/app/fake_caught_heatmap.png)

## How it works

1. A voice note is resampled to 16 kHz mono, edge silence is trimmed, and it is cut into 2 s windows every 1 s.
2. Each window becomes a 128 x 126 log-mel spectrogram.
3. A ResNet18 (ImageNet weights, layer3 and layer4 fine-tuned) scores each window.
4. An attention layer combines the windows into one calibrated clip score and shows which seconds decided the verdict.
5. Grad-CAM shows where in the spectrogram the model found its evidence.

## Results

Equal error rate (EER, lower is better). Every test set was scored once, after all settings were fixed on validation data.

| Test set | Baseline (run 2) | Final model |
|---|---|---|
| Fake-or-Real test, clean | 7.44% | 10.39% |
| Fake-or-Real test, Opus 24 kbps | 10.20% | 13.42% |
| ASVspoof 2019 LA eval (11 of 13 attacks unseen) | 33.48% | **19.32%** |
| ASVspoof 2019 LA eval, phone-band copy | 36.07% | **23.02%** |
| In-the-Wild (31,609 real-world clips) | - | 31.80% |

| Clip set | Baseline | Final model |
|---|---|---|
| Probe set, 40 hard clips (AUC) | 0.69 | **0.86** |
| Real phone-quality clips correct | 6/6 | 6/6 (an intermediate run got 0/6) |
| Partly faked clips, validation EER | 19.63% (top-3 rule) | **5.50%** (attention) |

**Main finding.** Each fix removed a measured shortcut: speaker identity, digital silence in pauses, and missing high frequencies. These fixes improved generalisation to unseen attacks and phone audio. The detector still misses most modern neural TTS: on In-the-Wild it flags about 1% of real clips but misses 77-78% of fakes. A high score is strong evidence of synthesis, while a low score is weak evidence of authenticity.

Full analysis: [experiment log](docs/experiments.md) · [model card](docs/model_card.md) · [design decisions](docs/decisions/README.md)

## The app

| Real phone clip | Detected fake | Missed modern fake |
|---|---|---|
| ![](reports/figures/app/real_phone_clip_window_scores.png) | ![](reports/figures/app/fake_caught_window_scores.png) | ![](reports/figures/app/fake_missed_window_scores.png) |

The app shows the verdict, a Grad-CAM heatmap, the score of every window and the attention weight of every window.

## Getting started

Requires Python 3.12.

```bash
git clone https://github.com/mhd-Hammad/VoxShield.git
cd VoxShield
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Download `voxshield-v1.0.zip` (114 MB) from [Releases](https://github.com/mhd-Hammad/VoxShield/releases) and unzip it into `models/`, so that `models/voxshield-v1.0.keras` exists (the run 4 model). Then start the app:

```bash
python app.py                     # opens http://127.0.0.1:7860
```

Set `VOX_AGG=top3` to use the top-3 window rule instead of the attention layer. M4A files need `ffmpeg`.

Score a folder of clips (it needs a `sources.csv` with `file` and `label` columns):

```bash
python scripts/score_clip_folder.py data/external/probe_set
python scripts/calibrate_threshold.py run4_phoneband
```

## Repository structure

```
app.py                  gradio app: verdict, grad-cam, window scores, attention weights
attention_pool.py       attention pooling layer
models/                 attention layer and settings (run 4 model from releases)
notebooks/              experiments, in order
scripts/                calibration and batch scoring
data/external/          clip lists of the probe and held-out sets (audio not included)
results/                training logs, validation, test and evaluation scores
reports/figures/        data analysis, training curves, app examples
docs/                   model card, experiment log, decision records
```

## Notebooks

| Notebook | Purpose | Runs on |
|---|---|---|
| `1.0` – `1.4` | Fake-or-Real download, analysis, Opus pilot, preprocessing, silence check | Colab CPU |
| `1.5` – `1.6` | ASVspoof 2019 LA inventory and preprocessing | Colab CPU |
| `2.0` – `2.2` | Baseline: frozen ResNet18, fine-tuning, test evaluation | Colab GPU |
| `3.0` – `3.1` | Run 3 (adds ASVspoof) and run 4 (phone-band augmentation) | Kaggle GPU |
| `3.2` – `3.3` | Window embeddings and attention pooling | Kaggle GPU, CPU |
| `4.0` – `4.1` | Final evaluation and In-the-Wild test | Kaggle GPU, CPU |

All notebooks are saved with their outputs. Large intermediate files (spectrograms, embeddings, checkpoints) are not part of the repository.

## Data

| Dataset | Source | Licence |
|---|---|---|
| Fake-or-Real (for-2sec) | [York University](https://bil.eecs.yorku.ca/datasets/) | see source |
| ASVspoof 2019 LA | [University of Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3336) | ODC-By |
| In-the-Wild | [Hugging Face](https://huggingface.co/datasets/mueller91/In-The-Wild) | see source |

The probe and held-out clip lists in `data/external/` give the source of every clip. No third-party audio is redistributed here.

## References

- Mitchell et al., *Model Cards for Model Reporting*, FAT* 2019
- Ilse et al., *Attention-based Deep Multiple Instance Learning*, ICML 2018
- Okabe et al., *Attentive Statistics Pooling for Deep Speaker Embedding*, Interspeech 2018
- Müller et al., *Does Audio Deepfake Detection Generalize?*, Interspeech 2022
- Selvaraju et al., *Grad-CAM*, ICCV 2017

## Author

Muhammad Hammad · BS Artificial Intelligence, COMSATS University Islamabad
