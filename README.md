# Large Language Models for Lyme Disease Prediction Using Self-Reported Tweets

**[Hamza AI Lab](https://github.com/HamzaAILab)** · [Published article](https://doi.org/10.2196/47014) · [Dashboard](DASHBOARD.md) · [Windows & VS Code guide](docs/Lyme_Windows_VSCode_Guide.docx) · [Methodology](BLUEPRINT.md) · [Citation](CITATION.cff)

## Overview & Abstract

**Abstract**

Can emoji descriptions help a language model distinguish a possible Lyme disease report from a post about prevention, fundraising or news? Laison et al. (2023) studied 20,000 English-language tweets from 2010–2022. They compared eight conventional classifiers with DistilBERT, ALBERT and BERTweet. For the three transformers, they repeated the comparison after replacing emojis with descriptive words.

This reconstruction classifies what a post reports. A positive post may describe the author or another person. The output cannot establish a diagnosis or estimate disease incidence.

The dashboard opens on the published results. For local training, it provides **synthetic posts** with fixed partitions. The original tweet text is unavailable. Scores calculated on these examples verify the software and cannot validate the study’s performance.

## Experimental Results & Key Figures

[Tables 1 and 2](https://www.jmir.org/2023/1/e47014/) report the following test scores. Enhanced BERTweet gained **5.2 percentage points in accuracy** and **8.6 points in recall** over plain BERTweet.

| Model | Text | Accuracy | Average F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| DistilBERT | Plain | 89.2% | 88.2% | 96.8% | 81.0% |
| DistilBERT | Enhanced | 94.1% | 93.8% | 97.5% | 90.4% |
| ALBERT | Plain | 88.4% | 87.3% | 96.6% | 79.7% |
| ALBERT | Enhanced | 93.9% | 93.1% | 97.3% | 89.2% |
| BERTweet | Plain | 90.0% | 89.3% | 97.1% | 82.6% |
| **BERTweet** | **Enhanced** | **95.2%** | **94.9%** | **98.8%** | **91.2%** |

| Published figure | Experiment and main published finding |
|---|---|
| [![Figure 1. Original study architecture](docs/figure_1.png)](docs/figure_1.png) | **Figure 1. Classification workflow**<br>Emoji descriptions enter the text before tokenization. The encoder’s first token feeds a binary classifier. The local implementation simulates the final geographic lookup and alert. |

[All 14 published configurations](reference_results/metrics.csv) · [Published symptom counts](reference_results/symptoms.csv) · [Synthetic test results](reference_results/synthetic_smoke.csv) · [Reconstructed workflow](docs/workflow.svg)

## Running the Dashboard

Clone this repository or extract the ZIP. Open a terminal in the folder containing dashboard.py. Use Python 3.12 and keep the terminal open while the dashboard runs.

**Windows (PowerShell)**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dashboard.py
~~~

**Linux or macOS**

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dashboard.py
~~~

![Dashboard showing the published BERTweet results](docs/Lyme_Dashboard_Preview.png)

Choose **Synthetic · 200 posts → Logistic regression → Paired → Run** to compare both text views locally. The dashboard reports mean positive-class F1 over ten folds. The published tables call their measure average F1 without specifying the averaging convention. Use **Save run** for JSON or **Export CSV** for the metric table. Press Ctrl+C to stop.

## Optional transformer training

The dashboard reads local checkpoints by default. For downloading weights, GPU requirements, and resume commands see the [experiment guide](docs/EXPERIMENTS.md#pretrained-runs). The default ALBERT checkpoint follows the reported dimensions. The paper’s XLarge label differs from this choice. See [reconstruction decisions](BLUEPRINT.md).

Run `python -m pytest -q -rs` with the environment interpreter to test the implementation. Missing pretrained checkpoints produce explicit skips. Small randomly initialized encoders test training mechanics only. Run `python -m src.train smoke` to fit all eight conventional classifiers on 200 synthetic posts.

## How to Cite

Laison EKE, Hamza Ibrahim M, Boligarla S, Li J, Mahadevan R, Ng A, Muthuramalingam V, Lee WY, Yin Y, Nasri BR. [Identifying Potential Lyme Disease Cases Using Self-Reported Worldwide Tweets: Deep Learning Modeling Approach Enhanced With Sentimental Words Through Emojis](https://www.jmir.org/2023/1/e47014/). *Journal of Medical Internet Research*. 2023;25:e47014. [doi:10.2196/47014](https://doi.org/10.2196/47014).

Figure 1 (unchanged) and the transcribed study tables © 2023 the authors listed above. First published in the *Journal of Medical Internet Research* on October 16, 2023 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dashboard image and synthetic results were produced for this reconstruction.
