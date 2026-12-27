# Lyme disease reports in synthetic posts

Reconstruction of Laison, Ibrahim et al. (2023), [JMIR 25, e47014](https://doi.org/10.2196/47014). The binary outcome is a potential case mentioned in a post. It cannot establish infection, incidence or geographic risk. All text and local flags are simulated. No accounts, tweets, geocoding services or notifications are used.

![Reconstructed workflow](workflow.svg)

## Interactive dashboard

After installation, run `python dashboard.py` with the environment interpreter. Windows users can follow the included Word guide. The Python server binds to loopback and opens a browser tab. The HTML file is a template and requires that server.

Published mode reads the article tables. Switching from the initial BERTweet view to synthetic mode selects Logistic regression so the first experiment runs offline. Select another model to change it. Synthetic modes reuse the supplied 200 or 20,000 posts and fixed assignments. The model seed does not regenerate the corpus. Paired experiments use both text views on the same folds, including exploratory conventional-model comparisons beyond the study. The metric selector changes the comparison chart. The paired summary cards and descriptive panels show enhanced results. Country and symptom panels in published mode always show study counts, regardless of the selected classifier.

Synthetic runs use temporary folders for all ten folds of each view. Save JSON before closing the tab to retain settings and scores. CSV contains table metrics. For persistent checkpoints use the command line below. Restart the dashboard after editing config.yaml. Pretrained models may require tens of GB of temporary storage. Published results do not require weights.

## Run locally

Extract the archive and open the folder containing this README in VS Code. The tested environment used Python 3.12 on Linux with CPU PyTorch. In Windows PowerShell, run the following without activating the virtual environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q -rs
.\.venv\Scripts\python.exe -m src.train data
.\.venv\Scripts\python.exe -m src.train smoke
```

On Linux or macOS create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` as the interpreter. Initial installation requires package access. After installation the default settings work offline. CPU-only PyTorch can be installed first with `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu` using your environment's interpreter.

| Command after the interpreter | Work performed |
|---|---|
| `-m src.train data` | Generate and check all 20,000 records, export manifest and truth summaries |
| `-m src.train smoke` | Train 8 classifiers across 10 folds on 200 posts including 40 test posts |
| `-m src.train classic` | Run all 80 conventional fits on the full corpus |
| `-m src.train transformers` | Run 60 pretrained fits, two views for each encoder |
| `-m src.train full` | Run all 140 fits |
| `-m src.train full --resume` | Restore local neural epoch checkpoints and refit conventional models |

## Pretrained runs

Use a GPU with sufficient memory and substantial disk space for per-fold checkpoints. Set `download: true` in config.yaml to permit Hugging Face downloads and run the integration tests first. Replace main with a checkpoint commit for a fixed revision. To investigate the ALBERT naming discrepancy change the model ID to albert/albert-xlarge-v2 in a separate output directory. Default XXLarge follows the dimensions in the article. Change microbatch to manage memory while keeping the effective batch at 64. Use a fresh output directory for changed configurations. Only resume trusted locally generated checkpoints. An unavailable checkpoint is recorded in status.json and yields an incomplete run with a nonzero exit. Tiny random models are confined to tests.

## Read the outputs

Each mode writes to runs/MODE. The corpus contains immutable assignments keyed by synthetic_id. The manifest records a SHA-256 checksum and package versions. The audit screens cross-family matches after deleting two consecutive words from each text. This heuristic can miss paraphrases. Families have distinct outer sentences but reuse inner clauses and context vocabulary. Labels and idioms therefore have artificial associations. A shared ambiguous sentence pool introduces uncertainty. Use independent_emoji for the label-independent control. The full corpus fixes 19,418 posts across the leading four countries. The smaller fixture has fewer countries.

Each model directory has validation logs, fitted models, fold test confusion counts, scores, out-of-fold predictions and separate ensemble metrics. SVM scores are margins. Other scores are positive probabilities. Blank test oof_score values are intentional. summary.csv reports fractions and summary.md reports percentages. SD is across folds sharing one test set. Paired files give enhanced minus plain differences in percentage points by fold. No model selection uses the test scores.

Ground truth summaries use the simulated label in the predicted_positive column. Only enhanced BERTweet produces descriptive prediction summaries. Symptom counts include one mention per term per post. The local flags contain synthetic keys and countries only. The reference folder contains published tables, separate from computed outputs. See BLUEPRINT.md for R1–R9, study assumptions and source pages. The blueprint preserves the original design-stage wording. See the repository README for the executed scope.
