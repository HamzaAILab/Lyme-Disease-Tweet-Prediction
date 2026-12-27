# Lyme disease dashboard

[Hamza AI Lab](https://github.com/HamzaAILab) · [Installation](README.md#running-the-dashboard) · [Experiment guide](docs/EXPERIMENTS.md)

Launch `python dashboard.py` from the repository root after installation. Keep the terminal open. To choose a port and open the page manually, run `python dashboard.py --no-browser --port 8741` and visit the local address printed in the terminal. Stop with Ctrl+C.

## Compare emoji processing

1. In **Published study**, select BERTweet and Enhanced. **Run** reads Table 2. The four cards show 95.2% accuracy, 94.9% average F1, 98.8% precision and 91.2% recall. The country and symptom panels always show study counts in this mode.
2. Choose **Synthetic · 200 posts**, Logistic regression and Paired. Keep the defaults for the first run. **Run** now fits ten folds per view. Both views use the same partitions. Cards and descriptive panels show the enhanced result.
3. Switch the comparison metric, adjust the threshold or model parameters and rerun. The model seed leaves the corpus unchanged. The SVM uses a signed margin. Conventional enhanced runs extend the published design.
4. **Export CSV** saves the displayed metric table. **Save run** downloads JSON with settings, results and tab history. Refreshing the page clears history. Reset restores the published view.

## Full experiments

The 20,000-post preset uses the same procedure on a larger synthetic corpus. Transformer runs require pretrained weights and substantial temporary storage. See [checkpoint setup](docs/EXPERIMENTS.md#pretrained-runs). Restart the server after editing config.yaml. Missing checkpoints leave the last successful result on screen. Use the command line for persistent model files.

Synthetic predictions combine development predictions from held-out folds with test ensemble predictions. Country totals describe simulated posts. A post may mention several symptoms, each counted once. The dashboard does not send alerts.
