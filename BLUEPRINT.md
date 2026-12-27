# Reconstructing the Lyme disease tweet classification experiments

**Study design and reconstruction decisions**  
Laison EKE, Ibrahim MH, et al. *Identifying Potential Lyme Disease Cases Using Self-Reported Worldwide Tweets: Deep Learning Modeling Approach Enhanced With Sentimental Words Through Emojis.* J Med Internet Res. 2023;25:e47014. [Published article](https://doi.org/10.2196/47014).

**Scope.** Reconstruct the comparison of eight conventional classifiers and three pretrained transformers, the paired emoji experiment, and descriptive analyses. The outcome is a potential case mentioned in a post, including reports about others. It does not establish infection or incidence. Synthetic data can verify execution and support controlled comparisons. They cannot validate the published performance or the observed geographic and symptom distributions.

**Evidence convention.** Page numbers refer to the supplied 15-page PDF. “Reported” identifies article details. “Proposed” identifies choices for approval. The PDF has one figure, three tables, no separate appendix and no numbered mathematical equations. R1–R9 below are reconstruction identifiers for future docstrings. They formalize the prose and Figure 1. They are not original equation numbers.

## 1. Decisions that affect replication

| Issue | Evidence | Proposed resolution |
|---|---|---|
| Year quotas | p. 5 gives 1,000 per year from 2010 through 2022, yet 13 × 1,000 exceeds 12,000. | Keep all 13 years and the exact 12,000 training total. Use 924 in one seeded year and 923 in each other year. Preserve 6,000 per class. |
| ALBERT identity | p. 5 calls it XLarge-v2. The reported 12 layers, 4,096 hidden units, 128 embedding dimensions and 64 heads match the [XXLarge-v2 configuration](https://huggingface.co/albert/albert-xxlarge-v2/blob/main/config.json). | Default to XXLarge-v2 for dimensional fidelity. Offer the printed XLarge-v2 name as a separate configuration. Log the resolved dimensions and revision. The historical checkpoint remains uncertain. |
| Learning rate | p. 6 prints −2 × 10⁻⁵ alongside Adam and separately mentions 0.01. | Use positive 2 × 10⁻⁵ for loss minimization. Apply 0.01 to appropriate conventional estimators. |
| Labels | Abstract describes a labeled subset. Methods describes all 20,000 as labeled. | Use the explicit split counts. Simulate the reporting intent before generating text. Do not auto-label from keyword hits. |
| Test reporting | p. 6 describes testing all learned classifiers without specifying pooling or what “average F1” means. | Report the mean of ten positive-class F1 scores as primary, with fold SD, macro and weighted F1, and a separate ensemble result. |
| Original data | Ethics, p. 6, and Data Availability, p. 10, describe deletion of tweet text and sharing only locations and labels. | Generate all records locally. No tweet retrieval, user identities, private labels, external geocoding or live alerts. |

## 2. Software and compute

**Reported** (pp. 4–7). Academic Twitter API for historical collection, Python regular expressions, demoji, GeoPy, AlbertTokenizer, DistilBertTokenizer and BertweetTokenizer. No package versions, framework release, operating system, hardware, seeds or checkpoint revisions are given.

**Proposed environment.** Python 3.11, PyTorch 2.x, Hugging Face Transformers 4.x, SentencePiece, sacremoses, emoji, demoji, NumPy, SciPy, pandas, scikit-learn, PyYAML, joblib, Matplotlib and pytest. Use standard-library regex, HTML parsing and logging. Keep GeoPy optional because synthetic countries are assigned directly. Pin tested versions after installation checks and record model revisions, tokenizer settings, emoji dictionary version and device in each run manifest.

CPU for offline smoke tests and classical models. Use a CUDA GPU if available for full fine-tuning, especially XXLarge. Allow microbatches with gradient accumulation to preserve an effective batch of 64. Cache public pretrained weights separately. A missing checkpoint must produce an explicit unavailable status, never a silent substitution of random weights in a full experiment.

## 3. Data and preprocessing

### 3.1 Corpus and synthetic design

**Reported** (abstract, pp. 4–5). More than 1.3 million source tweets, 20,000 English posts worldwide, 2010–2022. Example search terms include “#Lyme” and “#Lyme disease.” One reviewer per post followed shared guidelines. The two keyword families assisted manual interpretation. Label 1 means a potential case and 0 means a noncase.

**Proposed schema** for a CSV with one synthetic post per row.

| Field | Type and use |
|---|---|
| synthetic_id | Unique generated key, never a platform ID |
| year, country | Integer year and country code for sampling and analysis only |
| text | Invented English text with optional noise and emoji |
| label | Integer 0 or 1 determined by the simulated scenario |
| family_id, scenario | Template lineage and audit category, excluded from model inputs |
| split, fold | Immutable partition manifest keyed by synthetic_id. Test rows have no fold. |

Generate 20,000 retained examples after cleaning. Start with a balanced 12,000 training set. Assign 462 positives in the 924-row year, 462 in six other years and 461 in the remaining six. Use 2,000 examples per class in each holdout as an explicit assumption. Spread holdouts approximately evenly across years. Draw countries independently of labels across 46 countries, with 19,418 rows in the four leading countries combined, as reported on pp. 7–8. Use a configurable synthetic distribution within groups. Do not infer individual locations from aggregate counts.

Use multiple independently authored phrasing families per split. Positive scenarios include first-person suspicion, a relative’s illness, a prior episode and symptoms after tick exposure. Negative scenarios include news, fundraising, prevention, explicit denials and unrelated symptoms. Vary tense, order, spelling, context and distracting keywords across both classes. Include ambiguous examples and overlapping emoji usage. Proposed initial emoji frequency is 30% in each class, with overlapping sentiment distributions and a separate label-independent control. Log actual frequencies and truncation rates. Never calibrate to Table 1 or 2 scores.

Keep template families separated across the original partitions. Reject duplicate canonical texts across partitions and audit near duplicates. For CV, build equally sized family groups where possible to maintain exact fold counts. Reject a manifest that breaks required totals or leaks families. Generate noise fixtures separately to verify filtering without reducing the final sample.

### 3.2 Processing order

1. Preserve raw synthetic text for paired processing. Reject retweets. Decode HTML entities, remove markup, URLs, mentions and hashtag tokens, normalize whitespace and remove English stop words. The article omits the stop list and hashtag policy. Propose a fixed list preserving negation, personal pronouns and reporting verbs. Retain the original for checking evidence lost during cleaning.
2. Flag case-insensitive whole phrases for annotation audits. The general family includes have/had/having/has Lyme, get/gets/got/getting Lyme, hiking, hike, forest, tick(s), bite, deer, deertick and tickborne. The clinical family includes erythema migrans, carditis, fever, rash, headache, fatigue, chills, nausea, vomiting, dizziness, sleepiness, hallucinations, depression, numbness, tingling, facial paralysis, palpitations, borrelial lymphocytoma, anxiety, memory loss, joint aches, muscle aches, swollen lymph nodes, neck stiffness, nerve pain, arthritis, shortness of breath, irregular heartbeat, shooting pains, skin redness, tick bite and acrodermatitis chronica atrophicans (p. 5). Neither family overrides the scenario label.
3. Create paired views from the same cleaned string. **Plain** removes emoji sequences. **Enhanced** substitutes space-delimited demoji descriptions in place, preserving order and repetitions. No separate sentiment score or learned emoji vector. Disable duplicate emoji conversion inside tokenizers. Verify identical views for posts without emojis. Use a common empty-text placeholder if needed.
4. Fit TF-IDF on each training fold only. For transformers use native tokenizer special tokens equivalent to start, separator and padding. Truncate and pad to 128 positions including special tokens, a proposed limit. The 10–64 words on p. 5 describe BERTweet pretraining. The paper mentions lemmatization without identifying a tool. Default to no extra lemmatizer and record this deviation.
5. Use text alone for classification. Keep geographic and symptom summaries downstream. Figure 1 shows a positive prediction leading to geolocation and an alert. Simulate a local flag and country lookup only. Negative predictions return the predicted class.

### 3.3 Shapes and partitions

| Object | Shape |
|---|---|
| Initial training, validation, test | 12,000 / 4,000 / 4,000 rows, disjoint |
| Development pool | 16,000 rows after combining initial training and validation |
| Each of ten folds | 14,400 fit / 1,600 validation, same untouched 4,000 test rows |
| TF-IDF | Sparse (N,V), V ≤ 5,000 proposed. QDA receives dense (N,K), K ≤ 128 after projection. |
| Token IDs and attention mask | Integer (B,128) each. Optional segment IDs only where supported. |
| Last hidden states | (B,128,H), H = 768 or 4,096 under proposed defaults |
| First-token representation | (B,H) |
| Logits, probabilities, float BCE targets | (B,) each, including B = 1 |
| Test probabilities | (10,4000) per experiment before aggregation |

## 4. Model and algorithm specification

### Conventional models (pp. 6–7)

**R1 · Proposed TF-IDF convention.** For training-fold document count $N$, raw term count $c_{it}$ and document frequency $df_t$, define

$$
u_{it}=c_{it}\left[1+\ln\frac{1+N}{1+df_t}\right],\qquad
x_i=\frac{u_i}{\max(\lVert u_i\rVert_2,\epsilon)}.
$$

Map $c,df,u,x$ to counts, document_frequency, weighted_terms and X_tfidf. Use lowercase word unigrams, smoothed IDF and L2 normalization. Zero rows remain zero. Store each fitted vocabulary and projection with its classifier.

**R2 · Proposed classifier choices.** The article names the algorithms and mentions L1/L2, liblinear, lbfgs, saga, 100 estimators and 0.01 learning rate without a per-model mapping. The following explicit settings complete the specification. Use library implementations and record resolved options.

| Model | Decision rule or objective and proposed parameters |
|---|---|
| AdaBoost | Weighted vote of 100 depth-one trees, increasing weight on errors, learning rate 0.01 |
| Random forest | Average class probabilities of 100 bootstrap trees, Gini splits, square-root feature sampling |
| Logistic regression, reference baseline | Sigmoid of linear score, penalized log loss, L2, C = 1, liblinear, 1,000 iterations maximum. Optional validation-only comparisons of L1 with saga and L2 with lbfgs. |
| MLP | V → 100 ReLU units → one sigmoid, log loss, L2 coefficient 0.0001, Adam, initial rate 0.01, maximum 200 iterations |
| SVM | Linear margin with L2 penalty and squared hinge loss, C = 1, maximum 5,000 iterations. Use signed margins for voting. |
| KNN | Majority vote among five nearest Euclidean neighbors, uniform weights |
| QDA | Maximize class Gaussian log posterior with separate covariance matrices, empirical priors and regularization 0.1. Fold-fitted truncated SVD to at most 128 dimensions for memory and conditioning. This projection is an added assumption. |
| Naive Bayes | Multinomial log posterior on nonnegative TF-IDF, additive smoothing 1.0, empirical priors |

For linear weights $w$ and intercept $b$, score $s_i=w^\top x_i+b$. The proposed penalty forms are $\lambda\lVert w\rVert_1$ or $\lambda\lVert w\rVert_2^2/2$. The SVM per-row loss is $\max(0,1-(2y_i-1)s_i)^2$. Use estimator-native penalty scaling and avoid imposing Adam or binary cross-entropy on all eight algorithms.

### Transformer paths (Figure 1 and pp. 5–6)

| Encoder and proposed checkpoint | Reported architecture | Tokenizer |
|---|---|---|
| DistilBERT · distilbert/distilbert-base-uncased | 6 blocks, H = 768, about 66M parameters, no segment embeddings | DistilBertTokenizer |
| ALBERT · albert/albert-xxlarge-v2 | 12 repeated blocks with parameter sharing, 128 → 4,096 projection, 64 heads, about 235M parameters as reported | AlbertTokenizer |
| BERTweet · vinai/bertweet-base | 12 blocks, H = 768, about 110M parameters as reported | BertweetTokenizer |

Use the pretrained encoder only, discard pretraining heads, fine-tune all layers and add one binary head. Read all unspecified widths, activation functions, normalization constants, position offsets, dropout and sharing from the resolved checkpoint. Record actual parameter counts. Do not repeat language-model pretraining.

**R3 · Embedding.** With input_ids $I$, position_ids $P$ and optional token_type_ids $T$,

$$
X^{(0)}=\operatorname{Proj}\big(\operatorname{Dropout}(\operatorname{LN}(E_w[I]+E_p[P]+E_t[T]))\big).
$$

Omit the segment term for DistilBERT. Proj is the ALBERT factorized projection and otherwise identity. These are schematic descriptions of native encoder operations.

**R4 · Attention.** For hidden_states $X$, head width $d_k$ and additive padding mask $M$ derived from attention_mask, set $M=0$ on valid keys and $-\infty$ on padding.

$$
Q_j=XW_j^Q+b_j^Q,\quad K_j=XW_j^K+b_j^K,\quad V_j=XW_j^V+b_j^V,
$$
$$
A_j=\operatorname{Dropout}\left(\operatorname{softmax}\left(Q_jK_j^\top/\sqrt{d_k}+M\right)\right)V_j,\quad
U=\operatorname{LN}(X+\operatorname{Dropout}([A_1;\ldots;A_h]W^O+b^O)).
$$

Here $Q,K,V,A,U$ denote queries, keys, values, head outputs and post-attention states. Concatenation is along the feature dimension.

**R5 · Feed-forward block.**

$$
X^{(\ell+1)}=\operatorname{LN}\left(U+\operatorname{Dropout}\left(\phi(UW_1+b_1)W_2+b_2\right)\right).
$$

Use native activation $\phi$ and dropout placement. Repeat for the reported depth with ALBERT sharing. R3–R5 describe the encoder, without specifying a custom replacement.

**R6 · Classification.** Figure 1 indicates a first-token representation and sigmoid. Propose a linear projection with no additional hidden layer.

$$
h_i=X^{(L)}_{i,0,:},\quad z_i=w^\top h_i+b,\quad p_i=\frac{1}{1+\exp(-z_i)},\quad \hat y_i=\mathbf1[p_i\ge0.5].
$$

Map $h,z,p,\hat y$ to cls_state, logits, positive_probability and prediction. Use the same threshold for both views.

**R7 · Loss and optimizer.** The reported loss is binary cross-entropy. Use a numerically stable logits implementation, applying sigmoid separately for inference.

$$
\mathcal L=-\frac1B\sum_{i=1}^B[y_i\ln p_i+(1-y_i)\ln(1-p_i)].
$$

Proposed coupled Adam decay with model parameters $\theta$, gradient $g$, moments $m,v$ initialized to zero and update step $t$:

$$
g_t=\nabla_\theta\mathcal L+0.001\theta_{t-1},\quad
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
$$
$$
\theta_t=\theta_{t-1}-\eta\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon}.
$$

Use $\eta=2\times10^{-5}$, $(\beta_1,\beta_2)=(0.9,0.999)$ and $\epsilon=10^{-8}$. Decay semantics, betas and epsilon were unspecified.

## 5. Experiment protocol and evaluation

**Reported** (p. 6). Same partitions for every classifier, pooled training and validation, ten-fold cross-validation, held-out test confusion matrices, Adam, batch 64 and decay 0.001.

**Proposed execution.**

1. Seed Python, NumPy, PyTorch, fold generation and estimators with 42. Persist assignments, configuration, platform and determinism settings. Use the same fold-specific initialization seed in paired runs.
2. Stratify by label while keeping synthetic phrasing families together. Train the eight TF-IDF models and three transformers on plain text. Repeat only the three transformers on enhanced text. This yields 14 configurations × 10 folds = 140 fits, before optional sensitivity analyses.
3. Start every fold from fresh weights and fitted preprocessing. Fine-tune for three epochs with constant rate, no warm-up, no class weighting, no early stopping and no gradient clipping. These choices are proposed. Effective batch 64 gives 225 updates per epoch at 14,400 training rows. Select lowest validation BCE, breaking ties by earliest epoch. Log loss, metrics, time and checkpoint provenance. Save resume state including optimizer and random generators.
4. Freeze all choices before testing. Collect one out-of-fold prediction per development row. Evaluate every selected fold model on the same test set. Report mean and sample SD of fold metrics. Shared test rows make the ten scores dependent. Do not treat them as 40,000 independent examples.
5. Separately average fold probabilities for the test ensemble. Use majority vote for uncalibrated margin classifiers, ties to class 0. Report paired enhanced-minus-plain differences in percentage points. For descriptive summaries over all 20,000 rows use out-of-fold development predictions and ensemble test predictions from enhanced BERTweet, designated in advance by Table 2. Also provide synthetic ground-truth summaries separately.

**R8 · Metrics.** With class 1 positive, the confusion matrix has actual rows and predicted columns in order 0, 1.

$$
C=\begin{pmatrix}TN&FP\\FN&TP\end{pmatrix},\quad
\mathrm{accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\quad
P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad
F_1=\frac{2TP}{2TP+FP+FN}.
$$

Map $C,P,R,F_1$ to confusion_matrix, precision, recall and f1_positive. Report undefined ratios as zero with a warning. Compute class-0 F1 by reversing labels. Macro F1 averages the two class scores equally, weighted F1 weights by actual class support. For metric $q$ report $\bar q=\sum_{k=1}^{10}q_k/10$ and $\Delta_q=100(\bar q_{\rm enhanced}-\bar q_{\rm plain})$ for fractional inputs. Round only final displayed percentages to one decimal.

**R9 · Country and symptom counts.** For country $c$, phrase family $s$, predicted indicator $\hat y_i$ and cleaned text $t_i$,

$$
N_c=\sum_i\mathbf1[c_i=c],\qquad
N_c^+=\sum_i\hat y_i\mathbf1[c_i=c],\qquad
N_s^+=\sum_i\hat y_i\mathbf1[s\text{ matched in }t_i].
$$

Export all_tweets, predicted_positive and symptom_tweet_count. Use $100N_c^+/20000$ for the article-style share of all tweets in the full run. Label within-country fractions separately. Count each symptom once per tweet, allow multiple symptoms and provide all-row sensitivity counts since Table 3 does not fully define its denominator. Use a versioned whole-phrase dictionary with explicit aliases such as sleepy/sleepiness, headache/headaches, joint pain/joint aches and palpitation/palpitations. Mention counts do not imply a confirmed symptom.

## 6. Reference outputs and audit checks

The following numbers are transcribed from Tables 1–3, pp. 7–8. Store them as published references only. Never inject them into model predictions, generator optimization or smoke-test thresholds.

### Tables 1 and 2 · Test metrics in percent

| View | Model | Accuracy | Average F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| Plain | AdaBoost | 76.6 | 76.0 | 96.5 | 62.7 |
| Plain | Random forest | 76.6 | 76.0 | 96.5 | 62.7 |
| Plain | Logistic regression | 76.6 | 76.7 | 93.4 | 65.0 |
| Plain | MLP | 76.5 | 75.9 | 96.9 | 62.3 |
| Plain | SVM | 76.5 | 76.5 | 93.4 | 64.8 |
| Plain | KNN | 71.8 | 79.6 | 69.4 | 93.2 |
| Plain | QDA | 76.6 | 76.6 | 93.5 | 64.8 |
| Plain | Naive Bayes | 73.7 | 75.6 | 83.7 | 68.9 |
| Plain | DistilBERT | 89.2 | 88.2 | 96.8 | 81.0 |
| Plain | ALBERT | 88.4 | 87.3 | 96.6 | 79.7 |
| Plain | BERTweet | 90.0 | 89.3 | 97.1 | 82.6 |
| Enhanced | BERTweet | 95.2 | 94.9 | 98.8 | 91.2 |
| Enhanced | ALBERT | 93.9 | 93.1 | 97.3 | 89.2 |
| Enhanced | DistilBERT | 94.1 | 93.8 | 97.5 | 90.4 |

Use tabular values where prose differs. Examples include 76.6% versus 76.2% accuracy for AdaBoost and RF, and 93.1% versus 93% enhanced ALBERT F1. BERTweet recall increases by 8.6 percentage points from the displayed numbers. Some F1 values cannot be reconstructed exactly from rounded precision and recall. Do not reverse-engineer a unique confusion matrix.

### Table 3 · Published tweet counts

| Term | Count | Term | Count |
|---|---:|---|---:|
| Rash | 167 | Nausea | 6 |
| Fatigue | 165 | Nerve pain | 6 |
| Tick bite | 130 | Dizziness | 5 |
| Fever | 109 | Vomiting | 4 |
| Arthritis | 103 | Tingling | 3 |
| Sleepy | 78 | Palpitation | 3 |
| Migraine | 48 | Chills | 3 |
| Depression | 48 | Numbness | 3 |
| Headaches | 47 | Lymph nodes | 3 |
| Carditis | 25 | Irregular heartbeat | 2 |
| Joint pain | 20 | Neck stiffness | 1 |
| Memory loss | 11 | Borrelial lymphocytoma | 1 |
| Erythema migrans | 8 | | |

**Geography.** The paper reports 9,827 potential cases in the US, 55 in the UK, 43 in Canada and 14 in Australia, totaling 9,939 across those four countries. The larger 19,418 total includes both labels. Keep the two denominators clear. The discussion on p. 9 compares ProMED reports (US 57%, Canada 25%, UK 7%, selected European countries 9%). The windows, queries and raw reports are unspecified. Retain that comparison as published context only.

**Figure 1.** Recreate the workflow diagram with filtering, annotation, paired emoji processing, partitioning, native tokenization, encoder blocks, first-token sigmoid classification and the two output branches. Mark the synthetic substitutions and simulated alert. The article contains no experimental curves. Any additional plots must be labeled as new synthetic analyses.

## 7. Implementation and verification after approval

| Planned file | Responsibility |
|---|---|
| requirements.txt | Tested dependency pins and platform notes |
| config.yaml | Data assumptions, split manifest, seed, preprocessing, checkpoint choices, training, metrics and output paths |
| src/dataset.py | Synthetic generation, validation, paired views, fold isolation and tokenization |
| src/model.py | Eight classical pipelines, three encoder adapters and binary head, with R1–R7 and source-page references |
| src/train.py | Fold orchestration, logging, validation, checkpoint selection and resume |
| src/evaluate.py | R8–R9, fold and ensemble metrics, CSV and Markdown tables, country summaries and workflow diagram |
| README.md | Installation, offline smoke test, optional checkpoint acquisition, full execution, expected outputs, limitations and citation |
| test_pipeline.py | Local verification with deterministic synthetic fixtures |

**Acceptance criteria for Phase 3.**

- Check the full 20,000-row manifest without training, including annual counts, labels, unique keys, family separation, exact fold sizes and one validation appearance per development row.
- Exercise all eight estimators on a reduced balanced corpus. Test URL, hashtag, retweet, negation, repeated emoji and no-emoji cases. Confirm that a validation-only term never enters a fitted vocabulary.
- Run a CPU forward, backward, optimizer and checkpoint reload cycle using tiny offline encoder configurations and synthetic token IDs. Preserve sequence length 128 and test the head separately at widths 768 and 4,096 with batches of 1 and 64. Verify finite loss and gradients, valid probabilities and identical evaluation logits after reload. Clearly distinguish these tests from pretrained integration runs.
- Where weights are available, run one real tokenizer and encoder batch per checkpoint. Report skipped integrations explicitly. Verify metric code against a hand-counted confusion matrix, including zero denominators, and check paired differences and unique symptom counts.
- Record commands, exit status, environment and any unverified paths. A successful smoke test verifies the exercised code paths only. It cannot establish the original article’s numerical findings.

