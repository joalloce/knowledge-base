# Evaluation Metrics

How models are measured — classification metrics, language model metrics, generation quality, and calibration.

## Classification Metrics

### Confusion Matrix

The foundation of classification evaluation for binary classifiers:

|  | Predicted Positive | Predicted Negative |
|--|--------------------|--------------------|
| **Actually Positive** | True Positive (TP) | False Negative (FN) |
| **Actually Negative** | False Positive (FP) | True Negative (TN) |

### Core Metrics

| Metric | Formula | What It Measures |
|--------|---------|-----------------|
| **Accuracy** | $\frac{TP + TN}{TP + TN + FP + FN}$ | Overall correctness |
| **Precision** | $\frac{TP}{TP + FP}$ | Of positive predictions, how many are correct |
| **Recall (Sensitivity)** | $\frac{TP}{TP + FN}$ | Of actual positives, how many were found |
| **Specificity** | $\frac{TN}{TN + FP}$ | Of actual negatives, how many were correctly identified |
| **F1 Score** | $\frac{2 \cdot P \cdot R}{P + R}$ | Harmonic mean of precision and recall |

### When to Use Which

| Scenario | Prioritize | Why |
|----------|-----------|-----|
| Spam detection | Precision | False positives (blocking real email) are costly |
| Medical screening | Recall | False negatives (missing disease) are dangerous |
| Balanced dataset | Accuracy or F1 | Both classes matter equally |
| Imbalanced dataset | F1, PR-AUC, or recall | Accuracy is misleading (predicting majority class gets high accuracy) |
| Ranking/retrieval | Precision@k, MAP, NDCG | Position-dependent performance |

### F-beta Score

Generalization of F1 that weights precision vs recall:

$$F_\beta = \frac{(1 + \beta^2) \cdot P \cdot R}{\beta^2 \cdot P + R}$$

| $\beta$ | Emphasis |
|---------|----------|
| $\beta < 1$ (e.g., 0.5) | Weights precision more |
| $\beta = 1$ | Equal weight (F1) |
| $\beta > 1$ (e.g., 2) | Weights recall more |

### Multi-Class Extensions

| Averaging | Method | Best For |
|-----------|--------|----------|
| **Macro** | Average metric across classes (each class weighted equally) | When all classes matter equally |
| **Micro** | Compute metric globally (sum TP, FP, FN across all classes) | When overall performance matters |
| **Weighted** | Average weighted by class support (number of samples) | When class sizes are unequal |

### ROC and AUC

**ROC curve:** Plots True Positive Rate (recall) vs False Positive Rate (1 - specificity) at various classification thresholds.

**AUC-ROC:** Area under the ROC curve. Ranges from 0.5 (random) to 1.0 (perfect).

| AUC | Interpretation |
|-----|---------------|
| 0.5 | No discrimination (random) |
| 0.7-0.8 | Acceptable |
| 0.8-0.9 | Excellent |
| 0.9+ | Outstanding |

**Limitation:** AUC-ROC can be misleading for highly imbalanced datasets (most real-world problems).

### Precision-Recall Curve and PR-AUC

Plots precision vs recall at various thresholds. More informative than ROC for imbalanced data.

**Average Precision (AP):** Area under the PR curve. Better metric than AUC-ROC when positives are rare.

## Language Model Metrics

### Perplexity

The exponential of the average cross-entropy:

$$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \log P(x_i \mid x_{<i})\right)$$

| Perplexity | Interpretation |
|-----------|---------------|
| Lower = better | Model is less "surprised" by the text |
| $\text{PPL} = 1$ | Perfect prediction (knows the next token with certainty) |
| $\text{PPL} = |V|$ | Random guessing over vocabulary of size $|V|$ |

**Intuition:** Perplexity of $k$ means the model is as uncertain as choosing uniformly among $k$ options.

### Bits Per Character (BPC) / Bits Per Byte (BPB)

$$\text{BPC} = \frac{1}{C}\sum_{i=1}^{N} -\log_2 P(x_i \mid x_{<i}) / \text{chars\_per\_token}$$

Normalizes by character count instead of token count. Allows comparison across different tokenizers.

### Benchmark Suites

| Benchmark | What It Tests |
|-----------|--------------|
| **MMLU** | Multi-task language understanding (57 subjects) |
| **HellaSwag** | Commonsense reasoning (sentence completion) |
| **ARC** | Science reasoning (grade-school questions) |
| **GSM8K** | Grade-school math reasoning |
| **HumanEval / MBPP** | Code generation |
| **TruthfulQA** | Avoidance of common misconceptions |
| **GPQA** | Graduate-level science Q&A |
| **MATH** | Competitive math problems |
| **SWE-bench** | Real-world software engineering tasks |
| **MT-Bench** | Multi-turn conversation quality (LLM-as-judge) |

## Text Generation Metrics

### BLEU (Bilingual Evaluation Understudy)

Measures n-gram overlap between generated and reference text:

$$\text{BLEU} = BP \cdot \exp\left(\sum_{n=1}^{N} w_n \log p_n\right)$$

where $p_n$ is modified n-gram precision and $BP$ is a brevity penalty.

| Property | Detail |
|----------|--------|
| Range | 0 to 1 (or 0 to 100) |
| Primarily used for | Machine translation |
| Strength | Correlates with human judgment for translation |
| Weakness | Doesn't capture meaning; penalizes valid paraphrases |

### ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

Measures recall of n-grams from the reference text:

| Variant | Measures |
|---------|----------|
| ROUGE-1 | Unigram overlap |
| ROUGE-2 | Bigram overlap |
| ROUGE-L | Longest common subsequence |

**Primarily used for:** Summarization.

### BERTScore

Uses contextual embeddings (BERT) to compute semantic similarity between generated and reference text. Captures meaning beyond exact word overlap.

### LLM-as-Judge

Use a strong LLM (GPT-4, Claude) to evaluate generated text quality:

| Approach | Method |
|----------|--------|
| Pairwise comparison | "Which response is better: A or B?" |
| Likert scoring | "Rate this response 1-5 on helpfulness" |
| Rubric-based | Score against specific criteria (accuracy, coherence, etc.) |

**Challenges:** Position bias (prefers first/last), self-preference bias, verbosity bias.

**AI connection:** MT-Bench and Chatbot Arena use LLM-as-judge and human preferences to evaluate conversational AI.

## Retrieval Metrics

| Metric | Formula | Measures |
|--------|---------|----------|
| **Precision@k** | $\frac{\text{relevant in top } k}{k}$ | Relevance of top results |
| **Recall@k** | $\frac{\text{relevant in top } k}{\text{total relevant}}$ | Coverage of relevant items |
| **MRR** | $\frac{1}{Q}\sum \frac{1}{\text{rank}_i}$ | Average reciprocal rank of first relevant result |
| **MAP** | Mean of AP across queries | Average precision across rank positions |
| **NDCG@k** | Normalized discounted cumulative gain | Position-weighted relevance |
| **Hit Rate@k** | Fraction of queries with $\geq 1$ relevant in top $k$ | Basic retrieval success rate |

**AI connection:** These metrics evaluate RAG retrieval quality. NDCG is particularly useful because it accounts for graded relevance (not just binary).

## Calibration

A model is **calibrated** if its predicted probabilities match empirical frequencies:

$$P(Y = 1 \mid \hat{p} = 0.7) = 0.7$$

When the model says "70% confident," it should be correct 70% of the time.

### Measuring Calibration

| Metric | Description |
|--------|-------------|
| **Expected Calibration Error (ECE)** | Average gap between predicted confidence and actual accuracy across bins |
| **Reliability diagram** | Plot of predicted probability vs actual frequency |
| **Brier score** | $\frac{1}{n}\sum(\hat{p}_i - y_i)^2$ — combines calibration and discrimination |

### Calibration in LLMs

LLMs are often poorly calibrated:
- Overconfident on wrong answers
- Calibration degrades after RLHF (optimizes for human preference, not probability accuracy)
- Temperature scaling (post-hoc) can improve calibration

### Calibration Methods

| Method | Description |
|--------|-------------|
| **Temperature scaling** | Learn a single temperature $T$ on validation data: $\hat{p} = \text{softmax}(z/T)$ |
| **Platt scaling** | Logistic regression on logits |
| **Isotonic regression** | Non-parametric mapping of scores to probabilities |
| **Histogram binning** | Bin predictions and assign each bin its empirical accuracy |

## Metric Selection Guide

| Task | Primary Metrics | Notes |
|------|----------------|-------|
| Binary classification | F1, PR-AUC, AUC-ROC | PR-AUC for imbalanced data |
| Multi-class | Macro F1, accuracy | Macro F1 for balanced evaluation |
| Language modeling | Perplexity | Lower is better |
| Translation | BLEU, COMET | COMET uses neural evaluation |
| Summarization | ROUGE-L, BERTScore | ROUGE for overlap, BERTScore for semantics |
| Open-ended generation | LLM-as-judge, human eval | No reliable automated metric |
| Retrieval / RAG | NDCG@k, MRR, recall@k | Depends on whether ranking or recall matters |
| Calibration | ECE, Brier score | Important for safety-critical applications |
