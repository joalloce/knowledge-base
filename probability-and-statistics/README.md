# Probability and Statistics for AI

The mathematical framework behind how models learn, make predictions, and are evaluated.

## Why This Matters for AI

- **Loss functions** (cross-entropy) come from information theory and probability
- **LLM decoding** (temperature, top-k, top-p) is sampling from probability distributions
- **Bayes' theorem** underpins many ML algorithms and reasoning about uncertainty
- **Evaluation metrics** (precision, recall, F1, perplexity) are statistical measures
- **Training** is maximum likelihood estimation at scale

## Sub-Topics

| File | Description |
|------|-------------|
| `probability-basics.md` | Sample spaces, conditional probability, Bayes' theorem, random variables, expectation, variance, CLT |
| `distributions.md` | Normal, Bernoulli, categorical, Beta, Dirichlet, softmax, reparameterization trick, Gumbel-Softmax |
| `information-theory.md` | Entropy, cross-entropy, KL divergence, mutual information, JS divergence, Wasserstein distance |
| `statistical-estimation.md` | MLE, MAP, bias-variance tradeoff, double descent, Fisher information, EM algorithm |
| `sampling-and-decoding.md` | Temperature, top-k, top-p, min-p, beam search, speculative decoding, constrained decoding |
| `evaluation-metrics.md` | Precision, recall, F1, ROC/AUC, perplexity, BLEU, ROUGE, retrieval metrics, calibration |

## AI Connections

| Probability/Stats Concept | AI Application |
|---------------------------|----------------|
| Cross-entropy | Standard loss function for classification and language modeling |
| KL divergence | RLHF reward, VAE training, distribution matching |
| Softmax | Converts logits to probabilities in every Transformer |
| Bayes' theorem | Naive Bayes, Bayesian optimization, uncertainty estimation |
| Temperature scaling | Controls randomness in LLM text generation |
| Perplexity | Primary metric for evaluating language models |
