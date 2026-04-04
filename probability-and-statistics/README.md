# Probability and Statistics for AI

The mathematical framework behind how models learn, make predictions, and are evaluated.

## Why This Matters for AI

- **Loss functions** (cross-entropy) come from information theory and probability
- **LLM decoding** (temperature, top-k, top-p) is sampling from probability distributions
- **Bayes' theorem** underpins many ML algorithms and reasoning about uncertainty
- **Evaluation metrics** (precision, recall, F1, perplexity) are statistical measures
- **Training** is maximum likelihood estimation at scale

## Sub-topics to Cover

- [Probability Basics](probability-basics.md) — sample spaces, conditional probability, independence, Bayes' theorem
- [Distributions](distributions.md) — normal, Bernoulli, categorical, softmax as distribution, sampling
- [Information Theory](information-theory.md) — entropy, cross-entropy, KL divergence (connects to loss functions and RLHF)
- [Statistical Estimation](statistical-estimation.md) — MLE, MAP, expectation, variance, bias
- [Sampling and Decoding](sampling-and-decoding.md) — temperature, top-k, top-p, nucleus sampling, beam search (LLM generation)
- [Evaluation Metrics](evaluation-metrics.md) — accuracy, precision, recall, F1, perplexity, BLEU, ROUGE

## AI Connections

| Probability/Stats Concept | AI Application |
|---------------------------|----------------|
| Cross-entropy | Standard loss function for classification and language modeling |
| KL divergence | RLHF reward, VAE training, distribution matching |
| Softmax | Converts logits to probabilities in every Transformer |
| Bayes' theorem | Naive Bayes, Bayesian optimization, uncertainty estimation |
| Temperature scaling | Controls randomness in LLM text generation |
| Perplexity | Primary metric for evaluating language models |
