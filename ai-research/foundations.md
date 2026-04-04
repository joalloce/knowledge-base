# Foundations of AI

## Overview

Artificial Intelligence research spans from the 1940s to present day, evolving from symbolic rule-based systems to statistical learning to the deep learning revolution. This document covers the foundational concepts that underpin modern AI.

---

## 1. Historical Timeline

| Year | Milestone | Key Figures |
|------|-----------|-------------|
| 1943 | McCulloch-Pitts neuron model — first mathematical model of a neural network | Warren McCulloch, Walter Pitts |
| 1950 | Turing Test proposed in "Computing Machinery and Intelligence" | Alan Turing |
| 1956 | Dartmouth Conference — the term "Artificial Intelligence" coined | John McCarthy, Marvin Minsky, Claude Shannon |
| 1957 | Perceptron — first trainable neural network | Frank Rosenblatt |
| 1969 | "Perceptrons" book highlights limitations of single-layer networks, triggers first AI winter | Marvin Minsky, Seymour Papert |
| 1986 | Backpropagation popularized for training multi-layer networks | David Rumelhart, Geoffrey Hinton, Ronald Williams |
| 1989 | Convolutional Neural Networks (LeNet) for handwritten digit recognition | Yann LeCun |
| 1997 | LSTM (Long Short-Term Memory) for sequential data | Sepp Hochreiter, Jurgen Schmidhuber |
| 2006 | Deep Belief Networks — reignites interest in deep learning | Geoffrey Hinton |
| 2012 | AlexNet wins ImageNet — deep learning breakthrough in computer vision | Alex Krizhevsky, Ilya Sutskever, Geoffrey Hinton |
| 2013 | Word2Vec — efficient word embeddings | Tomas Mikolov et al. (Google) |
| 2014 | GANs (Generative Adversarial Networks) introduced | Ian Goodfellow et al. |
| 2014 | Sequence-to-sequence models with attention for machine translation | Bahdanau, Cho, Bengio |
| 2017 | Transformer architecture — "Attention Is All You Need" | Vaswani et al. (Google) |
| 2018 | BERT — bidirectional pre-training for NLP | Devlin et al. (Google) |
| 2018 | GPT-1 — generative pre-training | Radford et al. (OpenAI) |
| 2020+ | Large Language Model era begins (GPT-3, PaLM, Claude, Llama, etc.) | Multiple organizations |

---

## 2. Machine Learning

### What It Is
Machine learning is the study of algorithms that improve through experience. Rather than being explicitly programmed with rules, ML systems learn patterns from data.

### Paradigms

#### Supervised Learning
Learns a mapping from inputs to outputs using labeled training examples.
- **Classification** — predicting discrete categories (spam vs not spam, image labels)
- **Regression** — predicting continuous values (price, temperature)
- **Key algorithms**: linear regression, logistic regression, decision trees, random forests, support vector machines (SVMs), k-nearest neighbors (KNN)

#### Unsupervised Learning
Finds structure in unlabeled data without predefined outputs.
- **Clustering** — grouping similar data points (K-means, DBSCAN, hierarchical clustering)
- **Dimensionality reduction** — compressing data while preserving structure (PCA, t-SNE, UMAP)
- **Anomaly detection** — identifying unusual patterns

#### Reinforcement Learning
An agent learns to make decisions by taking actions in an environment and receiving rewards or penalties.
- **Key concepts**: state, action, reward, policy, value function
- **Algorithms**: Q-learning, SARSA, policy gradient methods, PPO (Proximal Policy Optimization)
- **Notable applications**: game playing (AlphaGo, Atari), robotics, RLHF for language models
- **Landmark**: AlphaGo (Silver et al., 2016) — defeated world champion Go player using deep RL

#### Semi-supervised and Self-supervised Learning
- **Semi-supervised** — combines small amounts of labeled data with large amounts of unlabeled data
- **Self-supervised** — creates supervision signal from the data itself (e.g., predicting masked words, next-token prediction). This is the paradigm behind modern LLM pre-training

### Core Concepts

#### Bias-Variance Tradeoff
- **Bias** — error from oversimplified assumptions (underfitting)
- **Variance** — error from sensitivity to training data fluctuations (overfitting)
- The goal is to find the sweet spot between the two

#### Overfitting and Regularization
- **Overfitting** — model memorizes training data but fails to generalize
- **Regularization techniques**: L1/L2 penalties, dropout, early stopping, data augmentation

#### Loss Functions and Optimization
- **Loss function** — measures how wrong a model's predictions are (MSE, cross-entropy, etc.)
- **Gradient descent** — iteratively adjusts parameters to minimize loss
- **Stochastic Gradient Descent (SGD)** — uses random subsets (mini-batches) for efficiency
- **Adam optimizer** (Kingma & Ba, 2015) — adaptive learning rate, most widely used in deep learning

### Landmark Papers
- "A Few Useful Things to Know About Machine Learning" — Pedro Domingos, 2012. Accessible overview of key ML principles
- "Random Forests" — Leo Breiman, 2001. Ensemble method still widely used
- "Support-Vector Networks" — Cortes & Vapnik, 1995. Foundation of SVM theory

---

## 3. Deep Learning

### What It Is
Deep learning uses neural networks with multiple layers (hence "deep") to learn hierarchical representations of data. Each layer transforms the input, building increasingly abstract features.

### Neural Network Basics

#### Neurons and Layers
- **Neuron**: takes weighted inputs, applies an activation function, produces output
- **Layers**: input layer → hidden layers → output layer
- **Activation functions**: ReLU (most common), sigmoid, tanh, softmax (for classification output)

#### Backpropagation
The algorithm that makes training deep networks possible. It computes how much each weight contributed to the error and adjusts weights accordingly using the chain rule of calculus.

**Landmark paper**: "Learning representations by back-propagating errors" — Rumelhart, Hinton, Williams, 1986

#### Vanishing/Exploding Gradients
A key challenge in training deep networks — gradients can shrink to near-zero or grow extremely large as they propagate through many layers. Solutions include:
- ReLU activation (mitigates vanishing gradients)
- Batch normalization (Ioffe & Szegedy, 2015)
- Residual connections / skip connections (He et al., 2015)
- Gradient clipping

### Architectures

#### CNNs (Convolutional Neural Networks)
Specialized for grid-structured data (images, audio spectrograms).
- **Convolution layers** — learn local patterns (edges, textures) using sliding filters
- **Pooling layers** — reduce spatial dimensions
- **Key property**: translation invariance — recognizes patterns regardless of position
- **Key models**: LeNet (1989), AlexNet (2012), VGG (2014), ResNet (2015), EfficientNet (2019)
- **Landmark paper**: "ImageNet Classification with Deep Convolutional Neural Networks" — Krizhevsky, Sutskever, Hinton, 2012 (AlexNet)

#### RNNs (Recurrent Neural Networks)
Process sequential data by maintaining a hidden state across time steps.
- **Vanilla RNN** — suffers from vanishing gradient problem for long sequences
- **LSTM (Long Short-Term Memory)** — uses gates (forget, input, output) to selectively remember/forget information. Hochreiter & Schmidhuber, 1997
- **GRU (Gated Recurrent Unit)** — simplified LSTM variant. Cho et al., 2014
- **Largely replaced by Transformers** for most NLP tasks since 2017

#### Transformers
See [modern-ai.md](modern-ai.md) for detailed coverage. The architecture that powers modern LLMs, based on self-attention rather than recurrence.

#### GANs (Generative Adversarial Networks)
Two networks trained against each other:
- **Generator** — creates fake data
- **Discriminator** — tries to distinguish real from fake
- Training is a minimax game — both improve together
- **Applications**: image generation, style transfer, data augmentation
- **Landmark paper**: "Generative Adversarial Nets" — Goodfellow et al., 2014

#### Autoencoders and VAEs
- **Autoencoder** — learns compressed representations by encoding then decoding data
- **Variational Autoencoder (VAE)** — adds probabilistic structure, enables generation of new data
- **Landmark paper**: "Auto-Encoding Variational Bayes" — Kingma & Welling, 2013

#### Diffusion Models
Generate data by learning to reverse a gradual noising process.
- Behind modern image generators (Stable Diffusion, DALL-E, Midjourney)
- **Landmark paper**: "Denoising Diffusion Probabilistic Models" — Ho, Jain, Abbeel, 2020

---

## 4. Natural Language Processing (NLP)

### Evolution of NLP

#### Rule-based Era (1950s–1990s)
- Hand-crafted grammars and rules
- Pattern matching, regular expressions
- Limited to narrow domains

#### Statistical NLP (1990s–2010s)
- **Bag-of-words** — represent text as word frequency vectors (ignores order)
- **TF-IDF** — weight words by importance across documents
- **N-gram models** — predict next word based on previous N words
- **Topic models** — LDA (Latent Dirichlet Allocation), Blei et al., 2003

#### Word Embeddings (2013–2017)
Dense vector representations where similar words are close in vector space.
- **Word2Vec** (Mikolov et al., 2013) — Skip-gram and CBOW architectures. Trained on word co-occurrence. Showed linear relationships (king - man + woman = queen)
- **GloVe** (Pennington et al., 2014) — Global Vectors, combines co-occurrence statistics with embedding learning
- **FastText** (Bojanowski et al., 2017) — handles subword information, works with out-of-vocabulary words

#### Pre-trained Language Models (2018–present)
- **ELMo** (Peters et al., 2018) — contextual embeddings (same word gets different vectors in different contexts)
- **BERT** (Devlin et al., 2018) — bidirectional pre-training with masked language modeling. Breakthrough for NLP benchmarks
- **GPT series** (Radford et al., 2018+) — autoregressive pre-training, demonstrated few-shot and zero-shot abilities
- **T5** (Raffel et al., 2020) — unified text-to-text framework for all NLP tasks

### Core NLP Tasks
- **Text classification** — sentiment analysis, spam detection, topic categorization
- **Named Entity Recognition (NER)** — identifying people, places, organizations in text
- **Machine translation** — converting text between languages
- **Question answering** — extractive (find answer in text) vs generative (generate answer)
- **Summarization** — extractive (select key sentences) vs abstractive (generate new text)
- **Text generation** — open-ended generation, completion, creative writing

### Landmark Papers
- "Efficient Estimation of Word Representations in Vector Space" — Mikolov et al., 2013 (Word2Vec)
- "Attention Is All You Need" — Vaswani et al., 2017 (Transformer)
- "BERT: Pre-training of Deep Bidirectional Transformers" — Devlin et al., 2018
- "Language Models are Few-Shot Learners" — Brown et al., 2020 (GPT-3)

---

## 5. Key Figures

- **Alan Turing** (1912–1954) — foundational theory of computation, Turing Test
- **Geoffrey Hinton** — backpropagation, deep belief networks, Boltzmann machines. "Godfather of AI". Turing Award 2018
- **Yann LeCun** — CNNs, self-supervised learning, Chief AI Scientist at Meta. Turing Award 2018
- **Yoshua Bengio** — deep learning theory, attention mechanisms, sequence models. Turing Award 2018
- **Fei-Fei Li** — ImageNet dataset, democratizing computer vision
- **Andrew Ng** — popularized ML education (Coursera), co-founded Google Brain
- **Ian Goodfellow** — invented GANs
- **Ilya Sutskever** — co-founded OpenAI, AlexNet co-author, sequence-to-sequence models
- **Andrej Karpathy** — ML education, former Tesla AI lead, former OpenAI

---

## 6. Recommended Starting Points

For newcomers to AI research:
1. Start with ML fundamentals (bias-variance, loss functions, gradient descent)
2. Understand neural network basics (neurons, backpropagation)
3. Learn the Transformer architecture — it's the foundation of everything modern
4. Then branch into specific areas: LLMs, RAG, agents, etc.
