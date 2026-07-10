# Text Analysis & Generative AI (TA-GAI)

This repository contains a collection of Python implementations, models, and scripts for Text Analysis (TA) and Generative Artificial Intelligence (GAI). The codebase covers foundational natural language processing (NLP) techniques, sequential modeling, embeddings, and modern deep generative architectures.

## 🚀 Key Contents

### 1. Text Analysis & NLP Foundations
*   **Topic Modeling:** [LDA_implementation (1).py](./LDA_implementation%20(1).py) and [code_gensim (1).py](./code_gensim%20(1).py) for Latent Dirichlet Allocation.
*   **Sequence Tagging:** [train_pos_using_hmm (2).py](./train_pos_using_hmm%20(2).py) and [train_ner_using_hmm (2).py](./train_ner_using_hmm%20(2).py) using Hidden Markov Models (HMMs) for POS tagging and Named Entity Recognition (NER).
*   **Feature Extraction & Classification:** Native implementations of [nb_implementation (1).py](./nb_implementation%20(1).py) (Naive Bayes) and [tfidf (1).py](./tfidf%20(1).py) (TF-IDF).
*   **Word Embeddings:** Keras Embedding Layers, CBOW training, and GloVe vectors ([read_glove (1).py](./read_glove%20(1).py), [example6_training_a_simple_cbow (1).py](./example6_training_a_simple_cbow%20(1).py)).

### 2. Deep Learning & Sequence Models
*   **Recurrent Architectures:** Simple and bidirectional RNNs, LSTMs, and sequence processing pipelines.
*   **Transformers:** [transformer_implementation (1).py](./transformer_implementation%20(1).py) and [MHA_in_time_series (1).py](./MHA_in_time_series%20(1).py) showcasing custom Multi-Head Attention mechanisms.

### 3. Generative AI Models
*   **Autoregressive Models:** [NADE_generative_example (1).py](./NADE_generative_example%20(1).py).
*   **Variational Autoencoders:** [variational autoencoder generative example (1).py](./variational%20autoencoder%20generative%20example%20(1).py).
*   **Generative Adversarial Networks:** [gan_example (1).py](./gan_example%20(1).py).
*   **Normalizing Flows & Diffusion:** [normalizing_flow_example.py](./normalizing_flow_example.py) and [score_model_example (1).py](./score_model_example%20(1).py).

## 🛠️ Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/katkurigopi05/TA-GAI.git
   cd TA-GAI
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
