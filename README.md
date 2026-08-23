# Text Analysis & Generative AI (TA-GAI)

This repository contains implementations, models, and scripts covering foundational Text Analysis (TA) techniques and advanced Generative Artificial Intelligence (GAI) models. The project serves as an educational and practical guide to natural language processing, embeddings, sequence models, and deep generative networks.

---

## 📂 Repository Contents

### 1. Text Analysis & NLP Foundations

This section includes implementations of classic NLP algorithms, feature extraction techniques, and rule-based preprocessing tools:

*   **Topic Modeling:**
    *   [LDA_implementation (1).py](./LDA_implementation%20(1).py): Custom implementation of Latent Dirichlet Allocation (LDA) for topic modeling.
    *   [code_gensim (1).py](./code_gensim%20(1).py): Topic extraction using the Gensim library.
*   **Sequence Tagging (HMMs):**
    *   [train_pos_using_hmm (2).py](./train_pos_using_hmm%20(2).py): Implementation of Hidden Markov Models (HMM) for Part-of-Speech (POS) tagging.
    *   [train_ner_using_hmm (2).py](./train_ner_using_hmm%20(2).py): HMM implementation applied to Named Entity Recognition (NER).
*   **Feature Extraction & Classifiers:**
    *   [nb_implementation (1).py](./nb_implementation%20(1).py): Custom Naive Bayes classifier.
    *   [tfidf (1).py](./tfidf%20(1).py): Step-by-step TF-IDF vectorization.
    *   [code_sentiment_analysis (1).py](./code_sentiment_analysis%20(1).py): Sentiment prediction models.
*   **NLTK & Preprocessing Helpers:**
    *   [nltk_pos (1).py](./nltk_pos%20(1).py), [nltk_ner (1).py](./nltk_ner%20(1).py), [nltk_np (1).py](./nltk_np%20(1).py), [chunking (1).py](./chunking%20(1).py): NLTK-based POS tagging, Chunking, and NER examples.
    *   [re.py](./re.py): Common text-cleaning patterns and regular expression parsing.
    *   [n-gram_nb_text_generation (1).py](./n-gram_nb_text_generation%20(1).py): Basic text generation using n-gram language models.

### 2. Word Embeddings & Semantic Representation

Scripts that demonstrate how to represent text features using continuous vector spaces (Word2Vec, GloVe, and Keras Embedding Layers):

*   **Embedding Layer Tutorials:**
    *   [example1_embeddinglayer (1).py](./example1_embeddinglayer%20(1).py) to [example4_sentiment_prediction_using_embedding_layer (1).py](./example4_sentiment_prediction_using_embedding_layer%20(1).py): Step-by-step creation and usage of embedding layers in Keras for classification.
*   **Word2Vec & GloVe:**
    *   [example5_training_a_simple_glove (1).py](./example5_training_a_simple_glove%20(1).py): Training a basic GloVe model.
    *   [example6_training_a_simple_cbow (1).py](./example6_training_a_simple_cbow%20(1).py): Training a Continuous Bag of Words (CBOW) representation.
    *   [examples_using_pretrained_embedding (1).py](./examples_using_pretrained_embedding%20(1).py), [read_glove (1).py](./read_glove%20(1).py): Loading and querying pretrained GloVe word embeddings.
    *   [w2v_utils (3).py](./w2v_utils%20(3).py): Helper utilities for manipulating Word2Vec/GloVe vectors.

### 3. Neural Networks & Sequential Architectures

Models demonstrating feedforward, recurrent, and attention-based neural network architectures:

*   **Feedforward & Recurrent Networks:**
    *   [classification_one_hidden_layer (1).py](./classification_one_hidden_layer%20(1).py): Feedforward neural network with a single hidden layer implemented from scratch.
    *   [simple_bidirectional_rnn (2).py](./simple_bidirectional_rnn%20(2).py): Bidirectional Recurrent Neural Network (RNN) sequence modeling.
    *   [avg_sequence (2).py](./avg_sequence%20(2).py): Averaged sequence representations for text classifications.
*   **Transformers & Attention:**
    *   [transformer_implementation (1).py](./transformer_implementation%20(1).py): Complete implementation of the Transformer model (Attention is All You Need) including Encoder, Decoder, and Multi-Head Attention.
    *   [tensorflow_MHA_layer (1).py](./tensorflow_MHA_layer%20(1).py): Building blocks using TensorFlow's built-in Multi-Head Attention layer.
    *   [MHA_in_time_series (1).py](./MHA_in_time_series%20(1).py): Application of Multi-Head Attention (MHA) to sequential time-series forecasting.

### 4. Generative AI & Probabilistic Models

Deep generative models implemented using TensorFlow/Keras:

*   **Autoregressive Models:**
    *   [NADE_generative_example (1).py](./NADE_generative_example%20(1).py): Neural Autoregressive Density Estimator (NADE) for high-dimensional distribution modeling.
*   **Variational Autoencoders (VAE):**
    *   [variational autoencoder generative example (1).py](./variational%20autoencoder%20generative%20example%20(1).py): Probabilistic latent variable generation with VAEs.
*   **Generative Adversarial Networks (GAN):**
    *   [gan_example (1).py](./gan_example%20(1).py): Basic GAN setup showcasing synthetic sample generation.
*   **Normalizing Flows:**
    *   [normalizing_flow_example.py](./normalizing_flow_example.py): Implementation of the **NICE** (Non-linear Independent Components Estimation) normalizing flow model.
*   **Score-Based Generative Models:**
    *   [score_model_example (1).py](./score_model_example%20(1).py): Score-based modeling using direct score matching to model multi-modal Gaussian distributions.

### 5. Course Homework Assignments

Solutions and templates for the course projects:

*   [RN7945HW1TAGAI.py](./RN7945HW1TAGAI.py): Homework 1 containing preprocessing pipelines (spaCy/NLTK), Regex scraping, POS Analysis, TF-IDF Trend Analysis, POS tagging with Iterative Conditional Modes (ICM), and Naive Bayes name classification.
*   [RN7945TAGAIHW2.py](./RN7945TAGAIHW2.py): Homework 2 covering text cleaning on Bitcointalk forum data, LDA Topic distribution/entropy computation, Resume embedding matching via Cosine Similarity, and training a neural text classifier from scratch with NumPy.
*   [RN7945_TAGAI_HW3.py](./RN7945_TAGAI_HW3.py): Homework 3 covering Attention scaling math, PyTorch word-level Transformer decoder, website-session customer-behavior model using NADE, customer-support escalation NADE analysis, and Langevin-generation dynamics comparison.

### 6. Datasets & Miscellaneous

*   `bitcointalk (2).csv`: Forum posts dataset.
*   `spamvsham (1).csv`: SMS spam classification dataset.
*   `train_emoji (2).csv` / `test_emoji (3).csv`: Emoji predictor datasets.
*   `deep_learning_excel_demo.xlsx`: Interactive representation of deep learning mathematics in Excel.

---

## 🛠️ Getting Started

### Prerequisites

Clone the repository and install the standard ML/NLP libraries:

```bash
git clone https://github.com/katkurigopi05/TA-GAI.git
cd TA-GAI
pip install -r requirements.txt
```

*(Ensure you have Python 3.8+ and standard backends like TensorFlow or PyTorch installed).*

## Running it

Every file is standalone — there is no package to install and no entry point.
Run whichever topic you want to look at:

```bash
pip install numpy pandas tensorflow torch scikit-learn nltk gensim matplotlib

python "tfidf (1).py"
python "LDA_implementation (1).py"
python "transformer_implementation (1).py"
python "gan_example (1).py"
```

Two things need a download before they run:

- **GloVe vectors** — see `link_to_download_pretrained_glove_embedding (1).txt`.
  The scripts expect a local path; edit it at the top of the file.
- **NLTK corpora** — `python -c "import nltk; nltk.download('punkt')"` and
  similar, depending on the script.

The datasets used by the examples are committed alongside them
(`bitcointalk (2).csv`, `spamvsham (1).csv`, `train_emoji (2).csv`).

The homework files (`RN7945*.py`) are the applied versions — each one chains
several of the individual topics into a full pipeline.

## Libraries & Methods

Scanned every `.py` file (44 files, 8,594 lines) — this is the widest stack
in any of these repos, which matches the repo's own scope across NLP,
embeddings and generative models.

**Classical NLP** — `nltk` (`word_tokenize`, `stopwords`, `PorterStemmer`,
`sent_tokenize`, `pos_tag`, `ngrams`, `bigrams`, `NaiveBayesClassifier`,
`SentimentIntensityAnalyzer`), `sklearn.feature_extraction.text
.TfidfVectorizer` / `CountVectorizer`, `sklearn.metrics.pairwise
.cosine_similarity`.

**Topic modeling** — `gensim.corpora`, `LdaModel`, `CoherenceModel` — this is
the library implementation the hand-rolled `LDA_implementation.py` is
compared against.

**Sentiment, three different tools** — `flair.models.TextClassifier`,
`vaderSentiment.SentimentIntensityAnalyzer`, `nrclex.NRCLex`. Comparing three
independent sentiment methods against each other, rather than picking one, is
a deliberate choice worth noting.

**Deep learning** — `tensorflow`/`keras` (`Embedding`, `Dense`, `Dropout`,
`Sequential`, `Model` — both the Sequential and functional APIs are used) and
`torch` for the PyTorch transformer implementation.

**Generative models** — the `encoder` module (`AddNormalization`,
`FeedForward`) backs the from-scratch transformer; separate scripts implement
NADE, a VAE, a GAN and a normalizing flow, per the repository layout above.
