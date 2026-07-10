#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Text cleaning for bitcointalk posts
"""

import pandas as pd
import re
from collections import Counter
import nltk
from nltk.corpus import stopwords

# Download NLTK stopwords quietly
nltk.download('stopwords', quiet=True)

# Load the CSV file
file_path = r"/Users/gopikrishnareddykatkuri/Downloads/bitcointalk.csv"
output_path = r"/Users/gopikrishnareddykatkuri/Downloads/bitcointalk_cleaned.csv"

df = pd.read_csv(file_path)

# Make sure the text column exists
if 'Text' not in df.columns:
    raise ValueError("Column 'Text' not found in the CSV file.")

# Question 1:
# Exclude the shared topic words:
# 'bitcoin', 'btc', 'price', 'market', 'year', 'time'
remove_words_q1 = {'bitcoin', 'btc', 'price', 'market', 'year', 'time'}

# Question 2:
# Exclude the common social media words:
# 'think', 'would', 'like', 'go', 'people', 'get', 'see'
remove_words_q2 = {'think', 'would', 'like', 'go', 'people', 'get', 'see'}

# Question 3:
# Remove other common English stop words
stop_words_q3 = set(stopwords.words('english'))

# Combine all words to remove from Questions 1, 2, and 3
all_stopwords = remove_words_q1.union(remove_words_q2).union(stop_words_q3)

def clean_text(text):
    # Handle missing values
    if pd.isna(text):
        return []

    text = str(text)

    # Question 4:
    # Remove all URLs using re.sub
    text = re.sub(r'http\S+|https\S+|www\S+', ' ', text)

    # Question 5:
    # Make text lowercase
    text = text.lower()

    # Question 5:
    # Remove all non-alphabetic characters
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Split text into words
    words = text.split()

    # Questions 1, 2, and 3:
    # Remove custom words and stop words
    words = [word for word in words if word not in all_stopwords]

    return words

# Apply cleaning only to the text column
df['clean_tokens'] = df['Text'].apply(clean_text)

# Question 6:
# Find the 5 least common words in all cleaned text
all_words = [word for tokens in df['clean_tokens'] for word in tokens]
word_counts = Counter(all_words)

# Sort by frequency first, then alphabetically
least_common_5 = [word for word, count in sorted(word_counts.items(), key=lambda x: (x[1], x[0]))[:5]]

print("5 least common words:", least_common_5)

# Question 6:
# Remove the 5 least common words from all text
df['clean_tokens'] = df['clean_tokens'].apply(
    lambda tokens: [word for word in tokens if word not in least_common_5]
)

# Join cleaned words back into a sentence
df['Cleaned_Text'] = df['clean_tokens'].apply(lambda tokens: ' '.join(tokens))

# Remove helper column
df.drop(columns=['clean_tokens'], inplace=True)

# Save the cleaned file
df.to_csv(output_path, index=False)

print("\nCleaning complete.")
print("Saved file to:", output_path)
print(df[['Text', 'Cleaned_Text']].head())


#Task 2:
#Train a topic model with 10 topics for the bitcointalk posts,
#then add:
#1. 10 topic-distribution columns
#2. top topic label column
#3. topic concentration column using entropy


import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

# Load the cleaned CSV file from Task 1

file_path = r"/Users/gopikrishnareddykatkuri/Downloads/bitcointalk_cleaned.csv"
output_path = r"/Users/gopikrishnareddykatkuri/Downloads/bitcointalk_task2.csv"

df = pd.read_csv(file_path)

# Make sure the cleaned text column exists
if 'Cleaned_Text' not in df.columns:
    raise ValueError("Column 'Cleaned_Text' not found. Please run Task 1 first.")

# Fill missing values if any
df['Cleaned_Text'] = df['Cleaned_Text'].fillna('')

# Build document-term matrix

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['Cleaned_Text'])


# Train topic model
# 10 topics
# batch size = 20
# epochs = 100

lda_model = LatentDirichletAllocation(
    n_components=10,          # number of topics
    learning_method='online', # allows batch training
    batch_size=20,            # batch size required in the task
    max_iter=100,             # 100 epochs / iterations
    random_state=42
)

lda_model.fit(X)

# Get topic distribution for each post
topic_distributions = lda_model.transform(X)


# Question 1:
# Add the topic distribution of the 10 topics
# as 10 extra columns in the CSV file

for i in range(10):
    df[f'Topic_{i}'] = topic_distributions[:, i]

# Question 2:
# Add another column indicating the topic label
# with the highest weight

df['Top_Topic_Label'] = np.argmax(topic_distributions, axis=1)


# Question 3:
# Add another column calculating topic concentration
# using the entropy method
#
# Entropy formula:
# H = -sum(p * log(p))
#
# Normalized entropy:
# H_norm = H / log(K), where K = number of topics
#
# Topic concentration:
# Concentration = 1 - H_norm
#
# Higher concentration = post is focused on fewer topics
# Lower concentration = post is spread across many topics

def topic_concentration(probs):
    probs = np.array(probs, dtype=float)
    
    # Avoid log(0) by adding a very small value
    probs = np.clip(probs, 1e-12, 1.0)
    
    entropy = -np.sum(probs * np.log(probs))
    max_entropy = np.log(len(probs))
    concentration = 1 - (entropy / max_entropy)
    
    return concentration

df['Topic_Concentration'] = [topic_concentration(row) for row in topic_distributions]


# Optional:
# Print top words for each topic

feature_names = vectorizer.get_feature_names_out()

print("\nTop words for each topic:\n")
for topic_idx, topic in enumerate(lda_model.components_):
    top_word_indices = topic.argsort()[-10:][::-1]
    top_words = [feature_names[i] for i in top_word_indices]
    print(f"Topic {topic_idx}: {', '.join(top_words)}")


# Save the final CSV file

df.to_csv(output_path, index=False)

print("\nTask 2 complete.")
print("Saved file to:", output_path)

# Show first few rows with new columns
print(df[['Cleaned_Text', 'Top_Topic_Label', 'Topic_Concentration']].head())





"""
Task 3:
Measure the novelty of each post relative to the other posts
within the same thread using topic distribution vectors.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# Load the CSV file from Task 2

file_path = r"/Users/gopikrishnareddykatkuri/Downloads/bitcointalk_task2.csv"
output_path = r"/Users/gopikrishnareddykatkuri/Downloads/bitcointalk_task3.csv"

df = pd.read_csv(file_path)


# Check that required columns exist

if 'threadid' not in df.columns:
    raise ValueError("Column 'threadid' not found in the dataset.")

topic_columns = [f'Topic_{i}' for i in range(10)]

for col in topic_columns:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found. Please run Task 2 first.")


# Create an empty list to store novelty scores

novelty_scores = []

# Loop through each post in the dataset

for idx, row in df.iterrows():

    # Question 1:
    # Identify all other posts that share the same threadid
    # Exclude the focal post itself
    same_thread_posts = df[(df['threadid'] == row['threadid']) & (df.index != idx)]

    # If there are no other posts in the same thread,
    # novelty score cannot be computed
    if same_thread_posts.empty:
        novelty_scores.append(np.nan)
        continue

    # Get the focal post's topic distribution vector
    focal_vector = row[topic_columns].values.astype(float).reshape(1, -1)

    # Question 2:
    # Compute the average topic distribution vector
    # of the other posts in the same thread
    avg_vector = same_thread_posts[topic_columns].mean(axis=0).values.astype(float).reshape(1, -1)

    # Verify that the averaged topic distribution vector still sums to 1
    avg_sum = avg_vector.sum()
    print(f"Post index {idx} | Thread {row['threadid']} | Average vector sum = {avg_sum:.6f}")

    # Optional strict check
    if not np.isclose(avg_sum, 1.0, atol=1e-6):
        print(f"Warning: average topic vector for post index {idx} does not sum exactly to 1.")

    # Question 3:
    # Calculate the novelty score as the cosine similarity
    # between the focal post vector and the average vector
    novelty_score = cosine_similarity(focal_vector, avg_vector)[0][0]

    novelty_scores.append(novelty_score)

# Add the computed novelty score as a new column
# in the dataset

df['Novelty_Score'] = novelty_scores


# Save the updated dataset

df.to_csv(output_path, index=False)

print("\nTask 3 complete.")
print("Saved file to:", output_path)

# Show first few rows
print(df[['threadid'] + topic_columns + ['Novelty_Score']].head())






"""
Task 4:
Use pre-trained GloVe word embeddings to build a simple
semantic job-resume matching system.
"""

import numpy as np
import re
from sklearn.metrics.pairwise import cosine_similarity

# Load the pre-trained GloVe embeddings
# glove.2024.wikigiga.50d.txt,

glove_file = r"/Users/gopikrishnareddykatkuri/Downloads/glove.2024.wikigiga.50d.txt"

# Example job description and resumes

job_description = "Looking for a machine learning engineer with experience in Python and deep learning."

resumes = [
    "Experienced software engineer skilled in Java and backend systems.",
    "Data scientist with strong background in machine learning and Python.",
    "Marketing specialist with experience in social media campaigns.",
    "AI researcher working on deep learning and neural networks."
]


# Preprocess text:
# convert to lowercase and remove non-alphabetic characters

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    return tokens


# Load GloVe embeddings into a dictionary
# Each word is mapped to its 50-dimensional vector
# Skip malformed lines safely

embeddings = {}
embedding_dim = 50
bad_lines = 0

with open(glove_file, 'r', encoding='utf-8', errors='ignore') as f:
    for line_number, line in enumerate(f, start=1):
        values = line.strip().split()

        # Skip empty lines
        if not values:
            continue

        word = values[0]
        vector_values = values[1:]

        # Keep only lines with exactly 50 numbers
        if len(vector_values) != embedding_dim:
            bad_lines += 1
            continue

        try:
            vector = np.asarray(vector_values, dtype='float32')
            embeddings[word] = vector
        except ValueError:
            bad_lines += 1
            continue

print("Number of word vectors loaded:", len(embeddings))
print("Embedding dimension:", embedding_dim)
print("Number of skipped malformed lines:", bad_lines)


# Question 1:
# Represent the job description and each resume
# using word embeddings
#
# Method:
# Take the average of all word vectors in the text

def get_text_embedding(text, embeddings, embedding_dim):
    tokens = preprocess_text(text)

    # Keep only words that exist in GloVe
    valid_vectors = [embeddings[word] for word in tokens if word in embeddings]

    # If no valid words exist, return a zero vector
    if len(valid_vectors) == 0:
        return np.zeros(embedding_dim, dtype='float32')

    # Average word vectors to represent the whole text
    return np.mean(valid_vectors, axis=0)

# Compute embedding for the job description
job_vector = get_text_embedding(job_description, embeddings, embedding_dim)

# Compute embeddings for all resumes
resume_vectors = [get_text_embedding(resume, embeddings, embedding_dim) for resume in resumes]


# Question 2:
# Compute semantic similarity scores between the
# job description and each resume
#
# Method:
# Use cosine similarity

similarity_scores = []

for resume_vector in resume_vectors:
    score = cosine_similarity(
        job_vector.reshape(1, -1),
        resume_vector.reshape(1, -1)
    )[0][0]

    similarity_scores.append(score)

# Rank resumes by similarity score

ranked_results = sorted(
    list(zip(resumes, similarity_scores)),
    key=lambda x: x[1],
    reverse=True
)


# Question 3:
# Identify the best-matching resume based on
# the highest semantic similarity score

best_resume = ranked_results[0][0]
best_score = ranked_results[0][1]


# Print all results
print("\nJob Description:")
print(job_description)

print("\nResume Similarity Scores:")
for i, (resume, score) in enumerate(ranked_results, start=1):
    print(f"\nRank {i}")
    print("Resume:", resume)
    print("Similarity Score:", round(score, 4))

print("\nBest-Matching Resume:")
print(best_resume)
print("Best Similarity Score:", round(best_score, 4))





"""
Task 5:
Build a neural classifier that predicts whether a sentence
belongs to news, fiction, or romance.

This version uses NumPy instead of TensorFlow to avoid
the TensorFlow import crash in Spyder.
"""

import nltk
import numpy as np
import pandas as pd
import re

from nltk.corpus import brown
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


# Download the Brown corpus if needed

nltk.download('brown', quiet=True)


# Load the dataset
# Correct syntax:
# for cat in ["news", "fiction", "romance"]:

data = []

for cat in ["news", "fiction", "romance"]:
    for sent in brown.sents(categories=cat):
        data.append((" ".join(sent), cat))

df = pd.DataFrame(data, columns=["sentence", "category"])

print("Total number of sentences:", len(df))
print(df.head())


# Basic text preprocessing

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    return tokens

df["tokens"] = df["sentence"].apply(preprocess_text)


# Build vocabulary from all tokens
# Reserve 0 for padding/unknown

vocab = {}
for tokens in df["tokens"]:
    for token in tokens:
        if token not in vocab:
            vocab[token] = len(vocab) + 1

vocab_size = len(vocab) + 1
print("Vocabulary size:", vocab_size)

# Convert tokens to integer ids
def tokens_to_ids(tokens, vocab):
    return [vocab.get(token, 0) for token in tokens]

df["token_ids"] = df["tokens"].apply(lambda x: tokens_to_ids(x, vocab))


# Prepare inputs and labels

X = df["token_ids"].values
y = df["category"].values

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)


# Train-test split: 80% / 20%

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)


# Question 1:
# Embedding layer to map tokens into word vectors
#
# Here we create a trainable embedding matrix:
# shape = (vocab_size, embedding_dim)

embedding_dim = 50
num_classes = 3

np.random.seed(42)

embedding_matrix = np.random.normal(
    loc=0.0,
    scale=0.1,
    size=(vocab_size, embedding_dim)
)

# Padding/unknown token vector set to zeros
embedding_matrix[0] = np.zeros(embedding_dim)


# Question 3:
# Final classifier using the sentence vector
# to predict the category
#
# We use:
# sentence_vector -> linear layer -> softmax

W = np.random.normal(0, 0.1, size=(embedding_dim, num_classes))
b = np.zeros(num_classes)

# Helper functions

def softmax(z):
    z = z - np.max(z)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z)

def one_hot(label, num_classes):
    vec = np.zeros(num_classes)
    vec[label] = 1
    return vec

def forward_pass(token_ids):
    """
    Question 2:
    Average the word vectors to form a sentence vector
    """
    if len(token_ids) == 0:
        sentence_vector = np.zeros(embedding_dim)
    else:
        word_vectors = embedding_matrix[token_ids]
        sentence_vector = np.mean(word_vectors, axis=0)

    logits = np.dot(sentence_vector, W) + b
    probs = softmax(logits)

    return sentence_vector, probs

def predict(token_ids):
    _, probs = forward_pass(token_ids)
    return np.argmax(probs)


# Training settings

learning_rate = 0.05
epochs = 5


# Train the neural classifier with simple SGD

for epoch in range(epochs):
    total_loss = 0.0

    # Shuffle training data each epoch
    indices = np.arange(len(X_train))
    np.random.shuffle(indices)

    for idx in indices:
        token_ids = X_train[idx]
        true_label = y_train[idx]

        # Forward pass
        sentence_vector, probs = forward_pass(token_ids)

        # True label as one-hot vector
        y_true = one_hot(true_label, num_classes)

        # Cross-entropy loss
        loss = -np.sum(y_true * np.log(probs + 1e-12))
        total_loss += loss

        # Gradient for softmax classifier
        dlogits = probs - y_true

        # Gradients for classifier parameters
        dW = np.outer(sentence_vector, dlogits)
        db = dlogits

        # Gradient for sentence vector
        dsentence = np.dot(W, dlogits)

        # Backprop into embedding layer
        # Since sentence vector is the average of word vectors,
        # each token gets dsentence / len(token_ids)
        if len(token_ids) > 0:
            dembed = dsentence / len(token_ids)

            for token_id in token_ids:
                if token_id != 0:
                    embedding_matrix[token_id] -= learning_rate * dembed

        # Update classifier weights
        W -= learning_rate * dW
        b -= learning_rate * db

    avg_loss = total_loss / len(X_train)
    print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")


# Evaluate on the test set

y_pred = [predict(token_ids) for token_ids in X_test]
test_accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", round(test_accuracy, 4))

# Show some sample predictions

sample_sentences = [
    "The president gave a speech about the economy today.",
    "She looked into his eyes and smiled softly.",
    "The old house stood quietly at the end of the road."
]

print("\nSample Predictions:")
for sentence in sample_sentences:
    tokens = preprocess_text(sentence)
    token_ids = tokens_to_ids(tokens, vocab)
    pred_label = predict(token_ids)
    pred_name = label_encoder.inverse_transform([pred_label])[0]

    print("Sentence:", sentence)
    print("Predicted Category:", pred_name)
    print()