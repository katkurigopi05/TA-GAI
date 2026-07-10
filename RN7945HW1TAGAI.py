"""
BAN 675 Homework 1

   python -m spacy download en_core_web_sm
"""

# %% Common imports and helper functions
import os
import re
import sys
import math
import random
import subprocess
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nltk
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)


# -----------------------------
# Helper: download NLTK data
# -----------------------------
def ensure_nltk_resource(resource_name, resource_path=None):
    """
    Checks whether an NLTK resource exists. If not, attempts to download it.
    """
    try:
        if resource_path is None:
            nltk.data.find(resource_name)
        else:
            nltk.data.find(resource_path)
    except LookupError:
        print(f"Downloading NLTK resource: {resource_name}")
        nltk.download(resource_name, quiet=True)


# -----------------------------
# Helper: load spaCy model
# -----------------------------
def load_spacy_model(model_name="en_core_web_sm"):
    """
    Loads a spaCy model. If not installed, prints a clear message.
    """
    try:
        import spacy
        return spacy.load(model_name)
    except Exception:
        print("\nspaCy model not found.")
        print("Install it once using this command in Anaconda Prompt / terminal:")
        print(f"{sys.executable} -m spacy download {model_name}\n")
        raise


# -----------------------------
# Helper: clean text
# -----------------------------
def basic_clean_text(text, stop_words=None):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    if stop_words is not None:
        tokens = [tok for tok in tokens if tok not in stop_words]
    return " ".join(tokens)


print("BAN 675 Homework 1 - Spyder-ready solutions")
print("=" * 70)


# %% Task 1 - Text Preprocessing
        
import nltk
import spacy
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter

# Download required NLTK resources
nltk.download("punkt")
nltk.download("stopwords")

# Load spaCy model
# Make sure this is installed:
# python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

# Input paragraph
text = """Elon Reeve Musk is a business magnate, investor and engineer. He is the founder, CEO, and lead designer of SpaceX; co-founder, CEO, and product architect of Tesla, Inc.; co-founder and CEO of Neuralink; and co-founder of PayPal. In December 2016, he was ranked 21st on the Forbes list of The World's Most Powerful People. As of August 2018, he has a net worth of $20.2 billion and is listed by Forbes as the 46th-richest person in the world. Born in Pretoria, South Africa, Musk taught himself computer programming at the age of 12. He moved to Canada when he was 17 to attend Queen's University. He transferred to the University of Pennsylvania two years later, where he received an economics degree from the Wharton School and a degree in physics from the College of Arts and Sciences. He began a Ph.D. in applied physics and material sciences at Stanford University in 1995 but dropped out after two days to pursue an entrepreneurial career. He subsequently co-founded Zip2, a web software company, which was acquired by Compaq for $340 million in 1999. Musk then founded X.com, an online bank. It merged with Confinity in 2000 and became PayPal, which was bought by eBay for $1.5 billion in October 2002."""

# Step 1: Convert to lowercase

text_lower = text.lower()

# Step 2: Tokenize text

tokens = word_tokenize(text_lower)


# Step 3: Remove stopwords, punctuation, and numbers
# Keep only alphabetic tokens

stop_words = set(stopwords.words("english"))

clean_words = [
    token for token in tokens
    if token.isalpha() and token not in stop_words
]

# Step 4: Top 5 most frequent words

word_freq = Counter(clean_words)
top5_words = word_freq.most_common(5)


# Step 5: Named Entity Recognition

doc = nlp(text)

people = []
locations = []
organizations = []

for ent in doc.ents:
    if ent.label_ == "PERSON":
        people.append(ent.text)
    elif ent.label_ == "GPE":
        locations.append(ent.text)
    elif ent.label_ == "ORG":
        organizations.append(ent.text)

# Remove duplicates while keeping order
def unique_items(items):
    seen = set()
    unique_list = []
    for item in items:
        if item not in seen:
            unique_list.append(item)
            seen.add(item)
    return unique_list

people = unique_items(people)
locations = unique_items(locations)
organizations = unique_items(organizations)

# Output
print("TASK 1 - TEXT PREPROCESSING")
print("-" * 60)

print("First 30 cleaned words:")
print(clean_words[:30])

print("\nTop 5 most frequent words:")
for word, count in top5_words:
    print(f"{word:<12} -> {count}")

print("\nNamed Entities")
print("People:")
print(people)

print("\nLocations:")
print(locations)

print("\nOrganizations:")
print(organizations)
# %% Task 2 - Regex Web Scraping

import re

html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Regex Practice Page</title>
</head>
<body>
  <h1>Regex Practice: Links and Images</h1>

  <p>
    Visit our
    <a href="https://example.com">homepage</a>,
    check the <a href='https://blog.example.com/posts/regex-basics'>blog post</a>,
    or email us at <a href="mailto:help@example.com">help@example.com</a>.
  </p>

  <p>
    External resources:
    <a class="nav" href="http://www.test.com/page?ref=123&lang=en">Test Page</a>
    <a href="/about/team.html">Team</a>
    <a href="https://cdn.example.com/files/report.pdf">Download Report</a>
  </p>

  <h2>Gallery</h2>
  <img src="images/campus.jpg" alt="Campus" />
  <img src='https://pics.example.com/photo1.png' alt="Photo 1">
  <img class="thumb" alt="Missing src should not match">
  <img src="/assets/icons/logo.svg" alt="Logo">

  <footer>
    <p>
      Follow us:
      <a href="https://twitter.com/example">Twitter</a>
      <a href="https://www.linkedin.com/company/example/">LinkedIn</a>
    </p>
  </footer>
</body>
</html>
"""

def extract_links_as_dict(html_text):
    pattern = re.compile(
        r'<a\b[^>]*\bhref\s*=\s*([\'"])(https?://[^\'"]+)\1[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL
    )

    matches = pattern.findall(html_text)

    result = {}
    for _, url, caption in matches:
        # Remove any inner HTML tags if present, then clean whitespace
        caption = re.sub(r'<[^>]+>', '', caption)
        caption = re.sub(r'\s+', ' ', caption).strip()
        result[caption] = url

    return result

links_dict = extract_links_as_dict(html)

print("Extracted dictionary:")
print(links_dict)

# %% Task 3 - POS Analysis
print("\nTASK 3 - POS ANALYSIS")
print("-" * 70)

text_task3 = """Tesla aggressively expands its electric vehicle production and strengthens its global market presence. The company launches innovative products, improves manufacturing efficiency, and invests heavily in battery R&D. Executives announced strategic partnerships with Asian suppliers to scale up gigafactory capacity, while sales in Europe and China rose sharply. Analysts note that cost-optimization efforts and modular platform design have improved margins, but competition from legacy automakers and new EV startups is intensifying. Tesla also explores energy storage projects and grid services, positioning itself beyond just automobiles."""

try:
    # Required NLTK resources for tokenization and POS tagging
    ensure_nltk_resource("punkt", "tokenizers/punkt")
    ensure_nltk_resource("punkt_tab", "tokenizers/punkt_tab")
    ensure_nltk_resource("averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger")
    ensure_nltk_resource("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng")

    tokens = nltk.word_tokenize(text_task3)
    tagged_tokens = nltk.pos_tag(tokens)

    noun_tags = {"NN", "NNS", "NNP", "NNPS"}
    verb_tags = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}
    adj_tags = {"JJ", "JJR", "JJS"}

    nouns = [word.lower() for word, tag in tagged_tokens if tag in noun_tags and word.isalpha()]
    verbs = [word.lower() for word, tag in tagged_tokens if tag in verb_tags and word.isalpha()]
    adjectives = [word.lower() for word, tag in tagged_tokens if tag in adj_tags and word.isalpha()]

    top_3_nouns = Counter(nouns).most_common(3)
    top_3_verbs = Counter(verbs).most_common(3)
    top_3_adjectives = Counter(adjectives).most_common(3)

    print("Top 3 nouns:", top_3_nouns)
    print("Top 3 verbs:", top_3_verbs)
    print("Top 3 adjectives:", top_3_adjectives)
except Exception as e:
    print("Task 3 could not run fully.")
    print("Reason:", e)
    print("Install/download these NLTK resources if needed: punkt, averaged_perceptron_tagger")



# %% Task 4 - TF-IDF Trend Analysis
print("\nTASK 4 - TF-IDF TREND ANALYSIS")
print("-" * 70)

articles_by_time = {
    "2018": [
        "Big data analytics using Hadoop",
        "Enterprise data warehouses and ETL pipelines",
        "Scaling databases with Hadoop and MapReduce",
    ],
    "2020": [
        "Cloud computing and scalable data platforms",
        "Big data processing with Spark",
        "Distributed systems for modern data engineering",
    ],
    "2023": [
        "AI-driven analytics and automated machine learning",
        "Large language models for business intelligence",
        "Real-time analytics with neural networks",
    ],
}

all_titles = []
year_labels = []
for year, titles in articles_by_time.items():
    all_titles.extend(titles)
    year_labels.extend([year] * len(titles))

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]*\b",
)

X = vectorizer.fit_transform(all_titles)
terms = vectorizer.get_feature_names_out()

print("TF-IDF vocabulary:")
print(list(terms))

# Average TF-IDF vector per year
avg_vectors = {}
for year in articles_by_time:
    indices = [i for i, y in enumerate(year_labels) if y == year]
    avg_vectors[year] = X[indices].mean(axis=0).A1

avg_tfidf_df = pd.DataFrame(avg_vectors, index=terms)
print("\nAverage TF-IDF per year:")
print(avg_tfidf_df.round(3))

# Compare each year with the previous year
ordered_years = list(articles_by_time.keys())
comparison_results = {}

for prev_year, curr_year in zip(ordered_years[:-1], ordered_years[1:]):
    diff = avg_vectors[curr_year] - avg_vectors[prev_year]
    diff_series = pd.Series(diff, index=terms)

    emerging_terms = diff_series.sort_values(ascending=False).head(3)
    diminishing_terms = diff_series.sort_values(ascending=True).head(3)

    comparison_results[f"{prev_year} -> {curr_year}"] = {
        "emerging": emerging_terms,
        "diminishing": diminishing_terms,
    }

    print(f"\nComparison: {prev_year} -> {curr_year}")
    print("Top 3 emerging terms:")
    print(emerging_terms)
    print("Top 3 diminishing terms:")
    print(diminishing_terms)

# Visualization 1: Heatmap-like matrix using matplotlib
plt.figure(figsize=(10, 12))
plt.imshow(avg_tfidf_df.values, aspect="auto")
plt.colorbar(label="Average TF-IDF")
plt.xticks(range(len(avg_tfidf_df.columns)), avg_tfidf_df.columns)
plt.yticks(range(len(avg_tfidf_df.index)), avg_tfidf_df.index)
plt.title("Average TF-IDF by Year")
plt.xlabel("Year")
plt.ylabel("Term")
plt.tight_layout()
plt.show()

# Visualization 2: Bar chart for each transition
for transition, result in comparison_results.items():
    change_series = pd.concat([result["emerging"], result["diminishing"]])
    change_series = change_series.sort_values()

    plt.figure(figsize=(8, 5))
    plt.barh(change_series.index, change_series.values)
    plt.title(f"TF-IDF Change: {transition}")
    plt.xlabel("Average TF-IDF Change")
    plt.ylabel("Term")
    plt.tight_layout()
    plt.show()



# %% Task 5 - ICM Algorithm for POS Tagging

# Function 1: path probability

import nltk
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# download required NLTK resources
nltk.download('treebank')
nltk.download('universal_tagset')
nltk.download('punkt')

# PART 1: PREPARE DATA


nltk_data = list(nltk.corpus.treebank.tagged_sents(tagset='universal'))

# split into train/test
train_set, test_set = train_test_split(
    nltk_data,
    train_size=0.80,
    test_size=0.20,
    random_state=11
)

# flatten sentences
train_tagged_words = [t for sent in train_set for t in sent]
test_tagged_words = [t for sent in test_set for t in sent]

# extract tag set
tags = {tag for word, tag in train_tagged_words}
tags = list(tags)

# vocabulary
vocab = {word for word, tag in train_tagged_words}

print("Total tags:", len(tags))
print("Tags:", tags)
print("Vocabulary size:", len(vocab))


# PART 2: EMISSION PROBABILITY


def p_word_given_tag(word, tag, data=train_tagged_words):

    if word in vocab:

        tag_list = [t for t in data if t[1] == tag]
        count_tag = len(tag_list)

        count_word_given_tag = len(
            [t[0] for t in tag_list if t[0] == word and t[1] == tag]
        )

        return count_word_given_tag / count_tag

    else:
        return 0


# PART 3: TRANSITION PROBABILITY

def p_t2_given_t1(t2, t1, data=train_tagged_words):

    tags_seq = [t[1] for t in data]

    count_t1 = len([t for t in tags_seq if t == t1])

    count_t2_t1 = 0

    for i in range(len(tags_seq) - 1):
        if tags_seq[i] == t1 and tags_seq[i + 1] == t2:
            count_t2_t1 += 1

    return count_t2_t1 / count_t1


# transition matrix
tags_matrix = np.zeros((len(tags), len(tags)), dtype='float32')

for i, t1 in enumerate(tags):
    for j, t2 in enumerate(tags):
        tags_matrix[i, j] = p_t2_given_t1(t2, t1)

tags_df = pd.DataFrame(tags_matrix, columns=tags, index=tags)

print("\nTransition matrix created")

# PART 4: GREEDY POS TAGGER

def pos(sent):

    state = []

    words = [word.lower() for word in nltk.word_tokenize(sent)]

    for idx, word in enumerate(words):

        probs = []

        for tag in tags:

            if idx == 0:
                p_transition = tags_df.loc['.', tag]
            else:
                p_transition = tags_df.loc[state[-1], tag]

            p_emission = p_word_given_tag(word, tag)

            probs.append(p_transition * p_emission)

        best_tag = tags[probs.index(max(probs))]

        state.append(best_tag)

    return list(zip(words, state))


# PART 5: PATH PROBABILITY

def path_probability(pos_seq):

    prob = 1.0

    for idx, (word, tag) in enumerate(pos_seq):

        p_emission = p_word_given_tag(word, tag)

        if idx == 0:
            p_transition = tags_df.loc['.', tag]
        else:
            prev_tag = pos_seq[idx - 1][1]
            p_transition = tags_df.loc[prev_tag, tag]

        prob *= (p_transition * p_emission)

    return prob



# PART 6: ICM ALGORITHM


def ICM(currPos, tags, max_iter=10):

    updatedPos = currPos.copy()

    for _ in range(max_iter):

        changed = False

        for idx, (word, tag) in enumerate(updatedPos):

            likelihoods = []

            for alt_tag in tags:

                alt_pos = updatedPos.copy()
                alt_pos[idx] = (word, alt_tag)

                likelihoods.append(path_probability(alt_pos))

            best_tag = tags[likelihoods.index(max(likelihoods))]

            if best_tag != updatedPos[idx][1]:
                updatedPos[idx] = (word, best_tag)
                changed = True

        if not changed:
            break

    return updatedPos

# PART 7: TEST SENTENCES


sent1 = "this is text mining class."
currPos1 = pos(sent1)

print("\nGreedy POS result:")
print(currPos1)

print("\nICM improved POS result:")
print(ICM(currPos1, tags))


sent2 = "Do you see my book?"

currPos2 = pos(sent2)

print("\nGreedy POS result:")
print(currPos2)

print("\nICM improved POS result:")
print(ICM(currPos2, tags))

# %% Task 6 - Complementary Naive Bayes
print("\nTASK 6 - COMPLEMENTARY NAIVE BAYES")
print("-" * 70)

import pandas as pd
import re
import os
import math

# Step 1: pre-processing data
dataset = pd.read_csv("/Users/gopikrishnareddykatkuri/Downloads/spamvsham.csv",
                      sep="\t",
                      header=None,
                      names=["class", "txt"])

# shuffle dataset
dataset = dataset.sample(frac=1, random_state=42).reset_index(drop=True)

# split into train/test
divide = int(0.8 * len(dataset))
train_set = dataset[:divide].reset_index(drop=True)
test_set = dataset[divide:].reset_index(drop=True)

# preprocess training text
train_set["txt"] = train_set["txt"].str.replace(r"\W", " ", regex=True)
train_set["txt"] = train_set["txt"].str.lower()
train_set["txt"] = train_set["txt"].str.split()

# build vocabulary
vocabulary = list(set([w for email in train_set["txt"] for w in email]))
vocabulary = [w for w in vocabulary if w not in ["class", "txt"]]

print("Vocabulary size:", len(vocabulary))

# Step 2: get ready for parameter calculation
wordDist = {word: [0] * len(train_set["txt"]) for word in vocabulary}

for word in wordDist:
    for idx, email in enumerate(train_set["txt"]):
        if word in email:
            wordDist[word][idx] = 1

df_wordDist = pd.DataFrame(wordDist)

train_set_complete = pd.concat([train_set, df_wordDist], axis=1)

train_set_spam = train_set_complete[train_set_complete["class"] == "spam"]
train_set_ham = train_set_complete[train_set_complete["class"] == "ham"]

# Step 3: parameter estimation
alpha = 1  # Laplace smoothing

theta_y = len(train_set_spam) / len(train_set_complete)   # P(spam)

theta_not_spam = {word: 0 for word in vocabulary}  # P(word | ham)
theta_not_ham = {word: 0 for word in vocabulary}   # P(word | spam)

for word in vocabulary:
    # complement of spam = ham
    n_ham_with_word = sum(train_set_ham[word])
    p_word_given_not_spam = (alpha + n_ham_with_word) / (2 * alpha + len(train_set_ham))
    theta_not_spam[word] = p_word_given_not_spam

    # complement of ham = spam
    n_spam_with_word = sum(train_set_spam[word])
    p_word_given_not_ham = (alpha + n_spam_with_word) / (2 * alpha + len(train_set_spam))
    theta_not_ham[word] = p_word_given_not_ham

# Step 4: Complementary NB prediction function
def complementNB(email):
    score_spam = math.log(theta_y)
    score_ham = math.log(1 - theta_y)

    for word in email:
        # score for spam uses NOT SPAM probabilities
        if word in theta_not_spam:
            score_spam -= math.log(theta_not_spam[word])
        else:
            score_spam -= math.log(alpha / (2 * alpha + len(train_set_ham)))

        # score for ham uses NOT HAM probabilities
        if word in theta_not_ham:
            score_ham -= math.log(theta_not_ham[word])
        else:
            score_ham -= math.log(alpha / (2 * alpha + len(train_set_spam)))

    if score_spam > score_ham:
        return "spam"
    elif score_ham > score_spam:
        return "ham"
    else:
        return "tie"

# Step 5: test on sample emails
print("\nExample predictions:")
print("['free', 'win', 'cash', 'now'] ->", complementNB(["free", "win", "cash", "now"]))
print("['see', 'you', 'at', 'dinner'] ->", complementNB(["see", "you", "at", "dinner"]))

# Step 6: evaluate on test set
test_set["clean_txt"] = test_set["txt"].str.replace(r"\W", " ", regex=True)
test_set["clean_txt"] = test_set["clean_txt"].str.lower()
test_set["clean_txt"] = test_set["clean_txt"].str.split()

test_set["predicted"] = test_set["clean_txt"].apply(complementNB)

accuracy = (test_set["predicted"] == test_set["class"]).mean()
print("\nAccuracy:", accuracy)

# confusion counts
tp = len(test_set[(test_set["class"] == "spam") & (test_set["predicted"] == "spam")])
tn = len(test_set[(test_set["class"] == "ham") & (test_set["predicted"] == "ham")])
fp = len(test_set[(test_set["class"] == "ham") & (test_set["predicted"] == "spam")])
fn = len(test_set[(test_set["class"] == "spam") & (test_set["predicted"] == "ham")])

print("\nConfusion Matrix")
print(pd.DataFrame([[tn, fp], [fn, tp]],
                   index=["Actual Ham", "Actual Spam"],
                   columns=["Pred Ham", "Pred Spam"]))

# %% Task 7 - Multi-Class Naive Bayes Name Classifier
print("\nTASK 7 - MULTI-CLASS NAME CLASSIFIER")
print("-" * 70)

try:
    ensure_nltk_resource("names", "corpora/names")
    from nltk.corpus import names

    # Feature extraction function
    def has_double_letter(name):
        name = name.lower()
        return any(name[i] == name[i + 1] for i in range(len(name) - 1))


    def name_features(name):
        name = name.lower()
        return {
            "first_letter": name[0],
            "first_two_letters": name[:2] if len(name) >= 2 else name,
            "last_letter": name[-1],
            "last_two_letters": name[-2:] if len(name) >= 2 else name,
            "double_repeated_letter": has_double_letter(name),
        }


    male_names = set(names.words("male.txt"))
    female_names = set(names.words("female.txt"))

    male_only = male_names - female_names
    female_only = female_names - male_names
    both_names = male_names & female_names

    print("Class sizes:")
    print("male-only:", len(male_only))
    print("female-only:", len(female_only))
    print("both:", len(both_names))

    dataset = []
    for nm in male_only:
        dataset.append((name_features(nm), "male-only"))
    for nm in female_only:
        dataset.append((name_features(nm), "female-only"))
    for nm in both_names:
        dataset.append((name_features(nm), "both"))

    random.seed(42)
    random.shuffle(dataset)

    X = [features for features, label in dataset]
    y = [label for features, label in dataset]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    train_set = list(zip(X_train, y_train))
    test_set = list(zip(X_test, y_test))

    name_classifier = nltk.NaiveBayesClassifier.train(train_set)
    name_accuracy = nltk.classify.accuracy(name_classifier, test_set)

    print("\nAccuracy:", round(name_accuracy, 4))

    sample_names = ["Michael", "Emily", "Leslie", "Tabby", "Jordan", "Avery"]
    print("\nExample predictions:")
    for nm in sample_names:
        prediction = name_classifier.classify(name_features(nm))
        print(f"{nm:10s} -> {prediction}")

    print("\nMost informative features:")
    name_classifier.show_most_informative_features(10)
except Exception as e:
    print("Task 7 could not run fully.")
    print("Reason:", e)
    print("Install/download the NLTK names corpus, then run Task 7 again.")

print("\nExpected output format:")
print("Accuracy: 0.73")
print("Michael -> male-only")
print("Emily   -> female-only")
print("Leslie  -> both")
print("Tabby   -> female-only")

print("\nAll tasks completed.")
