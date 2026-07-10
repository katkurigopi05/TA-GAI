### computing tfidf

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

docs = [
    "The cat sat on the mat.",
    "Dogs and cats are pets. A dog likes to play.",
    "The quick brown fox jumps over the lazy dog."
]

vectorizer = TfidfVectorizer()
vectorizer.fit(docs)
print(vectorizer.vocabulary_) 
X = vectorizer.transform(docs)
print(X) 
# (0, 3) 0.3979802707840826 means the TFIDF for word 3 in the doc 0 is 0.39
print(X[0]) # first doc
print(X[0].toarray()) # into np array

### Use TFIDF to compute similarity between documents
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs = [
    "Machine learning improves automatically through experience.",
    "Machine learning allows systems to learn from data.",
    "The Eiffel Tower is located in Paris."
]

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(docs)
X = X.toarray()
similarity_matrix = cosine_similarity(X)
print(similarity_matrix)

### recommend article based on a given title
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Article titles
articles = [
    "Deep learning for image recognition",
    "Neural networks in computer vision",
    "Cooking pasta with Italian recipes",
    "Best Italian food and recipes",
    "Neural Networks and deep learning"
]

read_index = [0, 4] # already read the first and last one
articles_read = [articles[i] for i in read_index]
tfidf = TfidfVectorizer(stop_words="english")
X = tfidf.fit_transform(articles)

# average the tfidf of read articles
user_profile = np.asarray(X[read_index].mean(axis=0)) # (1,14)
similarities = cosine_similarity(user_profile, X).flatten()

# put already-read articles 0 similarity -> will not recommand already read articles
for idx in read_index:
    similarities[idx] = -1
    
recommended_indices = similarities.argsort()[::-1] # argsort gets the index instead of the similarity

print("Recommended articles:")
for i in recommended_indices:
    print(f"{articles[i]} (score={similarities[i]:.3f})")

### use as features for prediction - spam detection model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

emails = [
    "Win a free lottery prize now!",
    "Meeting scheduled for tomorrow",
    "Claim your free money now",
    "Project update attached"
]

labels = [1, 0, 1, 0]  # 1 = spam, 0 = not spam

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(emails) # shape (4,12)
clf = LogisticRegression()
clf.fit(X, labels)
test_email = ["Free prize waiting for you"]
prediction = clf.predict(vectorizer.transform(test_email))
print(prediction)

### Identify emerging topic overtime
# split documents by time, compute TFIDF per time window
# then words with increasing TFIDF is the emerging topic
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

corpus_by_time = {
    "2021": [
        "machine learning improves models",
        "data science and statistics"
    ],
    
    "2022": [
        "deep learning advances neural networks",
        "machine learning and deep learning"
    ],
    "2023": [
        "quantum computing and qubits",
        "quantum machine learning models"
    ]}

# put all documents together
all_docs = []
for docs in corpus_by_time.values():
    for doc in docs:
        all_docs.append(doc)

vectorizer = TfidfVectorizer(stop_words="english")
vectorizer.fit(all_docs)

# get average tfidf for each word across all docs in each year 
tfidf_by_time = {}
for time, docs in corpus_by_time.items():
    X = vectorizer.transform(docs)
    tfidf_by_time[time] = np.asarray(X.mean(axis=0))[0] # (1, len(vocab))

terms = vectorizer.get_feature_names_out()
early = tfidf_by_time["2021"]
late = tfidf_by_time["2023"]
emerging_scores = late - early # large ones are words with increasing tfidf
top_indices = emerging_scores.argsort()[::-1][:2]

print("Emerging topics:")
for i in top_indices:
    if emerging_scores[i] > 0:
        print(f"{terms[i]}")
