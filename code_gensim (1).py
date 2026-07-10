### 1. topic modeling with Gensim

import numpy as np
import gensim
from gensim import corpora
from gensim.models import LdaModel
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# Sample documents (Each document is a list of words)
documents = [
    ["machine", "learning", "deep", "neural", "networks"],
    ["sports", "football", "goal", "team", "players"],
    ["economy", "inflation", "market", "stocks", "investing"],
    ["AI", "technology", "robots", "automation"],
    ["basketball", "NBA", "players", "team", "score"],
    ["finance", "trading", "stocks", "investment"],
    ["AI", "deep", "learning", "neural", "automation"],
]

# Step 1: Create a Dictionary
dictionary = corpora.Dictionary(documents)
# for i in dictionary: 
#     print(i,"->",dictionary[i])

# Step 2: Convert Documents to Bag-of-Words (BoW) Format
corpus = [dictionary.doc2bow(doc) for doc in documents]

# Step 3: Train LDA Model
num_topics = 3  # We assume 3 topics in the dataset
lda_model = LdaModel(corpus, num_topics=num_topics, id2word=dictionary, passes=500)

# Step 4: Print the Topics Found
print("Topics Discovered:")
print(lda_model.print_topics())

# anothe format
print(lda_model.get_topics()) # here, the sequence is the word index sequence in the dictionary
print(sum(lda_model.get_topics()[0])) # the probability for each words should add up to 1

# Step 5: Get Topic Distribution for Each Document
doc_topic_distributions = []
for doc in corpus:
    topic_dist = lda_model.get_document_topics(doc)
    doc_topic_distributions.append(topic_dist)

# Step 6: Assign a Topic to a New Document
new_doc = ["AI", "automation", "technology"]
new_bow = dictionary.doc2bow(new_doc)  # Convert to BoW format
topics = lda_model.get_document_topics(new_bow)  # Get topic distribution

# Perform K-Means Clustering
X = [[prob for topic, prob in doc] for doc in doc_topic_distributions] # extract only the topic distribution
num_clusters = 3
kmeans = KMeans(n_clusters=num_clusters, random_state=3, n_init=50)
clusters = kmeans.fit_predict(X)
# ------------------------------------------------------------------------------------------------------------------------------------------------
### 2. other parameter for the Lda function.

"""
passes: number of iterations througn all documents in the corpus (like the epoches)
chunksize: Number of documents to be used in each training chunk. (like the batch size)

default passes is 1, default chunksize is 2000.

For example, if the training corpus has 50,000 documents, chunksize is 
10,000, passes is 2, then training is done in 10 updates: 
"""
#1 documents 0-9,999 (only use the first 10,000 to calculate the two proportions, to save time, only two iterations will be performed to the first 10,000 documents)
#2 documents 10,000-19,999 
#3 documents 20,000-29,999 
#4 documents 30,000-39,999 
#5 documents 40,000-49,999 
#6 documents 0-9,999 
#7 documents 10,000-19,999 
#8 documents 20,000-29,999 
#9 documents 30,000-39,999 
#10 documents 40,000-49,999 
# ------------------------------------------------------------------------------------------------------------------------------------------------
### 3. generate the document topic distribution for the post.txt

import nltk
from nltk.corpus import stopwords
stop = stopwords.words('english')
from nltk.stem import PorterStemmer
from gensim import corpora
import gensim
import re
import os

os.chdir(r'C:\all\Course Slides\Text Analytics and Generative AI\2026spring\05 sentiment analysis and topic modeling')
stemmer=PorterStemmer()

def clean(doc):
    lowercase = [i.lower() for i in nltk.word_tokenize(doc) if i.lower() not in stop and i.isalpha()] 
    normalized = [stemmer.stem(i) for i in lowercase] 
    return normalized

# get the list of lists of word
with open('post.txt','r') as f:
    contents = [clean(x) for x in f.readlines()]

# get the dictionary
dictionary = corpora.Dictionary(contents)
# print(len(dictionary))
# for i in dictionary:
#     print(i,dictionary[i])

# get the bag of word
doc_term_matrix = [dictionary.doc2bow(doc) for doc in contents]
# print(doc_term_matrix)

# train the lda model using 5 topics
Lda = gensim.models.ldamodel.LdaModel
ldamodel = Lda(doc_term_matrix, num_topics=5, id2word = dictionary, passes=1000, chunksize=20, random_state=42)

# get all topics,and show 20 most representative words for each topic 
print(ldamodel.print_topics(num_topics = -1, num_words = 20))

# get all toipcs and the weights on each word, the sequence of the words are now the index sequence of the vocab
print(ldamodel.get_topics())
print(sum(ldamodel.get_topics()[0])) # the sum of weight on all words in vocab for first topic, should be 1
print(len(ldamodel.get_topics())) # the number of topics, should be 5
print(len(ldamodel.get_topics()[0])) # the length of the weight vector, should be the same as the number of vocab, 

# get topic distribution
print(ldamodel.get_document_topics(doc_term_matrix[3])) # the topic distribiution of the 3rd post

# get topic distribution for all posts
for i in doc_term_matrix:
    print(ldamodel.get_document_topics(i))
    
# more accessible format
topic_distribuition_list = []
for i in doc_term_matrix:
    distribution = dict(ldamodel.get_document_topics(i)) # note taht the distribution only show topics with loading, such as {0: 0.10538977, 7: 0.89361304}
    template_dict = dict.fromkeys(range(5),0) # we need to fill the missing toipcs in the distribution (missing because the loading is 0), this is to create a template of empty dictionary with all 0 values
    template_dict.update(distribution)
    topic_distribuition_list.append(template_dict)
print(topic_distribuition_list)
# ------------------------------------------------------------------------------------------------------------------------------------------------
### 4. use a trained model for out-of-sample prediction

other_texts = [
    ['bitcoin', 'price', 'increase'],
    ['long', 'fork'],
    ["thank","god", "i", "sold","my","bitcoin"]
]
other_corpus = [dictionary.doc2bow(text) for text in other_texts]

for i in other_corpus:
    td = ldamodel[i] 
    print(td)
# ------------------------------------------------------------------------------------------------------------------------------------------------
### 5. select the number of topics

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from gensim import corpora
import gensim
from gensim.models.coherencemodel import CoherenceModel

Lda = gensim.models.ldamodel.LdaModel
stop = stopwords.words('english')
stemmer = PorterStemmer()

def clean(doc):
    lowercase = [i.lower() for i in nltk.word_tokenize(doc) if i.lower() not in stop and i.isalpha()] 
    normalized = [stemmer.stem(i) for i in lowercase] 
    return normalized

with open('post.txt','r') as f:
    contents = [clean(x) for x in f.readlines()]

dictionary = corpora.Dictionary(contents)

doc_term_matrix=[dictionary.doc2bow(doc) for doc in contents]

for i in [10,15,20,25,30,50]:
    ldamodel = Lda(doc_term_matrix, num_topics=i, id2word = dictionary, passes=50, chunksize=10)
    cm = CoherenceModel(model=ldamodel,texts=contents, corpus=doc_term_matrix, coherence='u_mass')
    coherence = cm.get_coherence()
    print(f"with {i} topics, the coherence is {coherence}")

# the bigger the coherence, the better the model coherence
# the more topics you requested, the higher the coherence
# we pick the number of topics that when the increase of coherence score becomes slower
# -----------------------------------------------------------------------------------------------------------------------------------------------
### 6. calculate the topic concentration using Shannon entropy

# for a topic distribution p = [p1,p2,..pK], shannon entropy is
# H = - sum_over_K(p_k x log(p_k))
# High entropythe message is spread across many topics (mixed / broad / less focused).
# Low entropy ⇒ the message is dominated by one topic (focused / on-topic).
# we usually normalize entropy by H/log(K)
# 0 means all mess on one topic, 1 means uniform across all toipcs

import numpy as np
import matplotlib.pyplot as plt
K = len(topic_distribuition_list[0])  # number of topics

def topic_entropy(topic_dict, normalize=True):
    # convert dict to vector
    p = np.array(list(topic_dict.values()), dtype=float)
    H = -np.sum(p * np.log(p + 1e-12)) # avoid nan, otherwise log(0) will be nan
    if normalize:
        H /= np.log(len(p))
    return float(H)

entropies = [topic_entropy(d) for d in topic_distribuition_list]

plt.figure()
plt.plot(range(len(entropies)), entropies, marker="o", alpha=0.7)
plt.xlabel("Message index")
plt.ylabel("Normalized topic entropy (0 to 1)")
plt.title("Topic entropy per message (higher = more mixed topics)")
plt.ylim(-0.05, 1.05)
plt.grid(True, alpha=0.3)
plt.show()

# ------------------------------------------------------------------------------------------------------------------------------------------------
### 7. topic similarity between two documents

# the cosine similarity between topic distribution
# here is the cosine similarity calculation: https://en.wikipedia.org/wiki/Cosine_similarity
# we will plot the topic similarity between the 1st post and following posts and see how topics drift away over time

import numpy as np
import matplotlib.pyplot as plt

def cosine_similarity(v1, v2, eps=1e-12):
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + eps
    return float(np.dot(v1, v2) / denom)

# Build vectors with consistent topic ordering
# all dicts should have same topic keys (or we fill missing with 0)
topic_keys = list(range(5))
def dict_to_vec(d, keys):
    return np.array([d.get(k, 0) for k in keys], dtype=float)

# Compute similarities top post (0) vs next 49 posts
N = min(50, len(topic_distribuition_list))  # up to 50 total posts
base_vec = dict_to_vec(topic_distribuition_list[0], topic_keys)
indices = list(range(1, N))
sims = []
for i in indices:
    vec_i = dict_to_vec(topic_distribuition_list[i], topic_keys)
    sims.append(cosine_similarity(base_vec, vec_i))

# Plot how similarity drops as posts develop, use moving average smoothed plot
window = 20
smoothed = np.convolve(sims, np.ones(window)/window, mode="valid")
plt.figure()
plt.plot(indices[window-1:], smoothed, linewidth=2, label="Moving avg (window=10)")
plt.xlabel("Post rank")
plt.ylabel("Cosine similarity to first post")
plt.ylim(-0.05, 1.05)
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
# ------------------------------------------------------------------------------------------------------------------------------------------------
### 8. Building a network with topic distribution

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

def build_topic_similarity_graph(topic_distribuition_list, diff_thresh=0.5, prob_thresh=0.1):
    """
    Build a graph where:
      - node = message index
      - edge(i,j) exists if there is at least one topic k such that:
            p_i,k > prob_thresh
            p_j,k > prob_thresh
            |p_i,k - p_j,k| <= diff_thresh
      - edge weight is the number of such topics
    """
    topic_keys = sorted(topic_distribuition_list[0].keys())
    n_msgs = len(topic_distribuition_list)

    # Convert to matrix P, which is shape (n_msgs, K) in consistent order
    P = np.array([[d[k] for k in topic_keys] for d in topic_distribuition_list], dtype=float)

    G = nx.Graph()
    G.add_nodes_from(range(n_msgs))

    for i in range(n_msgs):
        for j in range(i + 1, n_msgs):
            pi = P[i]
            pj = P[j]

            # qualifying shared topics mask
            shared_mask = (pi > prob_thresh) & (pj > prob_thresh) & (np.abs(pi - pj) <= diff_thresh)
            shared_count = int(shared_mask.sum())

            if shared_count > 0:
                G.add_edge(i, j, weight=shared_count)

    return G

# build graph with your rule
diff_thresh = 0.4
prob_thresh = 0.1
G = build_topic_similarity_graph(topic_distribuition_list, diff_thresh=diff_thresh, prob_thresh=prob_thresh)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# degree centrality of each post
deg_cent = nx.degree_centrality(G)
top5 = sorted(deg_cent.items(), key=lambda x: x[1], reverse=True)[:5]
print(top5)

# visualize network
pos = nx.spring_layout(G, seed=42)
plt.figure(figsize=(10, 7))
nx.draw_networkx_nodes(G, pos, node_size=120, alpha=0.85)
nx.draw_networkx_edges(G, pos, alpha=0.25)
nx.draw_networkx_labels(G, pos, font_size=8)
plt.title(f"Message network: shared topic with |Δweight| ≤ {diff_thresh}")
plt.axis("off")
plt.show()

# color the most central node red
max_cent = max(deg_cent.values())
top_nodes = [node for node, val in deg_cent.items() if val == max_cent]
node_colors = [
    "red" if node in top_nodes else "grey"
    for node in G.nodes()
]

plt.figure(figsize=(10, 7))
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=150, alpha=0.9)
nx.draw_networkx_edges(G, pos, alpha=0.25)
nx.draw_networkx_labels(G, pos, font_size=8)
plt.title(f"Message network: shared topic with |Δweight| ≤ {diff_thresh}")
plt.axis("off")
plt.show()
