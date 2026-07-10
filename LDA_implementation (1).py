import numpy as np
import keras
from keras.preprocessing.sequence import pad_sequences

### Step 1: Data
x = [["i", "love", "apple"],
     ["i", "love", "sport"],
     ["tennis", "is", "sport"],
     ["apple", "is", "a", "fruit"]]
nT = 3  # Number of topics

### Step 2: Defining the Modules
def builtVocab(x):
    """
    Generate a vocabulary dictionary mapping words to indices.
    """
    allW = sorted(set(word for doc in x for word in doc))
    vocab = {word: idx for idx, word in enumerate(allW)}  # Word -> Index mapping
    return vocab

def translate(x, vocab):
    """
    Convert each word in x into its index using the vocab dictionary.
    """
    return [[vocab[word] for word in doc] for doc in x]

def padding(x, val=-1):
    """
    Pad sequences to equal length using 'val' (default: -1).
    """
    return pad_sequences(x, value=val, padding="post")

### Step 3: Initialization
vocab = builtVocab(x)
translated = translate(x, vocab)
padded = padding(translated)

np.random.seed(10)
tS = np.random.randint(0, nT, size=padded.shape)  # Random topic assignment

def updateTopicSummary(tS, padded, vocab, nT):
    """
    Update the topic summary matrix given the topic assignment tS.
    """
    nV = len(vocab)  # Vocabulary size
    res = np.zeros((nT, nV))
    
    for i in range(tS.shape[0]):  # Iterate over documents
        for j in range(tS.shape[1]):  # Iterate over words
            word_idx = padded[i, j]
            if word_idx == -1:  # Skip padding values
                continue
            topic = tS[i, j]
            res[topic, word_idx] += 1

    row_sums = res.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # Prevent division by zero, when some topic is not asisgned to any word
    return res / row_sums  # Normalize

def updateTopicDistribution(tS, padded, nT):
    """
    Update the topic distribution matrix given the topic assignment tS.
    """
    res = np.zeros((tS.shape[0], nT))
    
    for i in range(tS.shape[0]):  # Iterate over documents
        for j in range(tS.shape[1]):  # Iterate over words
            if padded[i, j] == -1:  # Skip padding values
                continue
            topic = tS[i, j]
            res[i, topic] += 1

    row_sums = res.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # Prevent division by zero
    return res / row_sums  # Normalize

topicSummary = updateTopicSummary(tS, padded, vocab, nT)
topicDistribution = updateTopicDistribution(tS, padded, nT)

### Step 4: Training for One Epoch
def trainOneEpoch(tS, topicSummary, topicDistribution, padded, vocab, nT):
    """
    Train for one epoch by updating topic assignments.
    """
    for i in range(tS.shape[0]):  # Iterate over documents
        for j in range(tS.shape[1]):  # Iterate over words
            word_idx = padded[i, j]
            if word_idx == -1:  # Skip padding
                continue
            
            likelihood = []
            for t in range(nT):
                probDocTopic = topicDistribution[i, t]
                probWordTopic = topicSummary[t, word_idx] 
                likelihood.append(probDocTopic * probWordTopic)

            tS[i, j] = np.argmax(likelihood)  # Assign most probable topic
    
    topicSummary = updateTopicSummary(tS, padded, vocab, nT)
    topicDistribution = updateTopicDistribution(tS, padded, nT)
    return topicSummary, topicDistribution

### Step 5: update
topicSummary, topicDistribution = trainOneEpoch(tS, topicSummary, topicDistribution, padded, vocab, nT)