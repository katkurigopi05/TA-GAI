### 0. replicate ham vs spam classification using NLTK's training function

import pandas as pd
import re
import os
import nltk

### step 1: pre-processing data
os.chdir(r'C:\all\Course Slides\Text Analytics and Generative AI\2026spring\04 nb_language_model')
dataset = pd.read_csv("spamvsham.csv",sep="\t",
                      header = None,names = ["Class","Txt"])

dataset = dataset.sample(frac=1)

dataset['Txt'] = dataset['Txt'].str.replace("\W"," ")
dataset['Txt'] = dataset['Txt'].str.lower()
dataset['Txt'] = dataset['Txt'].str.split()

vocabulary = list(set([i for email in dataset['Txt']
              for i in email]))

# define features
# the desired format is [({feature1: xxx, feature2: xxx}, class)]
def email_feature(tokens):
    # trying the multinomial NB, using count instead of existence as feature
    features = {}
    for w in tokens:
        if w in vocabulary:
            features[w] = features.get(w, 0) + 1
    return features

# training data format: list of (features, label)
train_data = [(email_feature(tokens), label) for tokens, label in zip(dataset['Txt'], dataset['Class'])]

# train classifier
clf = nltk.NaiveBayesClassifier.train(train_data)

# classify new emails
def classify(email):
    tokens = re.sub(r"\W"," ", email).lower().split()
    feats = email_feature(tokens)
    pred = clf.classify(feats)
    dist = clf.prob_classify(feats)
    print(f"{email} -> {pred}")

classify("WINNER!!! you have won the first prize!")
classify("sounds good, see you then.")

# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
### 1. gender identification
# use NLTK NB classifier to classify names into two classes: male and female

# check out some names in the nltk corpus package
from nltk.corpus import names 
import random
import nltk 
from sklearn.metrics import confusion_matrix
import pandas as pd

print(names.words('male.txt'))
print(names.words('female.txt'))

# design the feature function
# note that actually we can design our own features. 
namelist = names.words('male.txt') + names.words('female.txt') # generate the 100 most common two consecutive letters in all names
consequtive = [f'{i}{j}'.format(i,j).lower() for k in namelist for i,j in zip(k[:-1],k[1:])]
freq = nltk.FreqDist(consequtive)
most_common = [i for i,j in freq.most_common(100)]
print(most_common)

# define the feature function
def gender_features(word):
    text = word.lower()
    feature = {}
    for i in most_common:
        feature[i] = i in word
    feature['last_letter'] = word[-1]
    return feature

# define the featureset and corresponding class
male_name = [(name, 'male') for name in names.words('male.txt')]
female_name = [(name, 'female') for name in names.words('female.txt')]
all_names = male_name+female_name
random.shuffle(all_names)
featuresets = [(gender_features(n),g) for n,g in all_names] 

# step 3: training
train_set = featuresets[:int(0.8*len(featuresets))]
test_set = featuresets[int(0.8*len(featuresets)):] # use full sample to increase the stablility of the accracy 
classifier = nltk.NaiveBayesClassifier.train(train_set)
print(nltk.classify.accuracy(classifier,test_set))
print(classifier.classify(gender_features("Athena")))
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
### 3. positive or negative reviews
# Based on the occurrence of the most popular words in a movie review, we classify the review category (positive or negative)

import nltk
import random
from nltk.corpus import movie_reviews

#check things in the movie_reviews package
print(movie_reviews.categories()) #there are only two categories
print(movie_reviews.fileids('pos')) #list all reviews with positive category
print(movie_reviews.fileids('neg')) #list all reviews with positive category
print(movie_reviews.words('neg/cv999_14636.txt')) #check the words in one review file

#create a tuple with a bag of words in the review and the review category
documents = [(movie_reviews.words(fileid),category)
           for category in movie_reviews.categories()
           for fileid in movie_reviews.fileids(category)]
print(documents[1]) 
random.shuffle(documents) 

# create vocabulary 
vocab = []
for i in documents:
    vocab += list(i[0])

# to make training faster, and to tackle the sparsity issue, 
# we only check the existence of the most frequent words in each review

word_freq = nltk.FreqDist(vocab)
most_freq_words = [i[0] for i in word_freq.most_common(3000)] # get the most frequent word list
 
# now define the feature extractor
def document_features(doc):
    words = set(doc) # get a unique list of all words
    features = {} 
    for w in most_freq_words:
        features[w] = (w in words) # check if the 3000 most frequent words are in the review
    return features
print(document_features(movie_reviews.words('neg/cv999_14636.txt'))) 

# now create the feature set
featureset = [(document_features(d),c) for d,c in documents]
print(featureset[0])

# training and accuracy calculation
training_set = featureset[:1900] # there are only 2000 movie reviews
testing_set = featureset[1900:]
classifier = nltk.NaiveBayesClassifier.train(training_set)
print(nltk.classify.accuracy(classifier,testing_set)) 
classifier.show_most_informative_features(15) # show the most informative 15 features
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
### 4. train a sentence tokenizer

# the key is to learn if the period, exclaimation marks, or question marks are truely the end of one sentence.

import nltk
sents = nltk.corpus.treebank_raw.sents()
print(list(sents)[:10])
tokens = []
boundaries = set()
offset = 0
for sent in sents:
    tokens.extend(sent)
    offset += len(sent)
    boundaries.add(offset-1)
print(boundaries)

def punct_features(tokens, i):
    
    return {'next-word-capitalized': tokens[i+1][0].isupper(),
            'prev-word': tokens[i-1].lower(),
            'punct': tokens[i],
            'prev-word-is-one-char': len(tokens[i-1]) == 1} # if the prev word is one-char, the current char is less likely to be the end of sentence.

featuresets = [(punct_features(tokens, i), (i in boundaries))
    for i in range(1, len(tokens)-1)
    if tokens[i] in '.?!']

print(featuresets)

size = int(len(featuresets) * 0.1)
train_set, test_set = featuresets[size:], featuresets[:size] # 90% training set
classifier = nltk.NaiveBayesClassifier.train(train_set)

import pickle
save_classifier=open(r'classifier_sentTokenizer','wb')
pickle.dump(classifier,save_classifier)

# build classifier 
import pickle
import nltk

class ST:
    
    pathToClassifier = "./classifier_sentTokenizer"
    classifier = pickle.load(open('classifier_sentTokenizer','rb'))
        
    def punct_features(tokens, i):

        return {'next-word-capitalized': tokens[i+1][0].isupper(),
                'prev-word': tokens[i-1].lower(),
                'punct': tokens[i],
                'prev-word-is-one-char': len(tokens[i-1]) == 1}
    
    def sentTokenize(text):
        sents = []
        pos = 0
        tokens = nltk.word_tokenize(text)
        for idx, val in enumerate(tokens[:-1]):
            if val in '.?!':
                feature = ST.punct_features(tokens, idx)
                ifSent = ST.classifier.classify(feature)
                if ifSent:
                    sents.append(tokens[pos:idx])
                    pos = idx+1
        sents.append(tokens[pos:])
        return sents
		
print(ST.sentTokenize("Spring break is coming. And it is great!"))
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
### 6 dialogue act recognition (spoken utterance classification)

import nltk
posts = nltk.corpus.nps_chat.xml_posts()
print([(i.text,i.get("class")) for i in posts])

def features(post): # The same bernoulli nb model we discussed

    features = {}
    wordSet = set([i.lower() for i in nltk.word_tokenize(post)])
    for word in wordSet:
        features['contains({})'.format(word)] = True
        return features

featuresets = [(features(post.text), post.get('class')) for post in posts]
size = int(len(featuresets) * 0.1)
train_set, test_set = featuresets[size:], featuresets[:size]
classifier = nltk.NaiveBayesClassifier.train(train_set)

print(classifier.classify(features("hey, Nick")))
print(classifier.classify(features("let's go for dinner")))
print(classifier.classify(features("anyone want to go for dinner?")))
print(classifier.classify(features(":)")))

# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
### 2-gram Naive Bayes example: formal vs informal 
import re
import random
import nltk
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy as nltk_accuracy
import pandas as pd

# Example dataset

formal_texts = [
    "Dear Sir or Madam, I would like to draw your attention to the following matter.",
    "Please find attached the document for your consideration.",
    "We regret to inform you that your application was not successful on this occasion.",
    "The committee has reviewed the proposal and requires further clarification.",
    "It is requested that you submit the report by the end of the month."
]

informal_texts = [
    "hey! wanna grab coffee later?",
    "lol that was hilarious, can't stop laughing 😂",
    "i'll be late, stuck in traffic :(",
    "dude, that movie was sick — totally recommend it",
    "see ya tomorrow, don't forget your stuff!"
]

# Label and combine
data = [(t, "formal") for t in formal_texts] + [(t, "informal") for t in informal_texts]
random.seed(0)
random.shuffle(data)

# train test split
def preprocess(s):
    s = re.sub(r"\W+", " ", s)   # keep words only, replace non-word with space
    s = s.lower().strip()
    tokens = s.split()
    return tokens

texts, labels = zip(*data)
tokens = [preprocess(t) for t in texts]

split = int(0.8 * len(tokens))
train_tokens, train_labels = tokens[:split], labels[:split]
test_tokens, test_labels   = tokens[split:], labels[split:]

# Build vocabulary of bigrams from training set (optional but useful)
from nltk import bigrams
def get_bigrams(tokens):
    return list(bigrams(tokens))

# Feature function: bigram counts (Multinomial features)
def bigram_count_features(tokens):
    feat = {}
    for a, b in get_bigrams(tokens):
        key = f"bg={a}_{b}"
        feat[key] = feat.get(key, 0) + 1
    return feat

# Build NLTK training/test sets
train_data = [(bigram_count_features(toks), lbl) for toks, lbl in zip(train_tokens, train_labels)]
test_data  = [(bigram_count_features(toks), lbl) for toks, lbl in zip(test_tokens, test_labels)]

# Train Naive Bayes classifier
clf = NaiveBayesClassifier.train(train_data)

# classify some sentences
def classify_and_print(s):
    toks = preprocess(s)
    feats = bigram_count_features(toks)
    pred = clf.classify(feats)
    dist = clf.prob_classify(feats)
    print(f"Text: {s}")
    print(f"Predicted: {pred}")
    print(dist.prob("informal"))

# try examples
classify_and_print("Please be advised that the meeting has been rescheduled to Friday.")
classify_and_print("hey, wanna hang out tonight?")
classify_and_print("we regret that your reservation cannot be accommodated.")

