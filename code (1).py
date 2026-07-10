
### 1. NLTK packages

# import the nltk package. It is preinstalled with Anaconda distribution
import nltk

# check if all related packages are installed as well. If not, choose to install all
nltk.download()
#-----------------------------------------------------------------------------
### 2. Tokenization

## import
from nltk.tokenize import sent_tokenize, word_tokenize

text = '''
Donald John Trump (born June 14, 1946) is an American politician, media personality, 
and businessman who has been the 47th and current president of the United States since 2025.
A member of the Republican Party, he previously served as the 45th president from 2017 to 2021.
'''

## Tokenize text into sentences
sentences = sent_tokenize(text)
print("Sentence Tokenization:")
print(sentences)
print(len(sentences))

## Tokenize text into words
words = word_tokenize(text)
print("Word Tokenization:")
print(words)

## non-english text
text = "¡Hola! ¿Cómo estás? Vamos a aprender procesamiento de lenguaje natural."
sentences = sent_tokenize(text, language='spanish')
words = word_tokenize(text, language='spanish')

print("Spanish Sentence Tokenization:")
print(sentences)
print("Spanish Word Tokenization:")
print(words)

# French 
text_fr = "Bonjour! Comment ça va? J'espère que tout va bien. Apprenons le traitement du langage naturel."
sentences_fr = sent_tokenize(text_fr, language='french')
words_fr = word_tokenize(text_fr, language='french')

print("French Sentence Tokenization:")
print(sentences_fr)
print("French Word Tokenization:")
print(words_fr)

## break a text corpus into sentences and words
res = [[x for x in word_tokenize(sent)] for sent in sent_tokenize(text)]
print(res)

#-----------------------------------------------------------------------------
### 3. nltk.freqdist

import nltk

# Example word list
fdist = nltk.FreqDist(['dog', 'cat', 'dog', 'cat', 'dog', 'snake', 'dog', 'cat'])

# Print each word with its frequency
for word in fdist:
    print(word, '->', fdist[word])  # Frequency of the word

# Get the frequency of a specific word
print(fdist['dog'])  # Frequency of 'dog'

# Get the most frequent word
print(fdist.max())  # 'dog' (most frequent)

# Get the two most common words
print(fdist.most_common(2))  # [('dog', 4), ('cat', 3)]

# Get all words with their frequencies in descending order
print(fdist.most_common())  # [('dog', 4), ('cat', 3), ('snake', 1)]

# Get all words and frequencies in ascending order
print(fdist.most_common()[::-1])

# List of all words (keys)
print(list(fdist.keys()))  # ['dog', 'cat', 'snake']

# List of all frequencies (values)
print(list(fdist.values()))  # [4, 3, 1]

# List of all word-frequency pairs (items)
print(list(fdist.items()))  # [('dog', 4), ('cat', 3), ('snake', 1)]
#-----------------------------------------------------------------------------
### 4. The stop words in English

## obtain stop words in a language
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
stop_words = stopwords.words("english") # you may also try french, german ...
print(stop_words)

## Available languages in NLTK
# without using "english" we got all language stop words
# check the language types using
print(stopwords.fileids())

## filter out the stop words
sampleText='''
Trump was born and raised in the New York City borough of Queens,
and received an economics degree from the Wharton School of the University of
Pennsylvania. He took charge of his family's real estate business in 1971,
renamed it to The Trump Organization, and expanded it into Manhattan.
The company built or renovated skyscrapers, hotels, casinos, and golf courses.
Trump later started various side ventures, including licensing his name
for real estate and consumer products. He managed the company until his
2017 inauguration. He co-authored several books, including The Art of the Deal.
He owned the Miss Universe and Miss USA beauty pageants from 1996 to 2015,
and he produced and hosted the reality television show The Apprentice from
2003 to 2015. Forbes estimates his net worth to be $3.1 billion. 
'''

words = word_tokenize(sampleText)
filteredSample = [w.lower() for w in words 
                  if not w.lower() in stop_words]
print(filteredSample)

# now check the most frequent words after removing stop words
import nltk
fdist = nltk.FreqDist(filteredSample)
print(fdist.most_common(5))

## remove the punctuations
import string
print(string.punctuation) # these are the punctuations

filteredSample1 = [w.lower() for w in words 
                  if not w.lower() in stop_words 
                  and not w in string.punctuation]
# we can also use is.alpha() to check if something is alphabatic
filteredSample2 = [w.lower() for w in words 
                   if not w.lower() in stop_words 
                   and w.isalpha()]
fdist1=nltk.FreqDist(filteredSample1)
fdist2=nltk.FreqDist(filteredSample2)
print(fdist1.most_common(5)) 
print(fdist2.most_common(5)) 

# stop word removal is usually the first step for many applications, such as 
# text classification, topic modeling, SEO, word cloud generation, spam detection, 
# sentiment analysis, keyword extraction etc.
#-----------------------------------------------------------------------------
### 5. Stemming

## Porterstemmer
from nltk.stem import PorterStemmer
stemmer = PorterStemmer()

word1 = ["game","gaming","gamed","games"]
word2 = ["learn","learning","learns","learned","learner"]

for word in word1:
    print(stemmer.stem(word))

for word in word2:
    print(stemmer.stem(word))

# Stemming a sentence
exampleSent = "It is important to learn what you are learning."
words = word_tokenize(exampleSent)
ps = PorterStemmer()
print(" ".join([ps.stem(word) for word in words]))
	
## test different NLTK stemmerimport nltk
import numpy as np
from nltk.stem.snowball import SnowballStemmer
from nltk.stem import PorterStemmer
from nltk.tokenize import sent_tokenize, word_tokenize

plurals = ['flies','generously','dies','mules',
'died', 'agreed', 'owned','meeting','itemization',
'traditional','reference']
desired = ["fly", "generously", "die", "mule", "die", "agree", "own", "meet","item","tradition","refer"]
stemmer1 = PorterStemmer()
stemmer2 = SnowballStemmer("english")
stemmer3 = nltk.LancasterStemmer() 
stemmer4 = nltk.WordNetLemmatizer()

# create a dictionary showing the result of all stemmed words
single = {}
for i in range(4):
    try:
        single["singles"+str(i+1)] = [eval(f"stemmer{i+1}").stem(plural) for plural in plurals] # eval can convert a string to variable or objects
    except:
        single["singles"+str(i+1)]=[eval(f"stemmer{i+1}").lemmatize(plural) for plural in plurals] # wordnetlemmatizer's method is "lemmatize", other stemmers' methods are "stem"
print(single)

## manual stemming
# to ensure the stemming is what you need based on your context,
# e.g., bitcoin and BTC mean the same, but no model  treat them as same instance 
# you can training a frequency based stemming model specifically for your application

# step 1: data preparation
originals = [
    "It is important to learn what you are learning.",
    "They were meeting and agreed on the items. We learning it",
    "She owned several traditional houses. We are learning",
    "The references are itemizations of the report."
]

normalized = [
    "It is important to learn what you are learn.",
    "They are meet and agree on the item. We learned it",
    "She own several tradition house. We are learn",
    "The refer are item of the report."
]

# step 2: data preprocessing
import nltk

def compile_training_pairs(originals, normalized):
    pairs = []
    for orig, norm in zip(originals, normalized):
        orig_tokens = nltk.word_tokenize(orig)
        norm_tokens = nltk.word_tokenize(norm)

        pairs.append(
            list(zip(
                [o.lower() for o in orig_tokens],
                [n.lower() for n in norm_tokens]
            ))
        )
    return pairs

training_pairs = compile_training_pairs(originals, normalized)
training_pairs

training_pairs_flatten = [j for i in training_pairs for j in i]

# step 3: define training
def train_freq_manual_model(training_pairs_flatten):

    counts = {}   # format will be {token: {normalized_form: frequency}}

    for token, normalized in training_pairs_flatten:
        # if token not in counts yet, add this token
        if token not in counts:
            counts[token] = {}
        
        # if a normalized is not here yet, add a new entry
        if normalized not in counts[token]:
            counts[token][normalized] = 0
        
        # update this entry
        counts[token][normalized] += 1

    model = {}    # format will be {token: best normalized form}
    for token, freq_dict in counts.items():
        # only enter a pair into model if a token has at least 1 normalized form
        total = sum(freq_dict.values())
        if total >= 1:
            model[token] = sorted(freq_dict.items(), 
                                  key=lambda x: x[1], 
                                  reverse=True)[0][0]

    return model, counts

# step 4: test it
model, counts =  train_freq_manual_model(training_pairs_flatten)
test_sentence = "They were learning during the meeting and discussed the items"
tokens = test_sentence.lower().split()

predicted = [model.get(t, t) for t in tokens]
print(predicted) # note that discussed is not stemmed because it does not appear in the training set
#-----------------------------------------------------------------------------
### 6. Some analytics and preprocessing examples

## summary statistics for a paragraph
summary = dict()
for index, value in enumerate(sent_tokenize(text)):
    word = word_tokenize(value)
    summary[(f"sent {index+1}","num_char")] = len(value)
    summary[(f"sent {index+1}","num_unique_char")] = len(set(list(value)))  # list(char) will turn a text string to a list
    summary[(f"sent {index+1}","num_word")] = len(word)
    summary[(f"sent {index+1}","num_unique_word")] = len(set(word))
print(summary)    

## Hashtag and Mention Extraction from Social Media
post = "Loving the new phone! #technology @techreview"
tokens = word_tokenize(post)
hashtags = [tokens[idx + 1] for idx, word in enumerate(tokens) if word.startswith("#")]
mentions = [tokens[idx + 1] for idx, word in enumerate(tokens) if word.startswith("@")]
print("Hashtags:", hashtags)
print("Mentions:", mentions)

## context based autocomplete suggestions
from nltk import FreqDist
text = "Artificial intelligence and machine learning are transforming the world."

def autoComplete(prefix, text):
    words = word_tokenize(text)
    fdist = FreqDist(words)
    suggestions = [word for word in words if word.lower().startswith(prefix)]
    return sorted(suggestions, key=lambda w: fdist[w], reverse=True)

print(autoComplete("a", text))
print(autoComplete("ma", text))

## tweet tokenizer - helps with html codes handeling
from nltk.tokenize import TweetTokenizer
tokenizer = TweetTokenizer()
tweet = '<title>:This is a cooool #dummysmiley :-) :-P <3 and some arrows < > -> <-- @remy: This is waaaaayyyy too much for you!!!!!!</title><a href="http://domain.com">link</a>'
print(tokenizer.tokenize(tweet)) # the emoji,tags,url are not separated
print(word_tokenize(tweet))

## naive spam alert
email_text = "Congratulations! You've won a free lottery. Claim your prize now by clicking here."
tokens = word_tokenize(email_text.lower())
spam_keywords = {"win", "free", "prize", "click", "claim"}
is_spam = any(word in spam_keywords for word in tokens)
print("Is the email spam?", is_spam)

## detect emojis
import emoji
text = "Good morning everyone! ☀️🌈😊 #happiness"
tokens1 = word_tokenize(text)
tokens2 = tokenizer.tokenize(text)
emojis = [token for token in tokens1 if emoji.is_emoji(token)] # regular tokenizer does not work since regular tokenize combines all emoji together
emojis = [token for token in tokens2 if emoji.is_emoji(token)] 
print("Emojis detected:", emojis)

## generate emojis in text
text_with_emojis = emoji.emojize("I love :pizza: and :coffee:!")
print(text_with_emojis)

## reverse it
converted_text = emoji.demojize(text_with_emojis)
print(converted_text)

## extract all emojis in text, list their locations
text = "Good morning everyone! ☀️🌈😊 #happiness"
found_emojis = emoji.emoji_list(text)
print(found_emojis)

## check all available emoji
import emoji
all_emojis = emoji.EMOJI_DATA
for e in all_emojis:
    print(e)

## multiple word expression (mwe) tokenizer
from nltk.tokenize import MWETokenizer
from nltk import word_tokenize
text = "this is the text mining class, it is supposed to be a hybrid course"
tokenizer = MWETokenizer()
tokenizer.add_mwe(('text','mining'))
tokenizer.add_mwe(('hybrid', 'course'))
print(tokenizer.tokenize(word_tokenize(text))) # it takes a list of word as input

## Define all multi-word expressions at the beginning
mwe_tokenizer = MWETokenizer([('machine', 'learning'), ('San', 'Francisco')])
text = "I visited the bay area last year to attend a machine learning conference in San Francisco."
tokens = mwe_tokenizer.tokenize(word_tokenize(text))
print("Tokenized Text:", tokens)

## n-gram tokenization
import nltk
from nltk.util import ngrams
from nltk.tokenize import word_tokenize
text = "I love CSU East Bay."
tokens = word_tokenize(text)
bigrams = list(ngrams(tokens, 2))  # 2-grams or bi-gram
trigrams = list(ngrams(tokens, 3))  # 3-grams or tri-gram
print("Bigrams:", bigrams)
print("Trigrams:", trigrams)

## creating n-gram text features
from sklearn.feature_extraction.text import CountVectorizer
documents = [
    "I love Python programming.",
    "Python is great for data analysis.",
    "Natural Language Processing is fun."
]
vectorizer = CountVectorizer(ngram_range=(1, 2))  # Extract unigrams and bigrams
X = vectorizer.fit_transform(documents)
print("Feature names:", vectorizer.get_feature_names_out())
print("Document-term matrix:\n", X.toarray())

## using n grams for similarity measurement
from nltk.util import ngrams
from nltk.tokenize import word_tokenize
import string

def generate_ngrams(text, n_values = [2,3]):
    # Tokenize the text and remove punctuation
    tokens = word_tokenize(text.lower())  # Convert to lowercase for case-insensitive comparison
    tokens = [token for token in tokens if token not in string.punctuation]
    
    ngram_sets = set()
    for n in n_values:
        ngram_sets.update(ngrams(tokens, n))  # Add n-grams to the set
      
    return ngram_sets

def jaccard_similarity(set1, set2):
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    return len(intersection) / len(union) if len(union) > 0 else 0

text1 = "I love data analytics and machine learning is great."
text2 = "Data analytics is my favorite, especially when learning machine learning."
text3 = "I love eating donuts, especially the ones with chocolate chips"
text4 = "I love data analytics and machine learning is fatanstic."

bitrigrams_text1 = generate_ngrams(text1)
bitrigrams_text2 = generate_ngrams(text2)
bitrigrams_text3 = generate_ngrams(text3)
bitrigrams_text4 = generate_ngrams(text4)

similarity1_2 = jaccard_similarity(bitrigrams_text1, bitrigrams_text2)
similarity1_3 = jaccard_similarity(bitrigrams_text1, bitrigrams_text3)
similarity1_4 = jaccard_similarity(bitrigrams_text1, bitrigrams_text4)

print(similarity1_2,similarity1_3,similarity1_4)

## Word length distribution
import matplotlib.pyplot as plt
from nltk.tokenize import word_tokenize
from scipy.stats import gaussian_kde

# two text with similar meaning, one using simple words, the other using complex words
text_simple = "Language tools help people understand text."
text_complex = "Linguistic computational methodologies facilitate textual comprehension."

def word_length_dist(text):
    tokens = word_tokenize(text.lower())
    
    # compute word length distribution
    word_lengths = np.array([len(w) for w in tokens if w.isalpha()])
    
    # histogram
    plt.hist(word_lengths, bins=[2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
             density=True)
    
    # smoothed curve, assuming a gaussian dist, then estimate the height for x
    kde = gaussian_kde(word_lengths) 
    x = np.linspace(2, 20, 100)
    plt.plot(x, kde(x))
    
    # mean line
    mean_length = word_lengths.mean()
    plt.axvline(mean_length, linestyle="--", label=f"Mean = {mean_length}", color= "red")
    
    plt.xlabel("Word Length")
    plt.ylabel("Density")
    plt.title("Histogram of Word Length Distribution")
    plt.legend()
    plt.show()
    
word_length_dist(text_simple)
word_length_dist(text_complex)

## use average word length as a writing complexity index
from nltk.tokenize import sent_tokenize, word_tokenize

text_simple = "Language tools help people understand text."
text_complex = "Linguistic computational methodologies facilitate textual comprehension."

def writing_complexity_index(text):
    
    scores = {}
    
    for i, sent in enumerate(sent_tokenize(text)):
        words = [w for w in word_tokenize(sent) if w.isalpha()]
        avg_len = sum(len(w) for w in words) / len(words)
        scores[f"sent {i}"] = round(avg_len, 2)
        
    return scores

print(writing_complexity_index(text_simple))
print(writing_complexity_index(text_complex))
