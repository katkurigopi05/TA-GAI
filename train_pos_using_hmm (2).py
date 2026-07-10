import nltk
import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split

### part 1: prepare the data
# reading the Treebank tagged sentences
nltk_data = list(nltk.corpus.treebank.tagged_sents(tagset='universal'))

# print the first two sentences along with tags
print(nltk_data[:2])

# print each word with its respective tag for first two sentences
for sent in nltk_data[:2]:
  for t in sent:
    print(t)

# split data into training and validation set in the ratio 80:20
train_set, test_set = train_test_split(nltk_data,
                                      train_size = 0.80,
                                      test_size = 0.20,
                                      random_state = 11)

# create list of train and test tagged words
# we combine all sentences together in train/test set and will use "." to indicate the start of a sentence.
# also note that the tag for all special characters are ".".
train_tagged_words = [t for sent in train_set for t in sent]
test_tagged_words = [t for sent in test_set for t in sent]
print(len(train_tagged_words))
print(len(test_tagged_words))

# check some of the tagged word.
train_tagged_words[:100]

# check how many unique tags are present in training data
tags = {tag for word,tag in train_tagged_words} # use set to direclty get unique values
tags = list(tags) # convert set to list to make it subscriptable, e.g., tags[0] only works for list, not set.
print(len(tags))
print(tags)
# note that there is a "." tag, used to indicate the end of a sentence
 
# check total # of words in vocabulary
vocab = {word for word,tag in train_tagged_words}
print(len(vocab))

### part2: train emission and transition prob

# compute Emission Probability
def p_word_given_tag(word, tag, data = train_tagged_words):    
    '''
    Parameters
    ----------
    word : TYPE: str
        a word in vocab
    tag : TYPE: str
        one of the 12 tags in treebank dataset
    data : TYPE, list of tuple
        the dataset to trian emission prob, in format of [(word,tag)]

    Returns
    -------
    count_word_given_tag/count_tag : TYPE: float
        P(word|tag)
    '''
    if word in vocab:
        # get all tuples where the tag is the passed-in tag
        tag_list = [t for t in data if t[1] == tag]
        
        # count the number of times the passed-in tag occurs
        count_tag = len(tag_list)
        
        # count the number of times of the passed-in word given the passed-in tag
        count_word_given_tag = len([t[0] for t in tag_list if t[0] == word and t[1] == tag])
     
        return count_word_given_tag/count_tag
    # if the word is not in the vocab (i.e., unknown words never appear in trainset), emission is 0  
    # this can be problematic, will be discussed later using laplace smoothing
    # Note that when using the trained HMM to tag out-of-sample corpus, we will encounter new words
    else: 
        return 0

print(p_word_given_tag("he", "PRON", data = train_tagged_words)) # personal pronouns
print(p_word_given_tag("he", "VERB", data = train_tagged_words))
print(p_word_given_tag("he", "NOUN", data = train_tagged_words))

# compute Transition Probability
def p_t2_given_t1(t2, t1, data = train_tagged_words):
    '''
    Parameters
    ----------
    t2 : TYPE: str
        The  consequent tag in a transition probability, e.g., p(t2|t1)
    t1 : TYPE: str
        The precedent tag in a transition probability
    data : TYPE: list of tuple
        the dataset to trian emission prob, in format of [(word,tag)]

    Returns
    -------
    count_t2_t1 : TYPE: int
    count_t1 : TYPE: int
    count_t2_t1/count_t1 : TYPE: float
        P(t2|t1)
    '''
    
    # obtain the sequence of tags from the training set.
    tags = [t[1] for t in data]
    
    # compute count_t1
    count_t1 = len([t for t in tags if t == t1])
     
    # compute count_t2_t1
    count_t2_t1 = 0
    for index in range(len(tags)-1):
        if tags[index] == t1 and tags[index+1] == t2:
            count_t2_t1 += 1
    return count_t2_t1/count_t1

# creating t x t transition matrix of tags
# Matrix(i, j) represents P(jth tag after the ith tag)
tags_matrix = np.zeros((len(tags), len(tags)), dtype='float32')
for i, t1 in enumerate(list(tags)):
    for j, t2 in enumerate(list(tags)): 
        tags_matrix[i, j] = p_t2_given_t1(t2, t1)
print(tags_matrix)
print(tags_matrix.shape)

# convert the matrix to a df for better readability
tags_df = pd.DataFrame(tags_matrix, 
                       columns = list(tags), 
                       index=list(tags))

### part3: defining the part-of-speech tagging function
    
def pos(sent):
    '''
    Parameters
    ----------
    sent : TYPE: str
        the input sentence

    Returns
    -------
    state : TYPE: list of tags for each word in the sentence
    
    Note:
    ----------
    Since each word may be 12 different tags. A sentence with n words will have 12 ** n different potential tag assignment.
    TOO MANY!
    For simplicity, we will use a greedy algorithm to tag each word of a sentence
    '''
    
    # initialize the state to be an empty list
    state = []
    
    # get the word list
    words = [word.lower() for word in nltk.word_tokenize(sent)]
    
    # for each word, check each tag, calculate the emission_prob * transition_prob
    for idx, word in enumerate(words):
        
        # for each word, initialize the probability list to store the greedy prob of each tag.
        p = [] 
        for tag in tags:
            
            # compute p_transition
            # if the current word is the first word in the sent, use "." as the previous word and tag
            if idx == 0:
                p_transition = tags_df.loc['.', tag]
            else:
                p_transition = tags_df.loc[state[-1], tag]
            
            # compute p_emission
            p_emission = p_word_given_tag(words[idx], tag)
            
            # compute p_transition x p_emission
            p_transition_p_emission = p_transition * p_emission
            p.append(p_transition_p_emission)
        
        # compute the greedy max probability state
        state_max = tags[p.index(max(p))]
        state.append(state_max)
        
    return list(zip(words, state))
        
print(pos("this is text mining class."))
print(pos("Do you see my book?"))            












