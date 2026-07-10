import pandas as pd
import re
import os

### step 1: pre-processing data
os.chdir(r'C:\all\Course Slides\Text Analytics and Generative AI\2026spring\04 nb_language_model')
dataset = pd.read_csv("spamvsham.csv",sep="\t",
                      header = None,names = ["Class","Txt"])

dataset = dataset.sample(frac=1)
divide = int(0.8*len(dataset))
train_set,test_set = dataset[:divide].reset_index(drop=True),dataset[divide:].reset_index(drop=True)

train_set['Txt'] = train_set['Txt'].str.replace("\W"," ")
train_set['Txt'] = train_set['Txt'].str.lower()
train_set['Txt'] = train_set['Txt'].str.split()

vocabulary = list(set([i for email in train_set['Txt']
              for i in email]))
print(len(vocabulary))

### step 2: get ready for parameter calcuation
wordDist = {word: [0]*len(train_set['Txt']) for word in vocabulary}
for word in wordDist:
    for idx, email in enumerate(train_set['Txt']):
        if word in email:
            wordDist[word][idx] = 1
df_wordDist = pd.DataFrame(wordDist) # (# docs, vocab size)
# may also use np to obtain wordDist
# wordDist = np.zeros((len(vocabulary),len(train_set)))
# for wordIdx in range(wordDist.shape[0]):
#     for emailIdx in range(range(wordDist.shape[1])):
#         if vocabulary[wordIdx] in train_set["txt"][emailIdx]:
#             wordDist[wordIdx,emailIdx]=1

train_set_complete = pd.concat([train_set,df_wordDist],axis = 1)
train_set_spam = train_set_complete.loc[train_set_complete["Class"]=="spam",]
train_set_ham = train_set_complete[train_set_complete["Class"]=="ham"]

### step 3: calculate parameters
theta_y = len(train_set_spam)/len(train_set_complete) # percentage of spam email
theta_j_given_spam = {word: 0 for word in vocabulary} # initializing
theta_j_given_ham = {word: 0 for word in vocabulary} # initializing
for word in vocabulary:
    # theta_j_given_spam
    n_spam_with_word = sum(train_set_spam[word])
    p_spam_with_word = (1+n_spam_with_word)/(2+len(train_set_spam))
    theta_j_given_spam[word] = p_spam_with_word
    # theta_j_given_ham
    n_ham_with_word = sum(train_set_ham[word])
    p_ham_with_word = (1+n_ham_with_word)/(2+len(train_set_ham))
    theta_j_given_ham[word] = p_ham_with_word

### step 4: define classifier
def classify(email):
    
    preprocess = re.sub("\W"," ",email).lower().split()
    
    priorSpam = theta_y
    priorHam = 1-theta_y
    
    # 1.p(spam | email)
    for word in preprocess:
        if word in theta_j_given_spam:
            priorSpam *= theta_j_given_spam[word]
        else:
            priorSpam *= 1 / (2+len(train_set_spam))
    # 2.p(ham | email)
    for word in preprocess:
        if word in theta_j_given_ham:
            priorHam *= theta_j_given_ham[word]
        else:
            priorHam *= 1 / (2+len(train_set_ham))
    
    # compare p(spam | email) to p(ham | email)
    if priorSpam > priorHam:
        print(f"{email} is a Spam")
    elif priorHam > priorSpam:
        print(f"{email} is a Ham")
    else:
        print("neutral")
    
classify("WINNER!!! you have won the first prize!")
classify("sounds good, see you then.")
