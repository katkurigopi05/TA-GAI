### Load data
import pytreebank # you need to install this library
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import seaborn as sns
from flair.models import TextClassifier
from flair.data import Sentence

os.chdir(r"C:\all\Course Slides\Text Analytics and Generative AI\2026spring\05 sentiment analysis and topic modeling")
data = pytreebank.load_sst("/kaggle/input/stanford-sentiment-treebank-v2-sst2/SST2-Data/SST2-Data/trainDevTestTrees_PTB/trees/")

# check the tree structure data
# the first number is the sentiment score of a full sentence
# 5 is the highest sentiment, and 1 is the lowest sentiment
# the rest of the lists, are parsed trees of the sentence along with the scores. 
# we only need to focus on the full sentence (i,e., the first value in the list), but not the tree
for i in data['train']:
    print(i.to_labeled_lines())
    break

# Store train, dev and test in separate files under working directory
for cat in ['train','test','dev']:
    with open(f"data_{cat}.txt","w") as file:
        for i in data[cat]:
            file.write(f"label{i.to_labeled_lines()[0][0]+1}\t{i.to_labeled_lines()[0][1]}\n")
            
### data exploration
# Read train data
df = pd.read_csv('data_train.txt', sep='\t', header=None, names=['sentiment', 'text'], encoding = 'ISO-8859-1')
df['sentiment'] = df['sentiment'].str.replace('label', '')
df['sentiment'] = df['sentiment'].astype(int).astype('category')

# check if data is balanced
ax = df['sentiment'].value_counts(sort=False).plot(kind='barh')
ax.set_xlabel('Number of Samples in training Set')
ax.set_ylabel('Label')

### define the classifer base model

# specific classifiers will inherit shared methods from this class
class Base:

    def read_data(self, fname, lower_case = False, colnames=['sentiment', 'text']):
        df = pd.read_csv(fname, sep='\t', header=None, names=colnames, encoding = 'ISO-8859-1')
        df['sentiment'] = df['sentiment'].str.replace('label', '')
        df['sentiment'] = df['sentiment'].astype(int).astype('category')
        # Optional lowercase for test data (if model was trained on lowercased text)
        if lower_case:
            df['text'] = df['text'].str.lower()
        return df

    def accuracy(self, df):
        acc = accuracy_score(df['sentiment'], df['pred'])
        f1 = f1_score(df['sentiment'], df['pred'],average='macro')
        print(f"Accuracy: {acc}\nF1-score: {f1}")
        
    def cf_matrix(self, df):
        print(confusion_matrix(df['sentiment'], df['pred']))
        
    def cmHeatMap(self, df):
        ax = sns.heatmap(confusion_matrix(df['sentiment'], df['pred']), annot=True, cmap='Blues') # annot = True will label the value on heat map
        ax.set(xlabel='Prediction', ylabel='Actual')
        plt.show()

### evaluate textblob sentiment

class TextBlobSentiment(Base):
    
    def __init__(self):
        super().__init__()

    def score(self, text):
        from textblob import TextBlob
        return TextBlob(text).sentiment.polarity

    def predict(self, test_file, lower_case):
        df = self.read_data(test_file, lower_case)
        df['score'] = df['text'].apply(self.score)
        # convert textblob -1 to 1 to 1 to 5 scoring
        df['pred'] = pd.cut(df['score'],
                            bins=5,
                            labels=[1, 2, 3, 4, 5])
        df = df.drop('score', axis=1)
        return df

textblobeval = TextBlobSentiment()
df = textblobeval.predict("data_test.txt",False)
textblobeval.accuracy(df) # very low
textblobeval.cf_matrix(df) # very low
textblobeval.cmHeatMap(df) # very low
# you can see the erorrs occur mostly in the 2-3 prediction, 
# so tuning the threshold for sentiment classification is very important

### evaluate vader sentiment

class VaderSentiment(Base):

    def __init__(self):
        super().__init__()
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        self.vader = SentimentIntensityAnalyzer()

    def score(self, text):
        return self.vader.polarity_scores(text)['compound']

    def predict(self, test_file, lower_case):
        df = self.read_data(test_file, lower_case)
        df['score'] = df['text'].apply(self.score)
        df['pred'] = pd.cut(df['score'],
                            bins=5,
                            labels=[1, 2, 3, 4, 5])
        df = df.drop('score', axis=1)
        return df

vadereval = VaderSentiment()
df = vadereval.predict("data_test.txt",False)
vadereval.accuracy(df) # very low
vadereval.cf_matrix(df) # very low
vadereval.cmHeatMap(df) # very low
# you can see it has the same problem, but the diagnal is much darker (more correct prediction)

### logistic regression
# Textblob and Vader sentiment analysis are both rule based.

class LogisticRegressionSentiment(Base):
    
    def __init__(self):
        super().__init__()
        from sklearn.linear_model import LogisticRegression
        self.model = LogisticRegression(multi_class='auto',solver='liblinear') # have 5 classes, use liblinear to speed up the convergence
        
    def predict(self, train_file, test_file, lower_case):
        # compute tfidf as features
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer()
        train_df = self.read_data(train_file, lower_case)
        test_df = self.read_data(test_file, lower_case)
        df = pd.concat([train_df, test_df]) # row bind train and test to do a single TFIDF to make sure the len(vocab) is the same for both dataset
        X = vectorizer.fit_transform(df["text"]).toarray()
        
        # split X_train again
        X_train = X[:train_df.shape[0],:] # shape (m_train, len(vocab))
        X_test = X[train_df.shape[0]:,:] # shape (m_test, len(vocab))
        
        # train the model and generate prediction
        y_train = train_df["sentiment"] # shape (m_train, 1)
        y_test = test_df['sentiment'] # shape (m_test, 1)
        model = self.model.fit(X_train, y_train)
        test_df['pred'] = model.predict(X_test)
        return test_df
    
logistic = LogisticRegressionSentiment()
df = logistic.predict("data_train.txt","data_test.txt",False)
logistic.accuracy(df) 
logistic.cf_matrix(df) 
logistic.cmHeatMap(df) 
# the accuracy is much better

### SGD with hinge loss function.
class SGDSentiment(Base):

    def __init__(self):
        super().__init__()
        from sklearn.linear_model import SGDClassifier
        self.model = SGDClassifier(
                    loss='hinge', # hinge loss is used for SVM training. SGD using hinge loss is a SVM classifier
                    penalty='l2',
                    alpha=1e-3,
                    max_iter=100,
                    learning_rate="optimal"
                )

    def predict(self, train_file: str, test_file: str, lower_case: bool=False) -> pd.DataFrame:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer()
        train_df = self.read_data(train_file, lower_case)
        test_df = self.read_data(test_file, lower_case)
        df = pd.concat([train_df, test_df]) # row bind train and test to do a single TFIDF to make sure the len(vocab) is the same for both dataset
        X = vectorizer.fit_transform(df["text"]).toarray()
        
        # split X_train again
        X_train = X[:train_df.shape[0],:] # shape (m_train, len(vocab))
        X_test = X[train_df.shape[0]:,:] # shape (m_test, len(vocab))
        
        # train the model and generate prediction
        y_train = train_df["sentiment"] # shape (m_train, 1)
        y_test = test_df['sentiment'] # shape (m_test, 1)
        model = self.model.fit(X_train, y_train)
        test_df['pred'] = model.predict(X_test)
        return test_df
    
sgd = SGDSentiment()
df = sgd.predict("data_train.txt","data_test.txt",False)
sgd.accuracy(df) 
sgd.cf_matrix(df) 
sgd.cmHeatMap(df) 

### try flair, the pretrained deep learning model
class FlairSentiment(Base):

    def __init__(self):
        super().__init__()
        # load Flair sentiment classifier
        from flair.models import TextClassifier
        from flair.data import Sentence
        self.classifier = TextClassifier.load("sentiment")  # pretrained binary sentiment
        self.Sentence = Sentence

    def score(self, text):
        """
        Returns a signed polarity score in [-1, 1]:
         - positive label -> +confidence
         - negative label -> -confidence
        """
        sent = self.Sentence(text)
        self.classifier.predict(sent)
        # sentiment label is stored in sent.labels[0].value and confidence in .score
        label = sent.labels[0].value
        conf = sent.labels[0].score
        return conf if label == "POSITIVE" else -conf

    def predict(self, test_file, lower_case=False):
        df = self.read_data(test_file, lower_case)
        # compute score for each row (may take a while if large test set)
        df['score'] = df['text'].apply(self.score)
        # convert signed [-1,1] score into 1-5 bins consistent with other methods
        df['pred'] = pd.cut(df['score'],
                            bins=5,
                            labels=[1, 2, 3, 4, 5])
        df = df.drop('score', axis=1)
        return df

# Run flair evaluation (example)
flaireval = FlairSentiment()
df = flaireval.predict("data_test.txt", False)
flaireval.accuracy(df)
flaireval.cf_matrix(df)
flaireval.cmHeatMap(df)

### conclusion: trained sentiment classifier within the same context work better in your context than the general purpose ones.
### 
