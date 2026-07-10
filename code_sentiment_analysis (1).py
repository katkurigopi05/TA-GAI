### 0. installing the packages
'''
pip install textblob
pip install vaderSentiment
'''
# ------------------------------------------------------------------------------------------------------------
### 1. sentiment analysis with blob

from textblob import TextBlob
b = TextBlob("I am sick today")
print(b.sentiment)
# the result: Sentiment(polarity=-0.4642857142857143, subjectivity=1.0)
# polarity is between -1 and 1. Negative means negative sentiment.
# subjectivity is from 0 to 1. 0 means very objective, 1 means subjective

# other examples
text = TextBlob("Textblob is amazingly simple to use. What great fun!")
text.sentiment.polarity
text.sentiment.subjectivity
# ------------------------------------------------------------------------------------------------------------
### 2. sentiment analysis with  VADER (Valence Aware Dictionary and sEntiment Reasoner)

# different from TextBlob sentiment analysis, which is based on training preclassified data.
# the vader sentiment analysis is lexicon based. 
# meaning that we use a dictionary that maps words to a score from -4 to 4 (-4 is most negative)
# in vader lexcon, even emotions are mapped: e.g. /-: and 0:-3 get mapped to  -1.3 and 1.5.
# humans are used to rate the score of each word and the scores are averaged.
# the sentence sentiment is then normalized sum of the sentiments from each words to keep it from -1 to 1.
# x is the sum of sentiment scores from all scored words, and the vader sentence sentiment is x/sqrt(x^2+a), a is usually set to 15.
# no need to train positive or negative corpus
# more computational efficient than other machine learning and deep learning approaches

# redo the previous example, but with vader
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
analyzer = SentimentIntensityAnalyzer()
sent = analyzer.polarity_scores("I am sick today")
print(sent)
sent2 = analyzer.polarity_scores("Chinese Government banned Bitcoin related transactions among financial institutes")
print(sent2)
# we get three sentiments and a compound score. 
# compound is between -1 and 1.

# vader can analyze emojis!
text1 = "😢"
text2 = "😭"
text3 = "😞"
text4 = "😠"
text5 = "😄"
text6 = "😍!"
analyzer = SentimentIntensityAnalyzer()
for emoji in [text1, text2, text3, text4, text5, text6]:
    print(emoji, analyzer.polarity_scores(emoji))
#------------------------------------------------------------------------------------------------------------
### 3. lexicon based

import os
os.chdir(r'C:\all\Course Slides\Text Analytics and Generative AI\2026spring\05 sentiment analysis and topic modeling')
with open("loughran_negative.txt",'r') as f:
    negative = [x.lower().strip('\n') for x in f.readlines()]

import nltk
f = open('post.txt','r')
contents = " ".join([x.lower() for x in f.readlines()])
f.close()
wordlist = nltk.word_tokenize(contents)
length = len(wordlist)
negcount = sum([1 if i in negative else 0 for i in wordlist])
print(negcount/length)
#------------------------------------------------------------------------------------------------------------
### 4. pretrained deep learning models
from flair.models import TextClassifier
from flair.data import Sentence
classifier = TextClassifier.load("sentiment")
sentence = Sentence("What a sunny day, let's go swimming.")
classifier.predict(sentence)
sentence.labels
sentence.labels[0].value
sentence.labels[0].score

sentence = Sentence("What a gloomy day, let's stay at home.")
classifier.predict(sentence)
sentence.labels
sentence.labels[0].value
sentence.labels[0].score
#------------------------------------------------------------------------------------------------------------
### 5 emotion detection, Anger, Fear, Sadness, Joy, Disgust, Surprise, Trust, Anticipation, positive and negative
# it is a lexicon based model

from nrclex import NRCLex

text = "I was shocked and furious, but also a little hopeful."
doc = NRCLex(text)

print("Top emotions:", doc.top_emotions)          # list of (emotion, score)
print("Raw counts:", doc.raw_emotion_scores)      # dict: emotion -> count
print("Affect frequencies:", doc.affect_frequencies)  # normalized frequencies

# track patient emotions to alert depression 
import pandas as pd
import matplotlib.pyplot as plt

# Longitudinal emotional journal entries
data = [
    ("2026-01-01", "ER tonight. I'm frightened by the chest pain and nervous about the tests. I feel uneasy but still hopeful."),
    ("2026-01-03", "No clear answers. I'm worried and tense. I keep imagining the worst and feel scared at night."),
    ("2026-01-05", "The waiting room was chaotic. I felt annoyed and anxious. I tried to stay calm, but I was afraid."),
    ("2026-01-07", "Follow-up appointment scheduled. I'm fearful and stressed. I hate not knowing what's happening."),
    ("2026-01-10", "Work is harder. I'm exhausted and uneasy. I feel less happy than usual."),
    ("2026-01-12", "Another episode. I panicked and felt terrified. The pain shocked me again."),
    ("2026-01-15", "I keep replaying it. I'm worried all day. I feel tense, irritable, and frustrated."),
    ("2026-01-18", "The nurse dismissed my questions. I felt angry and insulted. It made me more afraid."),
    ("2026-01-21", "I’m sleeping poorly. I feel sad and drained. Nothing feels fun lately."),
    ("2026-01-24", "Bills arrived. I'm stressed and bitter. I feel anxious and upset."),
    ("2026-01-27", "Food tastes off and my stomach feels sick. I feel disgusted and uncomfortable."),
    ("2026-01-30", "Another long wait at the clinic. I felt furious and resentful. The whole process feels gross."),
    ("2026-02-02", "I woke up scared again. My heart raced. I feel fearful and helpless."),
    ("2026-02-05", "I tried to enjoy a movie but felt nothing. Joy feels distant. I'm sad and empty."),
    ("2026-02-08", "I feel irritated by everyone. Small things make me angry. I'm tense and worried."),
    ("2026-02-11", "A surprise call from the hospital about paperwork—nothing urgent, just confusing. I felt startled but mostly annoyed."),
    ("2026-02-14", "Valentine’s Day. I should feel happy, but I feel depressed. I'm sad and disappointed."),
    ("2026-02-17", "The smell in the waiting area was disgusting. I felt sick and disgusted. I left angry."),
    ("2026-02-20", "I’m afraid the pain will return. I feel nervous constantly. I hate this."),
    ("2026-02-23", "I snapped at a friend. I feel guilty, but also angry. I’m tired and hopeless."),
    ("2026-02-26", "I’m losing interest in everything. I feel miserable, sad, and drained. Nothing feels good."),
    ("2026-03-01", "Another sudden pain episode. It surprised me again, but I'm mostly terrified and upset."),
    ("2026-03-04", "I feel disgusted with my body. I feel sick, angry, and ashamed."),
    ("2026-03-07", "The doctor was rushed. I felt furious and ignored. I left anxious and upset."),
    ("2026-03-10", "I can't relax. I'm fearful all the time. I feel miserable and depressed."),
    ("2026-03-13", "A small surprise when my test portal updated, but it didn’t change anything. I felt startled, then sad."),
    ("2026-03-16", "I feel bitter and angry. I’m disgusted by how the system treats people. I feel hopeless."),
    ("2026-03-19", "I tried to go outside but felt no joy. I'm sad and tired. Everything feels heavy."),
    ("2026-03-22", "I feel tense and afraid. I'm irritated and angry. My stomach feels sick again—disgusting."),
    ("2026-03-25", "Another bill. I feel furious. I feel trapped and scared. I feel depressed and hopeless."),
    ("2026-03-28", "I’m disgusted by food lately. I feel sick and nauseated. I'm angry at myself and sad."),
    ("2026-03-31", "I feel exhausted and miserable. Joy is gone. I'm sad, fearful, and angry."),
    ("2026-04-03", "A surprise fire alarm in the building startled me. My bigger feelings are fear and anger."),
    ("2026-04-06", "I feel disgusted and ashamed. I feel depressed. I’m angry that nothing helps."),
    ("2026-04-09", "I keep thinking the worst. I'm terrified and hopeless. I feel miserable every day."),
    ("2026-04-12", "I’m furious with the delays. I'm anxious and scared. Everything feels disgusting."),
    ("2026-04-15", "I feel numb. I don't feel happy. I feel sad, angry, and afraid."),
    ("2026-04-18", "Another unexpected appointment change surprised me, but mostly I feel bitter and upset."),
    ("2026-04-21", "I feel sick of everything. Disgust is constant. I feel depressed and hopeless."),
    ("2026-04-24", "I can't focus. I'm fearful and stressed. I'm angry at the world. Joy feels impossible."),
    ("2026-04-27", "I feel miserable and ashamed. I'm disgusted, angry, and scared. I don’t see a way out."),
    ("2026-04-30", "End of the month. I'm furious, terrified, and depressed. Joy is absent. I'm disgusted and exhausted."),
]


df = pd.DataFrame(data, columns=["date", "text"])
df["date"] = pd.to_datetime(df["date"])

emotions = ["anger", "fear", "sadness", "joy", "disgust", "surprise"]

# Extract emotion scores
emotion_rows = []
for text in df["text"]:
    doc = NRCLex(text)
    raw = doc.raw_emotion_scores
    row = {emotion: raw.get(emotion, 0) for emotion in emotions}
    emotion_rows.append(row)

emotion_df = pd.DataFrame(emotion_rows)
df = pd.concat([df, emotion_df], axis=1)

# use moving average to smooth daily count
WINDOW = 7
smoothed = (
    df.set_index("date")[emotions]
      .rolling(window=WINDOW, min_periods=1)
      .mean()
      .reset_index()
)

# Plot each emotion: raw vs smoothed (optional) or smoothed only
for e in emotions:
    plt.figure()
    plt.plot(smoothed["date"], smoothed[e], label=f"{WINDOW}-entry moving avg")
    plt.title(f"{e}")
    plt.xlabel("Date")
    plt.ylabel("NRCLex score")
    plt.legend()
    plt.tight_layout()
    plt.show()
#------------------------------------------------------------------------------------------------------------
### 6 HuggingFace Emotion Model
# transformer based model

from transformers import pipeline

text = """
I absolutely love the camera quality, but the battery life makes me frustrated.
Overall I'm excited about the phone, though slightly worried about durability.
"""

emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=True
)

results = emotion_classifier(text)
#------------------------------------------------------------------------------------------------------------
### 7 model trainedon the GOEmotion dataset
# transformer based model
# https://www.kaggle.com/datasets/debarshichanda/goemotions

from transformers import pipeline
text = """
I felt admiration and pride watching your success.
There was amusement in the chaos, but also anger and annoyance at the delays.
At first, I disapproved and felt disappointment.
The situation caused confusion and embarrassment.
I was afraid and nervous, almost overwhelmed with fear and grief.
I felt disgust at how unfair it seemed.
Still, I had hope and optimism, even desire for a better outcome.
Your help gave me gratitude and relief.
When we succeeded, I felt joy, excitement, love, and approval.
Looking back, I realized my mistakes and felt remorse.
Some rude comments sparked sadness, but the ending brought surprise.
Through it all, I maintained trust and caring for everyone involved.
"""
classifier = pipeline(
    "text-classification",
    model="SamLowe/roberta-base-go_emotions",
    top_k=None
)
results = classifier(text)
#------------------------------------------------------------------------------------------------------------
# 8. if not using vader and there are emojis, convert emoji to words first

from nrclex import NRCLex
import emoji
text = "I love it 😍 but hate this 😡"
# convert emojis to words
text_demojized = emoji.demojize(text)
print(text_demojized)
emotion = NRCLex(text_demojized)
print(emotion.raw_emotion_scores)