# 1. NLTK part of speech tag

import nltk
sample = "Part of Speech tagging does exactly what it sounds like, it tags each word in a sentence with the part of speech for that word. This means it labels words as noun, adjective, verb, etc. PoS tagging also covers tenses of the parts of speech."

tokenized = nltk.sent_tokenize(sample) # Tokenize the corpus into sentences
for i in tokenized:
    words = nltk.word_tokenize(i) # Tokenzie each sentence into words
    tagged = nltk.pos_tag(words) # tag the words
    print(tagged) # output is a list of tuples
	
'''
POS tag list:

CC	coordinating conjunction
CD	cardinal digit
DT	determiner
EX	existential there (like: "there is" ... think of it like "there exists")
FW	foreign word
IN	preposition/subordinating conjunction
JJ	adjective	'big'
JJR	adjective, comparative	'bigger'
JJS	adjective, superlative	'biggest'
LS	list marker	1)
MD	modal	could, will
NN	noun, singular 'desk'
NNS	noun plural	'desks'
NNP	proper noun, singular	'Harrison'
NNPS	proper noun, plural	'Americans'
PDT	predeterminer	'all the kids'
POS	possessive ending	parent\'s
PRP	personal pronoun	I, he, she
PRP$	possessive pronoun	my, his, hers
RB	adverb	very, silently,
RBR	adverb, comparative	better
RBS	adverb, superlative	best
RP	particle	give up
TO	to	go 'to' the store.
UH	interjection	errrrrrrrm
VB	verb, base form	take
VBD	verb, past tense	took
VBG	verb, gerund/present participle	taking
VBN	verb, past participle	taken
VBP	verb, sing. present, non-3d	take
VBZ	verb, 3rd person sing. present	takes
WDT	wh-determiner	which
WP	wh-pronoun	who, what
WP$	possessive wh-pronoun	whose
WRB	wh-abverb	where, when
'''

# given an amazon review, find all adjectives, noun, etc.
import nltk

text ="""
Initially we were happy with the product especially since we got it a very good price last Amazon Prime Day sale on July 16, 2018. We liked how we can watch and stream shows easily thru various apps like Netflix, Amazon video, Dramafever, Rakuten etc. Very lighrweight tv and just right for our needs. However to our surprise just awhile ago August 22, 2018, while streaming a drama series, the on screen display turned washed out/white screen. Turned on and off the tv several times to see if it will reboot/restart properly. Unfortunately nothing remedied it. Either you get back to that washed out screen or a totally black screen no apps at all. I have just submitted a replacement request thru Amazon customer service so we will see what happens and how fast they will address our complaint.
Just an update, so we ended up being told by Amazon, to contact Best Buy and we did that by email at the same time indicating in the letter we want a replacement. Best Buy replied to us that it is outside of the return period if we want contact Toshiba directly. So, we did just that..with sheer frustration of course being tossed around. Toshiba nicely told me that they will send the techinician and I asked which company handle this techinician is it Toshiba or a third party. Ironically, they are coordinating with who else. The Geek Squad. Oh dear..back to Best Buy then. The Geek Squad guy came on the appointment date, just a few minutes late, but was nice enough. His assessment as discussed with whoever was on the other end of the line came down to an approval for a replacement. So we were asked to bring the tv over to our local Best Buy, gave us the confirmation and work numbers. Even gave us his business card and that of his manager if in case we encounter problems. For some reason it seems it is not common for them to service products sold by Best Buy throught the Amazon website.
So we went to our local Best Buy. The lady was nice enough, and honest enough to say she was not familiar with an Amazon sale of a Best Buy product. So I had to tell her again the long story of how we got the tv etc etc. Finally someone helped her encode the return correctly and we had a store credit for the complete amount we paid for. However when we got the replacement tv, the price in store is slightly higher so we had to shoulder now the difference. Well, we just paid for it. So in short losing the advantage of that Prime deal sale price which did not work at all with a defective product. We do wish these three companies, Amazon, Best Buy and Toshiba iron out the way they handle requests for replacements and returns....seems initially both Amazon and Best Buy did not want to shoulder the return. If we had not insisted on availing the limited manufacturer's warranty, we would just have been left with a useless crap of a tv.
"""

wordlist = nltk.word_tokenize(text)
pos = nltk.pos_tag(wordlist)
adjectives = [x for x,y in pos if y.startswith("JJ")]
noun = [x for x,y in pos if y.startswith("NN")]
freq_noun = nltk.FreqDist(noun)
print(freq_noun.most_common()[:10])
freq_jj = nltk.FreqDist(adjectives)
print(freq_jj.most_common()[:10])

# help identify where marketing promises match or fail customer experience
# by analyzing marketing statement and review language.
# identifying the differences in adjs used in front of nouns.
import nltk
from nltk import sent_tokenize, word_tokenize, pos_tag
from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

def extract_adj_noun_pairs(text):
    """
    Returns a dictionary:
      noun -> list of adjectives describing it
    """
    noun_to_adjs = {}

    for sentence in sent_tokenize(text):
        tokens = word_tokenize(sentence)
        tokens = [t.lower() for t in tokens if t.isalpha() and t.lower() not in STOPWORDS]
        tagged = pos_tag(tokens)

        # look for JJ NN pattern
        for i in range(len(tagged) - 1):
            
            # obtain adjacent word and tag
            word1, tag1 = tagged[i]
            word2, tag2 = tagged[i + 1]
            
            # appending noun and adj only if the pair adj noun is not already in the dict
            if tag1.startswith("JJ") and tag2.startswith("NN"):
                if word2 not in noun_to_adjs:
                    noun_to_adjs[word2] = []
                if word1 not in noun_to_adjs[word2]:
                    noun_to_adjs[word2].append(word1)

    return noun_to_adjs

def expectation_gap(marketing_text, review_text):
    
    # get all noun_to_adjs dict
    marketing_pairs = extract_adj_noun_pairs(marketing_text)
    review_pairs = extract_adj_noun_pairs(review_text)
    
    # obtain all nouns in marketing and review statements
    all_nouns = set(marketing_pairs.keys()) | set(review_pairs.keys())

    for noun in all_nouns:
        print("NOUN:", noun)
        print("marketing adjectives:",
              marketing_pairs.get(noun, ["none"]))
        print("review adjectives:",
              review_pairs.get(noun, ["none"]))
        print("\n")

marketing = """
Our smart TV delivers a bright, clear screen with sharp detail and smooth motion.
Enjoy fast, easy setup and simple controls in a lightweight, sleek design.
Get reliable, stable performance with quick, responsive apps at an affordable, low price.
"""

reviews = """
The smart TV really is lightweight and sleek design, and setup was fast and easy. However, I don't like the lagging apps.
At first the bright screen looked clear, but later it became washed-out and dim.
Apps were quick and responsive early on, then became slow.
Unreliable performance even though the affordable price.
"""

expectation_gap(marketing, reviews)
