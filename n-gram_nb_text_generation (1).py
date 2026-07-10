import random
import nltk
from nltk.corpus import movie_reviews
from tqdm import tqdm

# get the data
def get_reviews(label): 
    # add <s> and </s> to each review
    # the label is either "pos" or "neg"
    reviews = []
    fileids = movie_reviews.fileids(label)

    for fid in tqdm(fileids):
        words = list(movie_reviews.words(fid))
        reviews.append(["<s>"] + words + ["</s>"])

    return reviews

get_reviews("pos")[:2]

# train a bigram model
def train_bigram_model(label):
    # counts[h][x] = number of times x follows h
    # totals[h] = total number of h
    counts = {}
    totals = {}

    reviews = get_reviews(label)

    for tokens in reviews:
        for i in range(1, len(tokens)):
            h = tokens[i - 1]
            x = tokens[i]

            if h not in counts:
                counts[h] = {}
                totals[h] = 0

            if x not in counts[h]:
                counts[h][x] = 0

            counts[h][x] += 1
            totals[h] += 1

    return counts, totals

# generation
def sample_next_word(counts_h):
    #counts_h : dict, counts_h = counts[h] from the train_bigram_model function
    words = []
    weights = [] # this is just the counts of each x, the unnormalized probability

    for x in counts_h:
        words.append(x)
        weights.append(counts_h[x])

    return random.choices(words, weights=weights, k=1)[0]

def generate_review(model, max_len=120):
    #model : (counts, totals)
    counts, totals = model

    h = "<s>"        # start token
    output = []      # initialize generated words

    for _ in range(max_len):
        # If the context was never seen, stop generation
        if h not in counts:
            break

        # Sample next word
        x = sample_next_word(counts[h])

        # Stop if end-of-review token is generated
        if x == "</s>":
            break

        output.append(x)
        h = x         # update context

    return " ".join(output)

# try it out
pos_model = train_bigram_model("pos")
neg_model = train_bigram_model("neg")

# Generate reviews
print(generate_review(pos_model))
print(generate_review(neg_model))
