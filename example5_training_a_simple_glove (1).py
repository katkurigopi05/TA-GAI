import math
import random
from collections import Counter, defaultdict


# training examples
corpus = [
    "i like deep learning",
    "i like nlp",
    "i enjoy flying",
    "i enjoy deep learning",
    "nlp is fun",
    "deep learning is fun",
]

tokens = [sent.split() for sent in corpus]
vocab = sorted(set(w for sent in tokens for w in sent))
word2id = {w:i for i,w in enumerate(vocab)}
id2word = {i:w for w,i in word2id.items()}
V = len(vocab)

# build co-occurrence counts X_ij
window_size = 2
X = defaultdict(float)

for sent in tokens:
    ids = [word2id[w] for w in sent]
    for center_pos, i in enumerate(ids):
        left = max(0, center_pos - window_size)
        right = min(len(ids), center_pos + window_size + 1)
        for ctx_pos in range(left, right):
            if ctx_pos == center_pos:
                continue
            j = ids[ctx_pos]
            distance = abs(ctx_pos - center_pos)
            X[(i, j)] += 1.0 / distance   # co-occurence is normalized by its distance, closer words contribute more, farther words contribute less

# glove objective
def f(x, x_max=2):
    # since the max is only 2, we cap f(xij) to 2, so very frequent cooccurence will not dominate
    return x / x_max if x < x_max else 1.0

# initialize parameters
dim = 20
random.seed(0)

def rand_vec(d):
    # given dimension, generate vectors of that length
    return [ (random.random() - 0.5) * 0.02 for _ in range(d) ]

W = [rand_vec(dim) for _ in range(V)]  # initialized word embedding vectors
bW = [0] * V # biase are initialized to 0

# training using SGD
lr = 0.05 # learning rate
epochs = 20 # number of training epochs

pairs = list(X.items())

for epoch in range(1, epochs + 1):
    random.shuffle(pairs)
    total_loss = 0

    for (i, j), xij in pairs:
        wi = W[i]
        wj = W[j]

        # forward
        dot_ij = sum(a * b for a, b in zip(wi, wj))
        pred = dot_ij + bW[i] + bW[j]
        target = math.log(xij)

        weight = f(xij)
        diff = pred - target
        loss = weight * (diff ** 2)
        total_loss += loss

        # scalar grad factor
        gradient_at_diff = 2 * weight * diff # d(loss)/d(diff)

        # save old vectors so updates don't interfere
        wi_old = wi[:]
        wj_old = wj[:]

        # update embeddings: wi-=lr*g*wj_old; wj-=lr*g*wi_old
        for k in range(dim):
            W[i][k] -= lr * gradient_at_diff * wj_old[k] # d(loss)/dwi = d(loss)/d(diff) * wj
            W[j][k] -= lr * gradient_at_diff * wi_old[k] # d(loss)/dwj = d(loss)/d(diff) * wi

        # update biases
        bW[i] -= lr * gradient_at_diff
        bW[j] -= lr * gradient_at_diff

    print(f"epoch {epoch}")
    print(f"loss {total_loss}")
    
W # this is the word embedding

