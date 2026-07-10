
# step 1: sample
sentences = [
    "i like deep learning",
    "i like machine learning",
    "deep learning is fun",
    "machine learning is powerful"
]

# step 2: tokenize text
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

tokenizer = Tokenizer()
tokenizer.fit_on_texts(sentences)

sequences = tokenizer.texts_to_sequences(sentences) # directly get one hot encoding
word_index = tokenizer.word_index
vocab_size = len(word_index) + 1 # 0 is usually reserved for padding, now the word index starts from 1
print(word_index)

# step 3: cbow training data
# context -> target
window_size = 1 # context1, target, context2

X = []
y = []

for seq in sequences:
    for i in range(window_size, len(seq) - window_size):
        context = seq[i - window_size:i] + seq[i + 1:i + window_size + 1]
        target = seq[i]
        X.append(context)
        y.append(target)

X = np.array(X)
y = np.array(y) # example, using "I" and "deep" to predict "like"

print("X shape:", X.shape)
print("y shape:", y.shape)

# build embedding model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Dense, Flatten

embedding_dim = 8

model = Sequential([
    Embedding(input_dim=vocab_size,
              output_dim=embedding_dim,
              input_shape=(2 * window_size,),
              name="embedding"), 
    Flatten(),
    Dense(vocab_size, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy"
)

model.fit(X, y, epochs=300, verbose=0)
embedding_matrix = model.get_layer("embedding").get_weights()[0]

