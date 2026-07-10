'''
method: directly use GloVe embeddings to convert each sentence into a 
(max_len, 50) matrix, then use a Bidirectional basic RNN for prediction

predict emoji given a sentence, such as 
never talk to me again 😞
I am proud of your achievements 😄
It is the worst day in my life 😞
Miss you so much ❤️
food is life 🍴
I love you mum ❤️
Stop saying bullshit 😞
congratulations on your acceptance 😄
The assignment is too long 😞
I want to go play ⚾
'''

import numpy as np
import emoji
import tensorflow as tf
import csv
import os

os.chdir(r'C:\all\Course Slides\Text Analytics and Generative AI\2026spring\09 dl text classification and lstm and attention\2. emoji prediction')

### step 1: define helper functions
def convert_to_one_hot(Y, C):
    '''
    arg:
        C: number of classes
        Y: 1-d np array, showing class labels such as [4,2,1,3,...]
    return:
        one-hot encoded Y
    '''
    return np.eye(C)[Y.reshape(-1)]

def read_csv(filename):
    '''
    used to read first column text, second column label csv files
    '''
    phrase = []
    emoji_labels = []

    with open(filename, encoding='utf8') as csvDataFile:
        csvReader = csv.reader(csvDataFile)
        for row in csvReader:
            phrase.append(row[0])
            emoji_labels.append(row[1])

    X = np.asarray(phrase)
    Y = np.asarray(emoji_labels, dtype=int)

    return X, Y

# create a mapping of the dataset labels to the emoji
emoji_dictionary = {
    "0": "\u2764\uFE0F",   # heart
    "1": ":baseball:",
    "2": ":smile:",
    "3": ":disappointed:",
    "4": ":fork_and_knife:"
}

def label_to_emoji(label):
    """
    converts a label (int or string) into the corresponding emoji
    """
    return emoji.emojize(emoji_dictionary[str(label)])

def read_glove_vecs(glove_file):
    '''
    read GloVe word vectors
    '''
    with open(glove_file, 'r', encoding="utf8") as f:
        words = set()
        word_to_vec_map = {}

        for line in f:
            line = line.strip().split()
            curr_word = line[0]
            words.add(curr_word)
            word_to_vec_map[curr_word] = np.array(line[1:], dtype=np.float64)

        i = 1
        words_to_index = {}
        index_to_words = {}

        for w in sorted(words):
            words_to_index[w] = i
            index_to_words[i] = w
            i += 1

    return words_to_index, index_to_words, word_to_vec_map

def sentence_to_glove(sentence, word_to_vec_map, max_len, emb_dim=50):
    """
    Converts one sentence into a (max_len, emb_dim) matrix using GloVe vectors.
    Words not found in GloVe are left as zero vectors.
    
    Arguments:
    sentence -- string
    word_to_vec_map -- dictionary mapping word -> GloVe vector
    max_len -- maximum sentence length
    emb_dim -- embedding dimension
    
    Returns:
    X -- numpy array of shape (max_len, emb_dim)
    """
    words = sentence.lower().split()
    X = np.zeros((max_len, emb_dim))

    for i, w in enumerate(words):
        if i < max_len and w in word_to_vec_map:
            X[i, :] = word_to_vec_map[w]

    return X

def sentences_to_glove_matrix(X_sentences, word_to_vec_map, max_len, emb_dim=50):
    """
    Converts an array of sentences into shape (m, max_len, emb_dim)
    """
    m = X_sentences.shape[0]
    X_out = np.zeros((m, max_len, emb_dim))

    for i in range(m):
        X_out[i] = sentence_to_glove(X_sentences[i], word_to_vec_map, max_len, emb_dim)

    return X_out

### step 2: load and preprocess dataset
X_train, Y_train = read_csv('train_emoji.csv')
X_test, Y_test = read_csv('test_emoji.csv')

# check first 10 training examples
for idx in range(10):
    print(X_train[idx], label_to_emoji(Y_train[idx]))

# convert labels to one-hot
Y_oh_train = convert_to_one_hot(Y_train, C=5)
Y_oh_test = convert_to_one_hot(Y_test, C=5)

# load glove
word_to_index, index_to_word, word_to_vec_map = read_glove_vecs('glove.6B.50d.txt')

# determine max sentence length from training set
max_len = max(len(sentence.lower().split()) for sentence in X_train)

# convert train/test sentences directly to GloVe matrices
X_train_glove = sentences_to_glove_matrix(X_train, word_to_vec_map, max_len, emb_dim=50)
X_test_glove = sentences_to_glove_matrix(X_test, word_to_vec_map, max_len, emb_dim=50)

print("X_train_glove shape:", X_train_glove.shape)  # (m, max_len, 50)
print("X_test_glove shape:", X_test_glove.shape)

### step 3: define model
def model(max_len, emb_dim=50):
    '''
    define model using Bidirectional SimpleRNN
    input shape: (max_len, emb_dim)
    '''
    inputs = tf.keras.layers.Input(shape=(max_len, emb_dim))   # (m, max_len, 50)

    X = tf.keras.layers.Bidirectional(
        tf.keras.layers.SimpleRNN(32, activation='tanh')
    )(inputs)

    X = tf.keras.layers.Dense(20, activation="tanh")(X)
    outputs = tf.keras.layers.Dense(5, activation="softmax")(X)

    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)
    return model

### step 4: model training
model = model(max_len, emb_dim=50)
model.summary()

opt = tf.keras.optimizers.Adam(learning_rate=0.005, beta_1=0.9, beta_2=0.999)
model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(
    X_train_glove,
    Y_oh_train,
    epochs=100,
    batch_size=10,
    verbose=2
)

### step 5: prediction
predicted_prob = model.predict(X_test_glove)

for index, value in enumerate(predicted_prob):
    predicted_label = np.argmax(value)
    true_label = Y_test[index]
    print(X_test[index], label_to_emoji(predicted_label), label_to_emoji(true_label))