from tensorflow.keras.preprocessing.text import one_hot
from keras.utils import pad_sequences
from keras import Sequential
from keras.layers import Embedding

docs = ['text mining is great',
		'mining text',
		'text mined',
		'I learned text mining class',
		'text mining is easy',
		'text mining exam']

vocab_size = 50 # just set the vocab size to a larger number
encoded_docs = [one_hot(d, vocab_size) for d in docs]
print(encoded_docs)

max_length = 4 # the max length of each doc we prefer. For docs longer than 4, we truncate to length 4, for docs smaller than 4, we pad to reach length 4.
padded_docs = pad_sequences(encoded_docs, 
                            maxlen = max_length,
                            padding = 'post')
print(padded_docs)
print(padded_docs.shape) # (6,4) = (num_docs,doc_length)

model = Sequential()
# the input_dim is the vocabulory size, output_dim is the embedding length, input_length is the length of each sequence
model.add(Embedding(input_dim = vocab_size, # 50
                    output_dim = 8, # (50,8)
                    input_shape = (max_length,))) # the output from this is 4 vectors of 8 dimensions each
model.compile() # just compile the model with all default setting
model.summary()

output = model.predict(padded_docs)
print(output) # this is to show the  word embedding each word in each doc is represented with a vector of 8 length
print(output.shape) # (6,4,8) = (num_docs,doc_length,embedding_length)

# the embedding matrix is (50,8) shape, mapping from 50 vocabulary to a embedding vector with length 8.
# it converts (6,4,50) to (6,4,8) by multiplying each of the 6 docs (4,50) with the embedding matrix (50,8) to get the (4,8).
weights = model.get_weights()
print(weights)
print(weights[0].shape) # the first layer and the only layer (embedding layer shape)

