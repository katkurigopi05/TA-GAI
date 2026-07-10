from tensorflow.keras.preprocessing.text import one_hot
from keras.utils import pad_sequences
from keras import Sequential
from keras.layers import Embedding, Input
from keras.models import Model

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

def build_model(vocab_size, max_length, embedding_length):
    '''
    input: dimensions of the embedding
    output: computation graph containing a single embeding layer
    '''
    
    inputs = Input(shape = (max_length,)) # (m,max_length), (None, max_length)
    emb = Embedding(input_dim = vocab_size, output_dim = embedding_length, input_length = max_length)
    outputs = emb(inputs) # (m,max_length, embedding_length)
    
    return Model(inputs = inputs, outputs = outputs)

m = build_model(50, 4, 8)
m.compile()
m.summary()
    
    











