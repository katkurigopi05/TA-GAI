# We initialize an embedding layer using tf Embedding to do a sentiment prediction
# here the embedding layer parameters are not explicitly trained. 
# they are direclty used in sentiment prediction

from keras.layers import Embedding, Input, Flatten, Dense
from keras.models import Model
from keras.utils import pad_sequences
from tensorflow.keras.preprocessing.text import one_hot
import numpy as np

# orinigal docs
docs = ['Well done!',
		'Good work',
		'Great effort',
		'nice work',
		'Excellent!',
		'Weak',
		'Poor effort!',
		'not good',
		'poor work',
		'Could have done better.']

labels = np.array([1,1,1,1,1,0,0,0,0,0]).reshape((10,1))
vocab_size = 20
input_length = 4
output_dim = 10
encoded_docs = [one_hot(d, vocab_size) for d in docs]

padded_docs = pad_sequences(encoded_docs, maxlen=input_length, padding='post')
print(padded_docs)
print(padded_docs.shape)

def model(input_length, input_dim, output_dim):
    
    '''
    input tensor: (m, 4, 20) matrix
    output tensor: (m, 4, 10) array
    '''
    X=Input(shape=(input_length,)) # (m, input_length)
    y=Embedding(input_dim=input_dim, # input_dim = vocab size
                output_dim=output_dim, # output_dim = embedding length
                input_shape=(input_length,))(X) # (m,input_length,output_dim)
    y = Flatten()(y) # (m, input_length * output_dim)
    y = Dense(1,activation = "sigmoid")(y) # feed to dense layer for prediction (m,1)
    
    model=Model(inputs=X,outputs=y)
    return model

model = model(input_length,vocab_size,output_dim)
model.compile()
model.predict(padded_docs).shape
model.compile(loss="binary_crossentropy", metrics = ['accuracy'])
model.summary()
model.fit(padded_docs, labels, epochs=200)

# the embedding layer parameters
print(model.weights[0])
# the dense layer parameters
print()
print(model.weights[1])

out_of_sample = ['good effort!',
                  'poor work']
encoded = [one_hot(d, vocab_size) for d in out_of_sample]
# this encoding follows the same encoding used before
padded = pad_sequences(encoded, maxlen=input_length, padding='post')
model.predict(padded)



