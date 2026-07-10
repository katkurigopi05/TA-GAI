from keras.models import Sequential
from keras.layers import Embedding
import numpy as np

model = Sequential() # a empty computational graph
model.add(Embedding(input_dim = 10, # vocabulary size
                    output_dim = 4, # embedding length
                    input_shape = (3,))) # (10,4)
# input_dim -> vocabulary size, the total number of unique words in input_data cannot exceed 10.
# but can be smaller than 10
model.compile()
model.summary()

input_data = np.array([
                       [1,2,3],
                       [4,5,6]
                       ]) # (m, input_length) = (2,3)

pred = model.predict(input_data)
print("input shape: ",input_data.shape) # (2,3) = (num docs, length of each doc)
print("embedded docs ",pred)
print("embedded docs shape: ",pred.shape) # (2,3,4) = (num docs, length of each doc, embedding length)
print("model parameters/embedding vectors ", model.get_weights()[0]) # this is the innitialized weights. It transforms 10-dim vocabulary space into a 4-dim embedding space
print("shape of embedding matrix: ",model.get_weights()[0].shape) # (10,4) = (num_vocab,embedding_length)
# the embedding matrix parameters are randomized



