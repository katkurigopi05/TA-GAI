from tensorflow import math, reshape, shape, transpose, cast, float32
from tensorflow.linalg import matmul
from tensorflow.keras.layers import Dense, Layer
from keras.backend import softmax
import tensorflow as tf

'''
In this implementation:
    step 0: input sequence of shape (batch_size, seq_length) is converted to the (batch_size, seq_length, d_model) using position/word embedding 
    step 1: duplicate the step 0 output into Q, K, V and of shape (batch_size, seq_length, d_model)
    step 2: project Q, K, V using a dense layer with unit = d_k or d_v to generate 
            projected Q, K, V of shape (batch_size, seq_length, d_k), or (batch_size, seq_length, d_v)
    step 3: split into heads, so that depth_k * heads = d_k, and depth_v * heads = d_v, depth_k and depth_v are the dimension per head 
            after spliting, Q and K has shape (batch_size, head, seq_length, depth_k), where depth_k * heads = d_k
            and V has shape (batch_size, head, seq_length, depth_v) where where depth_v * heads = d_v
            tranpose K to get K.T of shape (batch_size, head, depth_k, seq_length) in order to make the last two dimensions to be (depth_k, seq_length)
            calcualte Q @ K.T, and normalize using softmax to get shape (batch_size, head, seq_length, seq_length)
    step 4: after applying a padding mask, further multiply with V to get shape (batch_size, head, seq_length, depth_v)
    step 5: concatenate each heads to get (batch_size, seq_length, depth_v*heads) = (batch_size, seq_length, d_v)
    step 6. project the concatenation to get (batch_size, seq_length, d_model)
    step 7. repeating the encoder n times to get the final encoder output of shape (batch_size, seq_length, d_model)
    step 8. using positional+word embedding to convert the targer sequence input from shape (batch_size, seq_length) to (batch_size, seq_length, d_model)
    step 9. apply the 1st MHA for the embedded target sequence with a lookahead mask to get output shape (batch_size, seq_length, d_model)
    step 10. encoder output of shape (batch_size, seq_length, d_model) is used as K anv V, while the output of the 1st MHA in the decoder used as Q
            these K, V, odand Q go through a 2nd MHA in the decer with a padding mask to get a (batch_size, seq_length, d_model). Note the decoder also repeat itself for n times.
    
Note the the original paper (attention is all you need section 3.2.2) has a different (more complex) approach.
'''

"""### Section 1: Multihead Attention"""
# Implementing the Scaled-Dot Product Attention
class DotProductAttention(Layer):
    def __init__(self, **kwargs):
        super(DotProductAttention, self).__init__(**kwargs)
 
    def call(self, queries, keys, values, depth, mask=None):

        scores = matmul(queries, keys, transpose_b=True) / math.sqrt(cast(depth, float32)) # transpose_b = True means to transpose the keys
 
        # Apply mask to the attention scores
        if mask is not None:
            scores += -1e9 * mask
 
        # Computing the weights by a softmax operation
        weights = softmax(scores, axis = -1)
 
        # Computing the attention by a weighted sum of the value vectors
        return matmul(weights, values)
 
# Implementing the Multi-Head Attention
class MultiHeadAttention(Layer):
    def __init__(self, h, d_k, d_v, d_model, **kwargs):
        super(MultiHeadAttention, self).__init__(**kwargs)
        self.attention = DotProductAttention()  # Scaled dot product attention
        self.heads = h  # Number of attention heads to use
        self.d_k = d_k  # projected dimension for Q and K before spliting into heads
        self.d_v = d_v  # projected dimension for V before spliting into heads
        self.d_model = d_model  # the embeded input shape is (batch_size, seq_length, d_model), will be projected into d_k or d_v using the following dense layers
        self.W_q = Dense(d_k)  # used to project input seq of shape (batch_size, seq_length, d_model) into Q of shape (batch_size, seq_length, d_k)
        self.W_k = Dense(d_k)  # used to project input seq of shape (batch_size, seq_length, d_model) into K of shape (batch_size, seq_length, d_k)
        self.W_v = Dense(d_v)  # used to project input seq of shape (batch_size, seq_length, d_model) into V of shape (batch_size, seq_length, d_v)
        self.W_o = Dense(d_model)  # Learned projection matrix for the multi-head output
 
    def reshape_tensor(self, x, heads, flag):
        '''
        shape of x is (batch_size, seq_length, d_k), where d_k = heads * depth_k 
        if flag is true, conver this x into a shape (batch_size, heads, seq_length, depth_k)
        if flag is false, reverse the conversion.
        '''
        if flag:
            # Tensor shape after reshaping and transposing: (batch_size, heads, seq_length, depth_k)
            x = reshape(x, shape=(shape(x)[0], shape(x)[1], heads, -1))
            x = transpose(x, perm=(0, 2, 1, 3))
        else:
            # Reverting the reshaping and transposing operations: (batch_size, seq_length, d_v)
            # this reverting only applies to V
            x = transpose(x, perm=(0, 2, 1, 3))
            x = reshape(x, shape=(shape(x)[0], shape(x)[1], self.d_v))
        return x
 
    def call(self, queries, keys, values, mask=None):
    
        # Rearrange the queries to be able to compute all heads in parallel
        q_reshaped = self.reshape_tensor(self.W_q(queries), self.heads, True)
        # Resulting tensor shape: (batch_size, heads, input_seq_length, depth_k)
 
        # Rearrange the keys to be able to compute all heads in parallel
        k_reshaped = self.reshape_tensor(self.W_k(keys), self.heads, True)
        # Resulting tensor shape: (batch_size, heads, input_seq_length, depth_k)
 
        # Rearrange the values to be able to compute all heads in parallel
        v_reshaped = self.reshape_tensor(self.W_v(values), self.heads, True)
        # Resulting tensor shape: (batch_size, heads, input_seq_length, depth_v)
 
        # Compute the multi-head attention output using the reshaped queries, keys and values
        o_reshaped = self.attention(q_reshaped, k_reshaped, v_reshaped, self.d_k//self.heads, mask)
        # Resulting tensor shape: (batch_size, heads, input_seq_length, depth_v)
 
        # Rearrange back the output into concatenated form
        o_concat = self.reshape_tensor(o_reshaped, self.heads, False)
        # Resulting tensor shape: (batch_size, input_seq_length, d_v)
 
        # Apply one final linear projection to the output to generate the multi-head attention
        output = self.W_o(o_concat)
        # Resulting tensor shape: (batch_size, input_seq_length, d_model)
        
        return output
    
# test the MHA
from numpy import random
input_seq_length = 5  # Maximum length of the input sequence
h = 8  # Number of self-attention heads
d_k = 64  # Dimensionality of the linearly projected queries and keys
d_v = 64  # Dimensionality of the linearly projected values
d_model = 512  # Dimensionality of the model sub-layers' outputs
batch_size = 64  # Batch size from the training process

queries = random.random((batch_size, input_seq_length, d_k))
keys = random.random((batch_size, input_seq_length, d_k))
values = random.random((batch_size, input_seq_length, d_v))

multihead_attention = MultiHeadAttention(h, d_k, d_v, d_model)
print(multihead_attention(queries, keys, values))

"""### Section 2: PositionalEmbedding + wordEmbedding"""
# this layer is the same as the positional encoding in the original paper
import tensorflow as tf
from tensorflow.keras.layers import Embedding, Layer
import numpy as np

class PositionEmbeddingFixedWeights(Layer):
    def __init__(self, sequence_length, vocab_size, output_dim, **kwargs): # output_dim will be the d_model
        super(PositionEmbeddingFixedWeights, self).__init__(**kwargs)
        
        # part 1: word embedding, this is usual word embedding layer
        # input is shape (batch_size, input_seq_length), with input_dim = vocab_size
        # input is first converted into (batch_size, input_seq_length, vocab_size) using one-hot encoding.
        # and then converted to output of shape (batch_size, input_seq_length, output_dim)
        # using a weight of shape (vocab_size, output_dim)
        # this word embedding is made trainable
        self.word_embedding_layer = Embedding(
            input_dim=vocab_size, output_dim=output_dim, input_length=sequence_length
        ) 
        
        # part 2: positional embedding
        # we will borrow the Embedding layer for positional embedding.
        # input is shape (input_seq_length), there is no batch size dimension because the input is the same across all sample -> [0,1,2,3,...], see the call method 
        # input is first converted into (input_seq_length, input_seq_length) using one-hot encoding
        # and then converted into output of shape (input_seq_length, output_dim), which is the same across all samples
        # using a weight of shape (input_seq_length, output_dim)
        # this (input_seq_length, output_dim) weight matrix is pre-caculated using get_position_encoding function defined below
        # and this layer is made un-trainable
        position_embedding_matrix = self.get_position_encoding(seq_len = sequence_length, d = output_dim)# positional embedding length should equal the word embedding dim, since they need to be added together                                        
        self.position_embedding_layer = Embedding(
            input_dim=sequence_length, output_dim=output_dim,
            weights=[position_embedding_matrix],
            trainable=False
        )
             
    def get_position_encoding(self, seq_len, d, n=10000):
        '''
        see here for full detail
        https://machinelearningmastery.com/a-gentle-introduction-to-positional-encoding-in-transformer-models-part-1/
        '''
        P = np.zeros((seq_len, d))
        for k in range(seq_len):
            for i in np.arange(int(d/2)):
                denominator = np.power(n, 2*i/d)
                P[k, 2*i] = np.sin(k/denominator)
                P[k, 2*i+1] = np.cos(k/denominator)
        return P

    def call(self, inputs):        
        position_indices = tf.range(tf.shape(inputs)[-1]) # get a 1-d tensor of [0,1,..sequence_length]
        embedded_words = self.word_embedding_layer(inputs) # output is (batch_size, input_seq_length, output_dim)
        embedded_indices = self.position_embedding_layer(position_indices) # output is (input_seq_length, output_dim), the same across the batch
        return embedded_indices[tf.newaxis,:,:]+embedded_words # when (input_seq_length, output_dim) is added to (batch_size, input_seq_length, output_dim)
                                                # broadcasting will occur to give all samples in batch the same positional embedding
                                                # so adding an extra axis to embedded_indices to make sure it is broadcastable.

# test positonal + word embedding
m = tf.keras.Sequential()
player = PositionEmbeddingFixedWeights(sequence_length = 3, vocab_size=10, output_dim=20)
m.add(player)
x = np.array([[3,1,2],[4,1,6]])
m.predict(x).shape # expected shape is (2,3,20) 

"""### Section 3: Encoder"""
from tensorflow.keras.layers import LayerNormalization, Layer, Dense, ReLU, Dropout


# Implementing the Add & Norm Layer
# there are two skip connections in the encoder
class AddNormalization(Layer):
    def __init__(self, **kwargs):
        super(AddNormalization, self).__init__(**kwargs)
        self.layer_norm = LayerNormalization()  # Layer normalization layer
        # layer norm is to normalize across features for each sample

    def call(self, x, skip_x):
        # add up the output from the feedforward and the input to the feedforward. The skip connection
        add = x + skip_x

        # Apply layer normalization to the sum
        return self.layer_norm(add) # shape (batch_size, input_seq_length, d_model), for each sample in batch_size, normalize on the (input_seq_length, d_model) plane

# Implementing the Feed-Forward Layer
class FeedForward(Layer):
    def __init__(self, d_ff, d_model, **kwargs):
        super(FeedForward, self).__init__(**kwargs)
        self.fully_connected1 = Dense(d_ff, activation = "relu")  # First fully connected layer
        self.fully_connected2 = Dense(d_model)  # Second fully connected layer

    def call(self, x):
        # The input is passed into the two fully-connected layers, with a ReLU in between
        x_fc1 = self.fully_connected1(x)

        return self.fully_connected2(x_fc1)

# Implementing the Encoder Layer
class EncoderLayer(Layer):
    def __init__(self, h, d_k, d_v, d_model, d_ff, rate, **kwargs):
        super(EncoderLayer, self).__init__(**kwargs)
        self.multihead_attention = MultiHeadAttention(h, d_k, d_v, d_model)
        self.dropout1 = Dropout(rate)
        self.add_norm1 = AddNormalization() # the skip connection around the MHA layer
        self.feed_forward = FeedForward(d_ff, d_model)
        self.dropout2 = Dropout(rate)
        self.add_norm2 = AddNormalization() # the skip connection around the feedforward layer

    def call(self, x, padding_mask, training):
        '''
        In addition to the input data, the call() method can also receive a padding mask. 
        the padding mask is necessary to suppress the zero padding in the input sequence from being processed along with the actual input value
        The same class method can receive a training flag which, when set to True, will only apply the Dropout layers during training.
        So that no values are dropped out when predicting
        '''
        # Multi-head attention layer
        multihead_output = self.multihead_attention(x, x, x, padding_mask)
        # Expected output shape = (batch_size, sequence_length, d_model)

        # Add in a dropout layer
        multihead_output = self.dropout1(multihead_output, training=training)

        # Followed by an Add & Norm layer
        addnorm_output = self.add_norm1(x, multihead_output)
        # Expected output shape = (batch_size, sequence_length, d_model)

        # Followed by a fully connected layer
        feedforward_output = self.feed_forward(addnorm_output)
        # Expected output shape = (batch_size, sequence_length, d_model)

        # Add in another dropout layer
        feedforward_output = self.dropout2(feedforward_output, training=training)

        # Followed by another Add & Norm layer
        return self.add_norm2(addnorm_output, feedforward_output)

# Implementing the Encoder
# this is the complete encoder, including the embedding layers
class Encoder(Layer):
    def __init__(self, vocab_size, sequence_length, h, d_k, d_v, d_model, d_ff, n, rate, **kwargs): # n is the number of encoders connected together
        super(Encoder, self).__init__(**kwargs)
        self.pos_encoding = PositionEmbeddingFixedWeights(sequence_length = sequence_length, vocab_size = vocab_size, output_dim = d_model)
        self.dropout = Dropout(rate)
        self.encoder_layer = [EncoderLayer(h, d_k, d_v, d_model, d_ff, rate) for _ in range(n)]

    def call(self, input_sentence, padding_mask, training):
        # Generate the positional encoding
        pos_encoding_output = self.pos_encoding(input_sentence)
        # Expected output shape = (batch_size, sequence_length, d_model)

        # Add in a dropout layer
        x = self.dropout(pos_encoding_output, training=training)

        # Pass on the positional encoded values to each encoder layer
        for i, layer in enumerate(self.encoder_layer):
            x = layer(x, padding_mask, training)

        return x

# test encoder
h = 8  # Number of self-attention heads
d_k = 64  # Dimensionality of the linearly projected queries and keys
d_v = 64  # Dimensionality of the linearly projected values
d_ff = 2048  # Dimensionality of the inner fully connected layer
d_model = 512  # Dimensionality of the model sub-layers' outputs
n = 6  # Number of layers in the encoder stack

encoder_vocab_size = 20 # Vocabulary size for the encoder
input_seq_length = 5  # Maximum length of the input sequence
input_seq = random.random((batch_size, input_seq_length))

batch_size = 64  # Batch size from the training process
dropout_rate = 0.1  # Frequency of dropping the input units in the dropout layers

encoder = Encoder(encoder_vocab_size, input_seq_length, h, d_k, d_v, d_model, d_ff, n, dropout_rate)
print(encoder(input_seq, None, True).shape) # expect a shape of (batch_size, input_seq_length, d_model)

"""Section 4: ### decoder"""
from tensorflow.keras.layers import Layer, Dropout
from encoder import AddNormalization, FeedForward
 
'''
On the decoder side, the queries, keys, and values that are fed into the first multi-head attention block also represent the 
same input sequence. However, this time around, it is the target sequence that is 
embedded and augmented with positional information before being supplied to the decoder. 
On the other hand, the second multi-head attention block receives the encoder output in the form of keys and values 
and the normalized output of the first decoder attention block as the queries. 
In both cases, the dimensionality of the queries and keys remains equal to d_k
, whereas the dimensionality of the values remains equal to d_v
'''

# Implementing the Decoder Layer
class DecoderLayer(Layer):
    def __init__(self, h, d_k, d_v, d_model, d_ff, rate, **kwargs):
        super(DecoderLayer, self).__init__(**kwargs)
        # note here that the parameters in the encoder are not shared in the decoder
        # these layers are redefined and reinitialized here
        self.multihead_attention1 = MultiHeadAttention(h, d_k, d_v, d_model)
        self.dropout1 = Dropout(rate)
        self.add_norm1 = AddNormalization()
        self.multihead_attention2 = MultiHeadAttention(h, d_k, d_v, d_model)
        self.dropout2 = Dropout(rate)
        self.add_norm2 = AddNormalization()
        self.feed_forward = FeedForward(d_ff, d_model)
        self.dropout3 = Dropout(rate)
        self.add_norm3 = AddNormalization()

    def call(self, x, encoder_output, lookahead_mask, padding_mask, training):
        # Multi-head attention layer
        # x of shape (batch_size, sequence_length, d_model)
        multihead_output1 = self.multihead_attention1(x, x, x, lookahead_mask) 
        # the first self-attention MHA in the decoder is masked using a lookahead_mask
        # Expected output shape = (batch_size, sequence_length, d_model)

        # Add in a dropout layer
        multihead_output1 = self.dropout1(multihead_output1, training=training)

        # Followed by an Add & Norm layer
        addnorm_output1 = self.add_norm1(x, multihead_output1)
        # Expected output shape = (batch_size, sequence_length, d_model)

        # Followed by another multi-head attention layer
        multihead_output2 = self.multihead_attention2(addnorm_output1, encoder_output, encoder_output, padding_mask) 
        # decoder 1st MHA provide query, encoder MHA provides key and value
        # padding_mask is applied
                                                                                    
        # Add in another dropout layer
        multihead_output2 = self.dropout2(multihead_output2, training=training)

        # Followed by another Add & Norm layer
        addnorm_output2 = self.add_norm1(addnorm_output1, multihead_output2)

        # Followed by a fully connected layer
        feedforward_output = self.feed_forward(addnorm_output2)
        # Expected output shape = (batch_size, sequence_length, d_model)

        # Add in another dropout layer
        feedforward_output = self.dropout3(feedforward_output, training=training)

        # Followed by another Add & Norm layer
        return self.add_norm3(addnorm_output2, feedforward_output)

# Implementing the Decoder
# adding the positional and word embedding
class Decoder(Layer):
    def __init__(self, vocab_size, sequence_length, h, d_k, d_v, d_model, d_ff, n, rate, **kwargs):
        # decoder vocab size may be different from the encoder vocab size
        super(Decoder, self).__init__(**kwargs)
        self.pos_encoding = PositionEmbeddingFixedWeights(sequence_length, vocab_size, d_model)
        self.dropout = Dropout(rate)
        self.decoder_layer = [DecoderLayer(h, d_k, d_v, d_model, d_ff, rate) for _ in range(n)]

    def call(self, output_target, encoder_output, lookahead_mask, padding_mask, training):
        # the output_target is the input to the decoder of shape (batch_size, sequence_length)
        # Generate the positional encoding
        pos_encoding_output = self.pos_encoding(output_target)
        # Expected output shape = (batch_size, sequence_length, d_model)

        # Add in a dropout layer
        x = self.dropout(pos_encoding_output, training=training)

        # Pass on the positional encoded values to each encoder layer
        for i, layer in enumerate(self.decoder_layer):
            x = layer(x, encoder_output, lookahead_mask, padding_mask, training)

        return x
    
# test decoder
h = 8  # Number of self-attention heads
d_k = 64  # Dimensionality of the linearly projected queries and keys
d_v = 64  # Dimensionality of the linearly projected values
d_ff = 2048  # Dimensionality of the inner fully connected layer
d_model = 512  # Dimensionality of the model sub-layers' outputs
n = 6  # Number of layers in the encoder stack

batch_size = 64  # Batch size from the training process
dropout_rate = 0.1  # Frequency of dropping the input units in the dropout layers
decoder_vocab_size = 20 # Vocabulary size for the decoder
input_seq_length = 5  # Maximum length of the input sequence
input_seq = random.random((batch_size, input_seq_length)) # simulated target sequence
encoder_output = random.random((batch_size, input_seq_length, d_model)) # simulated passed in encoder output for K and V

decoder = Decoder(decoder_vocab_size, input_seq_length, h, d_k, d_v, d_model, d_ff, n, dropout_rate)
print(decoder(input_seq, encoder_output, None, True).shape) # expect (batch_size, seq_length, d_model) 

"""Section 5: ### masking"""
'''
A look-ahead mask is required to prevent the decoder from attending to succeeding words, 
such that the prediction for a particular word can only depend on known outputs for the words that come before it
'''

# test padding mask
'''
the input sequences fed into the encoder and decoder will first be zero-padded up to a specific sequence length. 
The importance of having a padding mask is to make sure that these zero values are not processed 
along with the actual input values by both the encoder and decoder. 
'''
from tensorflow import math, cast, float32
def padding_mask(input):
    # Create mask which marks the zero padding values in the input by a 1
    mask = math.equal(input, 0)
    mask = cast(mask, float32)
 
    return mask

from numpy import array
input = array([1, 2, 3, 4, 0, 0, 0])
print(padding_mask(input))

# test lookahead mask
from tensorflow import linalg, ones
def lookahead_mask(shape):
    # Mask out future entries by marking them with a 1.0
    mask = 1 - linalg.band_part(ones((shape, shape)), -1, 0)
 
    return mask

print(lookahead_mask(5))

# construct the entire transformer

class TransformerModel(tf.keras.Model):
    def __init__(self, encoder_vocab_size, decoder_vocab_size, seq_length, h, d_k, d_v, d_model, d_ff_inner, n, rate, **kwargs):
        
        super(TransformerModel, self).__init__(**kwargs)
 
        # Set up the encoder
        self.encoder = Encoder(encoder_vocab_size, seq_length, h, d_k, d_v, d_model, d_ff_inner, n, rate)
 
        # Set up the decoder
        self.decoder = Decoder(decoder_vocab_size, seq_length, h, d_k, d_v, d_model, d_ff_inner, n, rate)
 
        # Define the final dense layer
        self.model_last_layer = Dense(decoder_vocab_size, activation = "softmax")
 
    def padding_mask(self, input):
        # Create mask which marks the zero padding values in the input by a 1.0
        mask = math.equal(input, 0)
        mask = cast(mask, float32)
 
        # The shape of the mask should be broadcastable to the shape
        # of the attention weights that it will be masking later on
        # see detailed explanation in the call method
        return mask[:, tf.newaxis, tf.newaxis, :]
 
    def lookahead_mask(self, shape):
        # Mask out future entries by marking them with a 1.0
        mask = 1 - linalg.band_part(ones((shape, shape)), -1, 0)
        
        # mask is of shape (sequence_length, sequence_length)
        # need to make into (newaxis, newaxis, sequence_length, sequence_length)
        # so that it can be broadcastable to shape (batch_size, heads, sequence_length, sequence_length) in masking Q @ K.T
        return mask[tf.newaxis, tf.newaxis, :, :]
 
    def call(self, encoder_input, decoder_input, training):
 
        # Create padding mask to mask the encoder inputs and the encoder outputs in the decoder
        # encoder_input is of shape (batch_size, sequence_length)
        # when pass this shape into padding_mask function, it will create a mask of shape (batch_size, sequence_length)
        # however, in the multihead attention calculation, this mask will be applied to Q @ K.T, 
        # which is of shape (batch_size, heads, sequence_length, sequence_length)
        # so that in the padding_mask definition, we need to create additional axis for it to be broadcastable-> (batch_size, newaxis, newaxis,sequence_length)
        encoder_padding_mask = self.padding_mask(encoder_input) 
        # shape of mask -> (batch_size, newaxis, newaxis,sequence_length)
        # broadcastable along the two new axis
 
        # Create and combine padding and look-ahead masks to be fed into the decoder
        decoder_padding_mask = self.padding_mask(decoder_input) # mask shape: (batch_size, newaxis, newaxis,sequence_length)
        decoder_lookahead_mask = self.lookahead_mask(decoder_input.shape[1]) # mask shape:  (newaxis, newaxis, sequence_length, sequence_length)
        decoder_total_mask = tf.math.maximum(decoder_padding_mask, decoder_lookahead_mask)
 
        # Feed the input into the encoder
        # the encoder calculation only needs the encoder_mask
        encoder_output = self.encoder(encoder_input, encoder_padding_mask, training)
 
        # Feed the encoder output into the decoder
        # in the 1st MHA of the decoder, we need a total_mask, which is the union of lookahead mask and padding mask
        # because for the decoder input, we need to (1) mask padded zeros, and (2) mask future attention at the same time
        # in the 2nd MHA of the decoder, we only need to mask the padding postions of the encoder output again
        # although during the encoder calculation, the Q @ K.T is masked before multiplying V, but after the later calculation in the encoder
        # these padding positions will again receive non-zero value, so we need to mask out these positions again before feeding into the decoder
        decoder_output = self.decoder(decoder_input, encoder_output, decoder_total_mask, encoder_padding_mask, training)
 
        # Pass the decoder output through a final dense layer
        model_output = self.model_last_layer(decoder_output)
 
        return model_output

# test out the complete Transformer
h = 8  # Number of self-attention heads
d_k = 64  # Dimensionality of the linearly projected queries and keys
d_v = 64  # Dimensionality of the linearly projected values
d_ff = 2048  # Dimensionality of the inner fully connected layer
d_model = 512  # Dimensionality of the model sub-layers' outputs
n = 6  # Number of layers in the encoder stack
dropout_rate = 0.1

enc_vocab_size = 20 # Vocabulary size for the encoder
dec_vocab_size = 20 # Vocabulary size for the decoder
enc_seq_length = 5  # Maximum length of the input sequence
dec_seq_length = 5  # Maximum length of the target sequence

batch_size = 64
training_model = TransformerModel(enc_vocab_size, dec_vocab_size, dec_seq_length, h, d_k, d_v, d_model, d_ff, n, dropout_rate)
encoder_input = random.random((batch_size, enc_seq_length))
decoder_input = random.random((batch_size, enc_seq_length))
out = training_model(encoder_input, decoder_input, True)
out.shape # expected shape (batch_size, seq_length, vocab_length) = [64, 5, 20]

# test out the mask combination and broadcasting
def padding_mask(input):
    # Create mask which marks the zero padding values in the input by a 1
    mask = math.equal(input, 0)
    mask = cast(mask, float32)
    return mask[:, tf.newaxis, tf.newaxis, :]

# test lookahead mask
def lookahead_mask(shape):
    # Mask out future entries by marking them with a 1.0
    mask = 1 - linalg.band_part(ones((shape, shape)), -1, 0)
    return mask[tf.newaxis, tf.newaxis, :, :]

inputs = random.random((64, 20))
pm = padding_mask(inputs) # shape=(64, 1, 1, 20)
lm = lookahead_mask(20) # shape=(1, 1, 20, 20)
total = tf.math.maximum(pm,lm) # shape=(64, 1, 20, 20)
