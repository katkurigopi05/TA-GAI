import tensorflow as tf

"""# situation 1. Emb = d_model"""
# set up a transformer layer. There are two heads, and each head has a dimension of 4 (key_dim)
# so embedding length is 2*4 = 8 
layer = tf.keras.layers.MultiHeadAttention(num_heads = 2, key_dim = 4, use_bias=False)

# now create Q,V,K
# suppose seq = 3, and input dimension = 8
# given input dimension = 8, we know that when divided into 2 heads, each head will have a dimension of 4.
x = tf.keras.Input(shape=[3, 8]) 
KandV = x
Q = x

# calculate the output tensor, passing in the K/V tensor and Q tensor
output = layer(KandV, Q) # (m, 3, 8), the output is also 8 units since 2heads * 4keys per head

weight_names = ['query', 'keys',  'values', 'proj']
for name, out in zip(weight_names,layer.get_weights()):
    print(name, out.shape)

# these are the linear transform matrix shown in page 13, it is just that 
# here the weight matrix (Emb, Emb) is divided into
# (Emb, heads, Emb/heads) to create different heads
# the projection weight is used to concatenate heads and feed through a linear block
'''
query (8, 2, 4)
This is the weight matrix that transforms the input into the query tensor Q.
Dimensions:
8: Input embedding dimension (d_model). The input x has a dimension of 8 per token.
2: Number of heads (num_heads). The attention is split into 2 parallel heads.
4: Dimension per head (key_dim). Each head processes a subspace of size 4.
'''

"""# situation 1. Emb != d_model"""

# now d_model = 2*4 = 8
layer = tf.keras.layers.MultiHeadAttention(num_heads = 2, key_dim = 4, use_bias=False)

# Emb is 5, different from d_model
x = tf.keras.Input(shape=[3, 5]) 
KandV = x
Q = x

# check the weight
output = layer(KandV, Q)
weight_names = ['query', 'keys',  'values', 'proj']
for name, out in zip(weight_names,layer.get_weights()):
    print(name, out.shape)


# you can see that the MHA weight will first convert Q,K,V into dimension 8 (2*4),
# then in the last linear transform layer, the dimension is converted back to 5, which is the Emb.
