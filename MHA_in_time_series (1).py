import pandas as pd
import os
import tensorflow as tf
  
"""# load data"""
names = ['year', 'month', 'day', 'dec_year', 'price' , 
         'abnormalreturn', 'obs_num', 'extra']
df = pd.read_csv(
    r"C:\all\Desktop\Course Slides\TextMining\2023spring\14 transformer network\ts.csv",
    sep=';',header=None,names=names,
    na_values=['-1'], index_col=False)

"""# train test divide"""
df['price'] = df['price'].astype(float)
df_train = df[df['year']<2000]
df_test = df[df['year']>=2000]

price_train = df_train['price'].tolist()
price_test = df_test['price'].tolist()

print(f"Training set has {len(df_train)} observations.")
print(f"Test set has {len(df_test)} observations.")


"""# reformat the train and test to sequences"""
# assuming we use 10 prices to predict the next price
import numpy as np

def to_sequences(seq_size, obs):
    x = []
    y = []

    for i in range(len(obs)-seq_size):
        window = obs[i:(i+seq_size)]
        after_window = obs[i+seq_size]
        window = [[x] for x in window]
        x.append(window)
        y.append(after_window)
        
    return np.array(x),np.array(y)
    
    
SEQUENCE_SIZE = 10
x_train,y_train = to_sequences(SEQUENCE_SIZE,price_train)
x_test,y_test = to_sequences(SEQUENCE_SIZE,price_test)

print(f"Shape of x_train: {x_train.shape}")
print(f"Shape of y_train: {y_train.shape}")

"""# model building"""
def transformer_encoder(inputs, key_dim, num_heads, filter_size, kernel_size, dropout=0):

    # normalize inputs across each sample
    x = tf.keras.layers.LayerNormalization()(inputs) # output shape = (m, 10, 1)
    
    # MHA
    x = tf.keras.layers.MultiHeadAttention(
        key_dim=key_dim, num_heads=num_heads, dropout=dropout
    )(x, x)
    x = tf.keras.layers.Dropout(dropout)(x) # output shape = (m, 10, 1)
    
    # adding residual network connections
    res = x + inputs # output shape = (m, 10, 1)

    # linear
    x = tf.keras.layers.LayerNormalization()(res)
    # in conv1d, kernel size is the size of sliding windows, filter size is the number of windows you have.
    # same padding ensures that the output is of the same dimension by padding zeros.
    x = tf.keras.layers.Conv1D(filters=filter_size, kernel_size=kernel_size, activation="relu",padding = 'same')(x) # output shape = (m, 10, filter_size)
    x = tf.keras.layers.Dropout(dropout)(x) # output shape = (m, 10, filter_size)
    x = tf.keras.layers.Conv1D(filters=1, kernel_size=1)(x) # output shape = (m, 10, 1)
    
    return x + res # there is a residual network connection in the linear transformation as well, output shape = (m, 10, 1)

def build_model(
    input_shape,
    key_dim,
    num_heads,
    linear_dim,
    filter_size,
    kernel_size,
    num_transformer_blocks # we can feed the output of one transformer encoder to another one
):
    inputs = tf.keras.Input(shape=input_shape)
    x = inputs
    for _ in range(num_transformer_blocks):
        x = transformer_encoder(x, key_dim, num_heads, filter_size, kernel_size, dropout=0.3) # output shape = (m, 10, 1)
    
    x = tf.keras.layers.Flatten()(x) # output shape = (m, 10)
    outputs = tf.keras.layers.Dense(1)(x) # output shape = (m, 1)
    return tf.keras.Model(inputs, outputs)

"""# model training"""
model = build_model(
    input_shape=(10,1),
    key_dim=256,
    num_heads=4,
    linear_dim=4,
    filter_size=2,
    kernel_size=2,
    num_transformer_blocks=2
)
model.compile(
    loss="mean_squared_error",
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4)
)
model.summary()

model.fit(
    x_train,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=64
) # this will be very slow. Please try at home.

model.evaluate(x_test, y_test, verbose=1)








