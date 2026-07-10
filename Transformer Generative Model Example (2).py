import tensorflow as tf
import numpy as np

# Toy dataset: a simple text string
text = "hello world"
vocab = sorted(set(text))  # Unique characters: [' ', 'd', 'e', 'h', 'l', 'o', 'r', 'w']
vocab_size = len(vocab)    # 8 characters

# Create character-to-index and index-to-character mappings
char2idx = {char: idx for idx, char in enumerate(vocab)}
idx2char = np.array(vocab)

# Convert text to integer sequence
text_as_int = np.array([char2idx[c] for c in text])  # array([3, 2, 4, 4, 5, 0, 7, 5, 6, 4, 1])

# Create training sequences (input and target shifted by 1)
seq_length = 4
examples_per_epoch = len(text) - seq_length
dataset = []
for i in range(examples_per_epoch):
    input_seq = text_as_int[i:i + seq_length]     
    target_seq = text_as_int[i + 1:i + seq_length + 1]  
    dataset.append((input_seq, target_seq))

# Convert dataset to NumPy arrays for manual batching (replacing tf.data.Dataset)
inputs = np.array([x[0] for x in dataset])
targets = np.array([x[1] for x in dataset])

class TransformerDecoder(tf.keras.Model):
    def __init__(self, vocab_size, d_model, num_heads, ff_units, max_seq_len=1000, dropoutrate=0.1):
        super(TransformerDecoder, self).__init__()
        self.d_model = d_model
        self.embedding = tf.keras.layers.Embedding(vocab_size, d_model) # each one in the vocab is replaced with a learnable vector
        self.pos_embedding = tf.keras.layers.Embedding(max_seq_len, d_model) # each position is replaced with a learnable vector as well, learnable positional embedding
        self.mha = tf.keras.layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_units, activation='relu'),  # Feed-forward network
            tf.keras.layers.Dense(d_model)
        ])
        self.layernorm1 = tf.keras.layers.LayerNormalization()
        self.layernorm2 = tf.keras.layers.LayerNormalization()
        self.dropout1 = tf.keras.layers.Dropout(dropoutrate)
        self.dropout2 = tf.keras.layers.Dropout(dropoutrate)
        self.final_layer = tf.keras.layers.Dense(vocab_size, activation = "softmax")

    def call(self, x, training):
        seq_len = tf.shape(x)[1]
        
        # Embedding
        x = self.embedding(x)  # (batch_size, seq_len, d_model)

        # Add learnable positional embedding
        positions = tf.range(seq_len, dtype=tf.int32)[tf.newaxis, :]  # (1, seq_len)
        pos_embedding = self.pos_embedding(positions)  # (1, seq_len, d_model)
        x += pos_embedding

        # Multi-head attention (self-attention)
        attn_output = self.mha(x, x, x, use_causal_mask=True)  # look-ahead mask, preventing attention to future steps
        attn_output *= tf.math.sqrt(tf.cast(self.d_model, tf.float32)) # scale, make sure we have large gradient after the softmax.
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)  # Add & Norm

        # Feed-forward network
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)  # Add & Norm

        # Final output layer
        return self.final_layer(out2)  # (batch_size, seq_len, vocab_size)

# Model hyperparameters
d_model = 64    # Embedding dimension
num_heads = 4  # Number of attention heads
ff_units = 32        # Feed-forward network dimension

# Instantiate the model
model = TransformerDecoder(vocab_size=vocab_size, d_model=d_model, num_heads=num_heads, ff_units=ff_units)

# Loss and optimizer
loss_object = tf.keras.losses.SparseCategoricalCrossentropy()
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

# Compile the model
model.compile(optimizer=optimizer, loss=loss_object)

# Training step
@tf.function # mark this function to be part of the computational graph
def train_step(inputs, targets):
    with tf.GradientTape() as tape:
        predictions = model(inputs, training=True) # if training = True, dropout will take effect, if training = false, dropout will not take effect
        loss = loss_object(targets, predictions)
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss

# Train the model with manual batching
epochs = 32
batch_size = 4
for epoch in range(epochs):
    total_loss = 0
    num_batches = 0
    for i in range(0, len(inputs), batch_size):
        batch_inputs = inputs[i:i + batch_size]
        batch_targets = targets[i:i + batch_size]
        loss = train_step(batch_inputs, batch_targets)
        total_loss += loss
        num_batches += 1
    if epoch % 10 == 0:
        print(f'Epoch {epoch + 1}, Loss: {total_loss.numpy() / num_batches}')

def generate_text(model, start_string, num_generate=10):
    # Convert start string to integer sequence
    ipt = [char2idx[c] for c in start_string]
    ipt = tf.expand_dims(ipt, 0)  # Shape: (1, seq_len), adding a dummy batch dimension 1

    # Store generated text
    generated_text = []

    # Generate characters one-by-one
    for _ in range(num_generate):
        predictions = model(ipt, training=False)  # (1, seq_len, vocab_size), probabilities
        predictions = predictions[:, -1, :]  # (1, vocab_size), the last step is the prediction

        # sampling based on the predicted prob distribution over the vocab        
        probabilities = predictions.numpy()[0]
        predicted_id = np.random.choice(len(probabilities), p=probabilities)
       
        # Append the predicted character
        generated_text.append(idx2char[predicted_id])
        
        # Update the input sequence with the predicted character
        ipt = tf.concat([ipt[:, 1:], tf.expand_dims([predicted_id], 0)], axis=1)

    return start_string + ''.join(generated_text)

# Generate text starting with "hell"
start_string = "hell"
generated = generate_text(model, start_string, num_generate=10)
print(f"Generated text: {generated}")