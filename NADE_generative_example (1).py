import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import Model
tf.random.set_seed(42)
np.random.seed(42)

# load MNIST dataset
(x_train, _), (_, _) = tf.keras.datasets.mnist.load_data()

# shrink images to 3x3 to make training faster
x_train = tf.image.resize(tf.convert_to_tensor(x_train[..., None], dtype=tf.float32), (3, 3)).numpy()

# binarize images (values 0 or 1)
x_train = (x_train > 0).astype(np.float32) # as long as image has a gray scale value, we make it 1, and 0 otherwise
x_train = x_train.reshape(-1, 9)  # flatten to 9 pixels per image

class NADE(Model):
    def __init__(self, input_dim, hidden_dim):
        super(NADE, self).__init__()
        self.input_dim = input_dim # should be 9, since a 3x3 image
        self.hidden_dim = hidden_dim # free to define

        self.W = self.add_weight(shape=(input_dim, hidden_dim), initializer="random_normal", trainable=True) # remember the parameter sharing, we only need one weight matrix
        self.b = self.add_weight(shape=(hidden_dim,), initializer="zeros", trainable=True)
        self.V = self.add_weight(shape=(hidden_dim, input_dim), initializer="random_normal", trainable=True)
        self.c = self.add_weight(shape=(input_dim,), initializer="zeros", trainable=True)

    def call(self, x):
        batch_size = tf.shape(x)[0]
        probs = [] # initialized the predicted prob list for each pixel.
        
        x_reconstructed = tf.zeros((batch_size, self.input_dim)) #initialize an empty tensor to gradually build the orderred prediction

        for i in range(self.input_dim):
            h = tf.sigmoid(tf.linalg.matmul(x_reconstructed, self.W) + self.b)  # compute hidden activations, (batch_size, hidden_dim)
            
            # note that because b is initialized to zero, and x_reconstructed also initialized to 0,
            # future steps (>i) will not affect the current step when we go from left to right.
            # matmul(h, self.V) will be (batch_size,input_dim), then we slice the ith column, that what we need to calcuate ith pixel prob
            p_i = tf.sigmoid(tf.linalg.matmul(h, self.V)[:, i] + self.c[i])[:,np.newaxis] # (batch_size,), add a new axis so that p_i is (batch_size,1), getting ready for the concatenation in the next step
            probs.append(p_i)

            # x[:, :i] is the already finished pixels (<i), (batch_size, i-1)
            # p_i is the current pixcel, (batch_size,1)
            # x[:, i + 1:] is the future pixel, (batch_size, input_dim - i -1)
            # note that here x is the training dataset, during generation, we don't have x, so we just use trained parameters to hand build the output following the same procedure.
            x_reconstructed = tf.concat([x[:, :i], p_i, x[:, i + 1:]], axis=1)

        return tf.stack(probs, axis=1) # (batch_size, input_dim), every step's predicted prob of 1

# model hyperparameters
input_dim = 9  # 3x3 images flattened
hidden_dim = 50 

# train NADE model
nade = NADE(input_dim, hidden_dim)
nade.compile(optimizer=Adam(learning_rate=0.001), loss="binary_crossentropy")
nade.fit(x_train, x_train, epochs=10, batch_size=64)

# generate digits
def generate_digit(model, temperature=0.7):
    input_dim = model.input_dim
    x_gen = tf.zeros((1, input_dim), dtype=tf.float32)  # initialize output

    for i in range(input_dim):
        h = tf.sigmoid(tf.linalg.matmul(x_gen, model.W) + model.b)  # hidden layer activation
        logit = tf.linalg.matmul(h, model.V)[:, i] + model.c[i]  # logit for pixel i
        
        # Apply temperature scaling
        # before sigmoid(x), rescale the x so that we can get a more confident prediction
        # sigmoid(x/T), T is the temperature, 
        # when T < 1, distribution becomes sharper
        # but we need to keep it within 1 so that it is still a legit prob, that is why we need to clip into range (0,1,0.9)
        p_i = tf.sigmoid(logit / temperature)
        p_i = tf.clip_by_value(p_i, 0.1, 0.9)

        # sample a pixel (1 if random < p_i, else 0)
        sampled_pixel = tf.cast(tf.random.uniform((), dtype=tf.float32) < p_i, tf.float32)

        # update ith pixcel
        x_gen = tf.concat([x_gen[:, :i], tf.reshape(sampled_pixel, (1, 1)), x_gen[:, i + 1:]], axis=1)

    return x_gen.numpy().reshape(3, 3)  # Convert back to NumPy for plotting

# Example of generating images
plt.figure(figsize=(3, 3))
for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(generate_digit(nade, temperature=0.7), cmap="gray")
    plt.axis("off")
plt.show()