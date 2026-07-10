'''
Difference between Autoencoder (AE) and Variational Autoencoder (VAE)

Feature: Latent Representation
Autoencoder: A fixed point (deterministic)
Variational Autoencoder: Parameters of a probability distribution (stochastic)

Feature: Reconstruction
Autoencoder: Outputs the same input
Variational Autoencoder: Samples from a distribution to reconstruct

Feature: Generative Ability
Autoencoder: Poor at generating new data
Variational Autoencoder: Good at generating new data

Feature: Application
Autoencoder: Denoising, compression
Variational Autoencoder: Image generation, anomaly detection

Training phase:
x → z → x_hat
Loss = crossentropy(x, x_hat)

Generation phase:
User specifies latent vector z, then:
z → x_hat

'''
### autoencoder example in image denoising
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.models import Model
import numpy as np
import matplotlib.pyplot as plt

# Define autoencoder
input_layer = Input(shape=(784,)) # input is 28 * 28 = 784 pixel image
encoded = Dense(32, activation='relu')(input_layer) # latent space has 32 features.
decoded = Dense(784, activation='sigmoid')(encoded) # decode it back into 784 pixels

autoencoder = Model(input_layer, decoded)
autoencoder.compile(optimizer='adam', loss='mse')

# Train on MNIST dataset
(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 784) / 255.0 # normalize pixel intensity with [0,1]
x_test = x_test.reshape(-1, 784) / 255.0

# Add Gaussian noise to images
noise_factor = 0.5  # Adjust this to control the noise level
x_train_noisy = x_train + noise_factor * np.random.normal(0,1, size=x_train.shape)
x_test_noisy = x_test + noise_factor * np.random.normal(0,1, size=x_test.shape)

# Clip values to be within [0, 1] to avoid out-of-range.
x_train_noisy = np.clip(x_train_noisy, 0, 1)
x_test_noisy = np.clip(x_test_noisy, 0, 1)

# Train the denoising autoencoder
autoencoder.fit(x_train_noisy, x_train, # input is noised image itself, and output is denoised original version
                epochs=50, batch_size=256, 
                validation_data=(x_test_noisy, x_test))

# Denoise some test images
decoded_imgs = autoencoder.predict(x_test_noisy)

n = 10  # Number of images to display
plt.figure(figsize=(10, 5))

for i in range(n):
    # Original
    plt.subplot(3, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.axis('off')
    
    # Noisy
    plt.subplot(3, n, i + 1 + n)
    plt.imshow(x_test_noisy[i].reshape(28, 28), cmap='gray')
    plt.axis('off')
    
    # Denoised
    plt.subplot(3, n, i + 1 + 2 * n)
    plt.imshow(decoded_imgs[i].reshape(28, 28), cmap='gray')
    plt.axis('off')

plt.show()

# use auto encoder to compress image
# build encoder (for compression)
encoder = Model(input_layer, encoded)

# build decoder (for decompression)
encoded_input = Input(shape=(32,))
decoder_layer = autoencoder.layers[-1]
decoder = Model(encoded_input, decoder_layer(encoded_input))

compressed = encoder.predict(x_test)
print("Original shape:", x_test.shape) # (m, 784)
print("Compressed shape:", compressed.shape) # (m, 32)

# decompression
reconstructed = decoder.predict(compressed)

import matplotlib.pyplot as plt

n = 5
plt.figure(figsize=(10, 4))

for i in range(n):
    # Original
    plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
    plt.title("Original")
    plt.axis('off')

    # Reconstructed (after compression)
    plt.subplot(2, n, i + 1 + n)
    plt.imshow(reconstructed[i].reshape(28, 28), cmap='gray')
    plt.title("Reconstructed")
    plt.axis('off')

plt.show()
