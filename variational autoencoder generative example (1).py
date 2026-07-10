import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import tensorflow.keras.backend as K
import matplotlib.pyplot as plt

# Latent space dimension
latent_dim = 2 # We will compress input into 2D latent space

### Encoder q(z|x), Assuming q(z) = standard normal distribution
inputs = keras.Input(shape=(784,)) # 28x28 images flattened
x = layers.Dense(256, activation='relu')(inputs)
z_mean = layers.Dense(latent_dim)(x) # (m,2)
z_log_var = layers.Dense(latent_dim)(x) # (m,2)
'''
Here are compressed latent space, including z_mean and z_log_var. 
Because latent_dim is 2, we assume there are 2 latent gaussians. We have 2 z_mean, and 2 z_log_var
Instead of compressing into fixed numbers, here there are used as parameters in statistical distributions.
z_mean (Mean of the latent space distribution)
z_log_var (Log variance, controlling spread)
Instead of learning variance (σ²) directly, we learn its logarithm (log σ²). so that the implicit learnt σ² will always be positive.
Taking exp(0.5 * z_log_var) converts this back to the standard deviation (σ).
exp(0.5 * σ²) = exp(0.5*2*logσ)=σ
'''

### Sampling layer (Reparameterization trick)
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs # unpack input
        batch = tf.shape(z_mean)[0] # get batch size
        epsilon = tf.random.normal(shape=(batch, latent_dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
z = Sampling()([z_mean, z_log_var]) # (m,2)
'''
we sample a new z_mean from the encoded z_mean and z_log_var
Normally, sampling would break differentiability, preventing training via gradient descent.
What this function defines is Reparameterization Trick.
It Rearranges the sampling process to make it differentiable.
epsilon (Random noise sampled from a standard normal distribution N(0,1))
This introduces randomness in the latent space, ensuring that different outputs can be generated from the same inputs.

but why z follows a gaussian?
since epsilon follows N(0,1)
z = μ+σϵ thus follows N(μ,σ²)

Another quesiton: the fact that the sampled z is gaussian is mathmatically true (due to reparameterization trick), so why do we need to use KL divergence loss
to make sure it is close to N(0,1)?
Because when data is generated, we first sample from z~N(0,1),
But if during training, the encoder produces z|x~N(10,0.01), then the decoder only learns to reconstruct from latent points near 10.
So here we try to make sure the encoded z_mean and z_log_var is near the N(0,1), where we use to generate data.
'''

### Decoder P(x|z)
latent_inputs = keras.Input(shape=(latent_dim,))
x = layers.Dense(256, activation='relu')(latent_inputs)
outputs = layers.Dense(784, activation='sigmoid')(x)
'''
Here the latent_inputs is sampled from the previous step (z). it is of shape (m,latent_dim) = (m,2)
In the encoder, we convert 784 pixel values into 256 features then into 2 latent parameters
In the decoder, we convert back the 2 latent parameters into 256 features then back into 784 pixel values.
'''

### VAE Model
# Instantiate encoder and decoder models
encoder = keras.Model(inputs, [z_mean, z_log_var, z], name="encoder") # input image, output latent parameters and sampled z
decoder = keras.Model(latent_inputs, outputs, name="decoder") # input sampled z, output generate image, shape is (m,2)

# Custom VAE loss function
class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super(VAE, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        reconstructed = self.decoder(z)
        self.add_loss(self.kl_loss(z_mean, z_log_var))
        self.add_loss(self.reconstruction_loss(inputs, reconstructed))
        '''
        Reconstruction Loss (How well the input is reconstructed)
        KL Divergence Loss (How close the learned latent distribution is to a standard normal distribution)
        '''
        return reconstructed

    def kl_loss(self, z_mean, z_log_var):
        # Compute the KL divergence from a standard normal distribution.
        kl_loss = - 0.5 * K.sum(1 + z_log_var - K.square(z_mean) - K.exp(z_log_var), axis=-1)
        return K.mean(kl_loss)
        '''
        KL divergence is used to meausure the difference between two distributions
        KL divergence 
        
        '''
    

    def reconstruction_loss(self, y_true, y_pred):
        # Compute the reconstruction loss
        reconstruction_loss = keras.losses.binary_crossentropy(y_true, y_pred)
        reconstruction_loss *= 784  # scale up 784 times, since there are 784 pixels
        return K.mean(reconstruction_loss)

# Instantiate the VAE model
vae_model = VAE(encoder, decoder)

# Compile VAE with the custom loss function
vae_model.compile(optimizer=keras.optimizers.Adam())

# Load MNIST dataset
(x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape the images into vectors of size 784 (28x28)
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

# Train the model
vae_model.fit(x_train, x_train, epochs=10, batch_size=128, validation_data=(x_test, x_test))

### image generation

def generate_images(decoder, n_images=10):
    # Generate random points in the latent space (latent_dim = 2)
    latent_dim = 2
    random_latent_vectors = np.random.normal(size=(n_images, latent_dim))
    
    # Use the decoder to generate images from latent space
    generated_images = decoder.predict(random_latent_vectors) # (m, 784)
    
    # Plot the generated images
    plt.figure(figsize=(10, 2))
    for i in range(n_images):
        plt.subplot(2, 10, i + 1)
        plt.imshow(generated_images[i].reshape(28, 28), cmap="gray")
        plt.axis("off")
    plt.show()

# Load the trained VAE model from the previous code
# Use the decoder from the VAE model
decoder = vae_model.decoder

# Generate 10 new images using the decoder
generate_images(decoder, n_images=10)


### some considerations
# 1.
# we cannot optimize the log likelihood log(p(x, theta)) since p(x, theta) = integrate(p(x|z)p(z)), which requires enumaration of all z, this is intractible
# so we use the ELBO the approximate the optimization process.

# 2. 
# we assumes that latent variables are a compressed space following a Gaussian distribution. the Reparameterization Trick approximates the sampling step by introducing a random noise variable N(0,1) and transforming it.
# This assumption makes optimization easier but limits the expressiveness of the learned latent space.
# When we have p(z|x), we need to sample from it to get z_sampled, and reconstruct x using p(x|z_sampled). But due to random sampling, it leads to blurry reconstruction

# 3. 
# we need to train two networks, one is encoder, one is decoder

# 3. 
# Flow models remove the simple Gaussian assumption by applying a series of invertible transformations to map a simple base distribution (e.g., Gaussian) into a more complex latent space (same dim as input).
# In VAEs, the prior (z) is a simple Gaussian, forcing the latent space to be unimodal and limiting its ability to capture complex distributions.
# VAEs approximate the posterior using variational inference (which minimizes KL divergence, and thus maximize the ELBO, an approximation to the real loglikelihood).
# Flow models allow exact likelihood computation via the change of variables formula, reducing approximation errors.
# when we have p(z|x), we can directly invert it to get p(x|z), no need to sample, this gets us sharp reconstructions.
# we just need to train one invertible network, instead of 2.