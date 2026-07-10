import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

def sample_mixture(n=10000):
    mean1 = [-2, 0]
    mean2 = [2, 0]
    cov = [[0.5, 0], [0, 0.5]]

    choice = np.random.rand(n) > 0.5
    samples = np.zeros((n, 2))
    samples[choice] = np.random.multivariate_normal(mean1, cov, np.sum(choice))
    samples[~choice] = np.random.multivariate_normal(mean2, cov, np.sum(~choice))
    return samples.astype("float32")

# build generator going from hidden feature z (assume 2 latent features, doesn't have to be 2) to x (the two coordinates)
class Generator(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.net = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(2)
        ])

    def call(self, z):
        return self.net(z)

# build discriminator tell the real vs sampled given x
class Discriminator(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.net = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid")
        ])

    def call(self, x):
        return self.net(x)

def train_gan(generator, discriminator, data, epochs=2000, batch_size=128):
    g_optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
    d_optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

    n = len(data) # sample n real and n sampled data points for each epoch
    for epoch in range(epochs):
        # train discriminator a bit more each epoch
        for _ in range(2):
            idx = np.random.randint(0, n, batch_size) # sample n real samples
            x_real = data[idx]
            z = tf.random.normal((batch_size, 2)) # sample 2 latent features

            with tf.GradientTape() as tape:
                x_fake = generator(z, training=True)
                d_real = discriminator(x_real, training=True) # D(real data)
                d_fake = discriminator(x_fake, training=True) # D(generator(z))=D(fake data)

                d_loss_real = -tf.reduce_mean(tf.math.log(d_real + 1e-8)) # 1e-8 to avoid log(0)
                d_loss_fake = -tf.reduce_mean(tf.math.log(1 - d_fake + 1e-8)) 
                # we add negative before because tf will reduce the loss during the training, which 
                # is equivalent to maximize tf.reduce_mean(tf.math.log(d_real + 1e-8))+tf.reduce_mean(tf.math.log(1 - d_fake + 1e-8))
                d_loss = d_loss_real + d_loss_fake

            d_grads = tape.gradient(d_loss, discriminator.trainable_variables) # here we only update discriminator parameters
            d_optimizer.apply_gradients(zip(d_grads, discriminator.trainable_variables))

        # generator update
        z = tf.random.normal((batch_size, 2)) # assume 2 latent features
        with tf.GradientTape() as tape:
            x_fake = generator(z, training=True)
            d_fake = discriminator(x_fake, training=True)
            g_loss = -tf.reduce_mean(tf.math.log(d_fake + 1e-8))
            # here instead of tf.reduce_mean(tf.math.log(1 - d_fake + 1e-8)) (which is theoratically correct, on the slides)
            # we use g_loss = -tf.reduce_mean(tf.math.log(d_fake + 1e-8))
            # because if the discriminator is good at early stage, d_fake, or D(G(z)), will be very close to 0
            # then log(1 - d_fake + 1e-8) will be very close to 0 -> gradient will vanish to 0.
            # so for the same goal of increase d_fake, we use tf to minimize -tf.reduce_mean(tf.math.log(d_fake + 1e-8))
            
        g_grads = tape.gradient(g_loss, generator.trainable_variables) # here we only update generator parameters
        g_optimizer.apply_gradients(zip(g_grads, generator.trainable_variables))

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, D loss: {d_loss}, G loss: {g_loss}")

np.random.seed(0)
tf.random.set_seed(0)
data = sample_mixture(5000)
generator = Generator()
discriminator = Discriminator()
train_gan(generator, discriminator, data, epochs=2000, batch_size=128)


# try the generation
z = tf.random.normal((2000, 2))
samples = generator(z, training=False).numpy()

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.title("Real Data")
plt.scatter(data[:, 0], data[:, 1], s=5)

plt.subplot(1, 2, 2)
plt.title("Generated Data")
plt.scatter(samples[:, 0], samples[:, 1], s=5)

plt.tight_layout()
plt.show()