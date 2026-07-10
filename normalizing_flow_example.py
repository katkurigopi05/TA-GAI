import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# a two gaussian dist for testing normalizing flow
def sample_mixture(n=10000):
    # 2 Gaussian distrbitions
    mean1 = [-2, 0]
    mean2 = [2, 0]
    cov = [[0.5, 0], [0, 0.5]] # two independent gausssian with covarance =0
                                # one centered at (-2,0). The other centered at (2,0)
    
    # randomly pick which Gaussian to generate sample
    choice = np.random.rand(n) > 0.5
    
    samples = np.zeros((n, 2))
    samples[choice] = np.random.multivariate_normal(mean1, cov, np.sum(choice))
    samples[~choice] = np.random.multivariate_normal(mean2, cov, np.sum(~choice))
    
    return samples.astype("float32")

# 2. a simple Coupling Layer

class CouplingLayer(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()
        self.net = tf.keras.Sequential([
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1)
        ])
    
    def call(self, x, reverse=False):
        x1, x2 = x[:, :1], x[:, 1:] # equal partition, first feature unchanged
                                    # second feature add a neural net output
                                    # two features in total
        m = self.net(x1)
        
        if not reverse: # forward mapping z->x
            y1 = x1
            y2 = x2 + m
        else: # inverse mapping, z->x
            y1 = x1
            y2 = x2 - m
        
        return tf.concat([y1, y2], axis=1)

#  3. define NICE model 

class SwapLayer(tf.keras.layers.Layer):
    def call(self, x, reverse=False):
        return tf.concat([x[:, 1:], x[:, :1]], axis=1)
    
class NICE(tf.keras.Model):
    def __init__(self):
        super().__init__()
        self.layers_list = [CouplingLayer(), SwapLayer(), 
                            CouplingLayer(), SwapLayer(), 
                            CouplingLayer(), SwapLayer(), 
                            CouplingLayer(),SwapLayer(),CouplingLayer(),SwapLayer(),CouplingLayer(),SwapLayer(),CouplingLayer()] 
        
        # If the number of transformation is not enough, it is difficult to convert a basic gaussian into two gaussians.
        # try the following:
        # self.layers_list = [CouplingLayer(), SwapLayer(), CouplingLayer()] 
        
        # swap layer trick, if we set x1 = z1 at all coupling layer, then the z1 will never change
        # so we need to swap x1 and x2 sometimes, for example, x1=x2, and x2=x1, which is also a inversiable operation,
        # and the log(det) =0, think about this
        # [y1,y2]=[[0,1],[1,0]][x1,x2]. So the determinant of [[0,1],[1,0]] is -1, log|det|=0, does not affect sum(log|det|)
        self.scale = tf.Variable(tf.zeros(2)) # initialize scaling factor to 0, trainable
    
    def call(self, x, reverse=False):
        z = x
        
        if not reverse:
            for layer in self.layers_list:
                z = layer(z)
            z = z * tf.exp(self.scale) # making sure the actual scale factor is not negative
        else:
            z = z / tf.exp(self.scale)
            for layer in reversed(self.layers_list):
                z = layer(z, reverse=True)
        
        return z
    
    def log_prob(self, x): # note here in the normalizing flow model, we can directly compute log likelihood, then we can directly optimize it
        z = self.call(x, reverse=False)
        
        log_pz = -0.5 * tf.reduce_sum(z**2 + np.log(2*np.pi), axis=1) # pz is assumed to be N(0,1), this is log(N(z;0,1))
        log_det = tf.reduce_sum(self.scale) # note that log(exp(self.scale)) = self.scale, so we simply add them together.
        
        return log_pz + log_det # add up two part of the log likelihood.

# 4. Training
def train(model, data, epochs=500):
    optimizer = tf.keras.optimizers.Adam(1e-3)
    
    for epoch in range(epochs):
        with tf.GradientTape() as tape:
            loss = -tf.reduce_mean(model.log_prob(data))
        
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {loss}")

# 5. Run everything
data = sample_mixture(5000)
model = NICE()
train(model, data)


# 6. generate samples
z = tf.random.normal([2000, 2])
samples = model(z, reverse=True).numpy()


# 7. Plot
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.title("Real Data")
plt.scatter(data[:,0], data[:,1], s=5)

plt.subplot(1,2,2)
plt.title("Generated Data")
plt.scatter(samples[:,0], samples[:,1], s=5)

plt.show()