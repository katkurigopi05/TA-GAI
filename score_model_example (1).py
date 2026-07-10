import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

tf.random.set_seed(0)
np.random.seed(0)

# generate toy data: mixture of 2 Gaussians
# one centered at (-2,0)
# the other centered at (2,0)

def sample_data(n):
    n1 = n // 2
    n2 = n - n1

    x1 = np.random.randn(n1, 2) * 0.5 + np.array([-2.0, 0.0])
    x2 = np.random.randn(n2, 2) * 0.5 + np.array([ 2.0, 0.0])

    x = np.vstack([x1, x2]).astype(np.float32)
    np.random.shuffle(x)
    return x

data = sample_data(5000)

dataset = (
    tf.data.Dataset.from_tensor_slices(data)
    .shuffle(5000)
    .batch(128)
)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(data[:, 0], data[:, 1], s=5)
plt.title("Real data")
plt.axis("equal")
plt.show()

# 2. Very small score network
# input: x (2 d)
# output: score vector (2 d)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2,)),
    tf.keras.layers.Dense(64, activation="tanh"),
    tf.keras.layers.Dense(64, activation="tanh"),
    tf.keras.layers.Dense(2)  # score output
])

optimizer = tf.keras.optimizers.Adam(0.001)

# 3. compute score matching loss
# L = E[ div s(x) + 0.5 * ||s(x)||^2 ]
# No denoising is used here.

@tf.function
def score_matching_loss(model, x):
    """
    Implements the score matching objective:

        E_x [ 1/2 ||s(x)||^2 + trace(∂s(x)/∂x) ]
        where:
        s(x) = model(x) ≈ ∇ log p(x)
    """
    #  Compute score s(x)
    with tf.GradientTape(persistent=True) as tape2:
        tape2.watch(x)

        with tf.GradientTape() as tape1:
            tape1.watch(x)
            # s(x): predicted score vector
            # shape (m,2)=(batch,dimension)
            s = model(x)
            
        # Compute Jacobian J = ∂s/∂x
        # shape: (m,2,2)=(batch, dimension, dimension)
        J = tape1.batch_jacobian(s, x)

    # Compute trace(J) = sum_i ∂s_i / ∂x_i
    trace = tf.reduce_sum(tf.linalg.diag_part(J), axis=1)

    # Compute ||s(x)||^2
    sq_norm = tf.reduce_sum(tf.square(s), axis=1)
    
    # Combine terms 1/2 ||s(x)||^2 + div s(x)
    # -------------------------------------------------
    loss = tf.reduce_mean(0.5 * sq_norm + trace)

    return loss

# 4. Training 
@tf.function
def train_step(x):
    with tf.GradientTape() as tape:
        loss = score_matching_loss(model, x)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss

epochs = 100

for epoch in range(epochs):
    losses = []
    for batch in dataset:
        loss = train_step(batch)
        losses.append(loss.numpy())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}, loss = {np.mean(losses)}")

# 5. Generate samples with Langevin dynamics
# x <- x + step_size * score(x) + sqrt(2*step_size)*noise

def langevin_sample(model, n_samples=1000, n_steps=200, step_size=0.05):
    x = tf.random.normal((n_samples, 2))

    for _ in range(n_steps):
        noise = tf.random.normal(tf.shape(x))
        score = model(x)
        x = x + step_size * score + tf.sqrt(2.0 * step_size) * noise

    return x.numpy()

generated = langevin_sample(model)

# 6. show generated samples

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(data[:, 0], data[:, 1], s=5)
plt.title("Real data")
plt.axis("equal")

plt.subplot(1, 2, 2)
plt.scatter(generated[:, 0], generated[:, 1], s=5)
plt.title("Generated samples")
plt.axis("equal")

plt.tight_layout()
plt.show()