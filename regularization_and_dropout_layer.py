import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load dataset
data = load_breast_cancer()
X, y = data.data, data.target

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#  Overfitting model
model_overfit = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(X.shape[1],)),
    layers.Dense(128, activation='relu'),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model_overfit.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_overfit = model_overfit.fit(
    X_train, y_train,
    epochs=50,
    validation_data=(X_test, y_test),
    verbose=1
)

# you can see training loss increase, while validation loss decrease

# Regularized model
model_regularized = keras.Sequential([
    layers.Dense(128, activation='relu',
                 kernel_regularizer=regularizers.l2(1e-3),
                 input_shape=(X.shape[1],)),
    layers.Dropout(0.5),

    layers.Dense(128, activation='relu',
                 kernel_regularizer=regularizers.l2(1e-3)),
    layers.Dropout(0.5),

    layers.Dense(128, activation='relu',
                 kernel_regularizer=regularizers.l2(1e-3)),
    layers.Dropout(0.5),

    layers.Dense(1, activation='sigmoid')
])

model_regularized.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_regularized = model_regularized.fit(
    X_train, y_train,
    epochs=50,
    validation_data=(X_test, y_test),
    verbose=1
)

# both training loss and validition loss decrease

# plot loss curves

plt.figure()

# Overfitting model
plt.plot(history_overfit.history['loss'], label='Train Loss (Overfit)')
plt.plot(history_overfit.history['val_loss'], label='Val Loss (Overfit)')

# Regularized model
plt.plot(history_regularized.history['loss'], linestyle='--', label='Train Loss (Reg)')
plt.plot(history_regularized.history['val_loss'], linestyle='--', label='Val Loss (Reg)')

plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()

plt.show()