import os
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.saving import register_keras_serializable
from sklearn.model_selection import train_test_split
from dataset_pairs import create_signature_pairs
import numpy as np

# -----------------------------
# Custom Lambda function for abs_diff
# -----------------------------
@register_keras_serializable()
def abs_diff(tensors):
    return tf.abs(tensors[0] - tensors[1])

# -----------------------------
# Load dataset (dual input: image + pressure map)
# -----------------------------
# create_signature_pairs should now return:
# (X1_img, X1_pm, X2_img, X2_pm), y
(X1_img, X1_pm, X2_img, X2_pm), y = create_signature_pairs("augmented_pressure_datasets")

# Split dataset into training and test sets
X1_img_tr, X1_img_te, X1_pm_tr, X1_pm_te, \
X2_img_tr, X2_img_te, X2_pm_tr, X2_pm_te, \
y_tr, y_te = train_test_split(
    X1_img, X1_pm, X2_img, X2_pm, y, test_size=0.2, random_state=42
)

# -----------------------------
# Define dual-input base network
# -----------------------------
def base_network(img_shape, pm_shape):
    # Image stream
    img_input = Input(img_shape)
    x1 = layers.Conv2D(32, 3, activation="relu", padding="same")(img_input)
    x1 = layers.MaxPooling2D()(x1)
    x1 = layers.Conv2D(64, 3, activation="relu", padding="same")(x1)
    x1 = layers.MaxPooling2D()(x1)
    x1 = layers.Flatten()(x1)

    # Pressure stream
    pm_input = Input(pm_shape)
    x2 = layers.Conv2D(16, 3, activation="relu", padding="same")(pm_input)
    x2 = layers.MaxPooling2D()(x2)
    x2 = layers.Conv2D(32, 3, activation="relu", padding="same")(x2)
    x2 = layers.MaxPooling2D()(x2)
    x2 = layers.Flatten()(x2)

    # Merge both streams
    merged = layers.Concatenate()([x1, x2])
    merged = layers.Dense(128, activation="relu")(merged)

    return Model([img_input, pm_input], merged)

# -----------------------------
# Build Siamese Network
# -----------------------------
img_shape = X1_img_tr.shape[1:]  # (100, 100, 1)
pm_shape  = X1_pm_tr.shape[1:]   # (100, 100, 1)

base = base_network(img_shape, pm_shape)

# Inputs for branch 1
img1 = Input(img_shape)
pm1  = Input(pm_shape)

# Inputs for branch 2
img2 = Input(img_shape)
pm2  = Input(pm_shape)

# Forward pass
f1 = base([img1, pm1])
f2 = base([img2, pm2])

# Distance and output
dist = layers.Lambda(abs_diff)([f1, f2])
out = layers.Dense(1, activation="sigmoid")(dist)

model = Model([img1, pm1, img2, pm2], out)
model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=[tf.keras.metrics.BinaryAccuracy()]
)

# -----------------------------
# Train the network
# -----------------------------
os.makedirs("models", exist_ok=True)
path = "models/signature_siamese_model.keras"

model.fit(
    [X1_img_tr, X1_pm_tr, X2_img_tr, X2_pm_tr],
    y_tr,
    validation_data=([X1_img_te, X1_pm_te, X2_img_te, X2_pm_te], y_te),
    epochs=30,
    batch_size=16,
    callbacks=[
        EarlyStopping(patience=5, restore_best_weights=True),
        ModelCheckpoint(path, save_best_only=True)
    ]
)

# -----------------------------
# Save final model
# -----------------------------
model.save(path)
print("✅ Model trained & saved with image + pressure map input")
