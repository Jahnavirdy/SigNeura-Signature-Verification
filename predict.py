import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.saving import register_keras_serializable

# -----------------------------
# Custom Lambda function for Siamese model
# -----------------------------
@register_keras_serializable()
def abs_diff(tensors):
    """Return the absolute difference between two tensors."""
    return tf.abs(tensors[0] - tensors[1])

# -----------------------------
# Load trained Siamese model
# -----------------------------
MODEL_PATH = "models/signature_siamese_model.keras"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = load_model(MODEL_PATH, custom_objects={"abs_diff": abs_diff}, compile=False)

# -----------------------------
# Generate synthetic pressure map
# -----------------------------
def generate_pressure_map(img):
    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    return dist

# -----------------------------
# Preprocess image + pressure map
# -----------------------------
def preprocess_with_pressure(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image at {image_path}")

    img = cv2.resize(img, (100, 100))
    pm = generate_pressure_map(img)

    img = img.astype("float32") / 255.0
    pm = pm.astype("float32")

    img = np.expand_dims(img, axis=(0, -1))
    pm  = np.expand_dims(pm, axis=(0, -1))
    
    return img, pm

# -----------------------------
# Predict similarity between two signatures
# -----------------------------
def predict_signature(img_path1, img_path2, threshold=0.8):
    img1, pm1 = preprocess_with_pressure(img_path1)
    img2, pm2 = preprocess_with_pressure(img_path2)

    score = model.predict([img1, pm1, img2, pm2])[0][0]
    result = "✅ Genuine" if score > threshold else "❌ Forged"

    print(f"Comparing:\n  {os.path.basename(img_path1)}\n  {os.path.basename(img_path2)}")
    print(f"Score: {score:.4f}")
    print(f"Result: {result}\n")
    
    return score, result

# -----------------------------
# Main execution
# -----------------------------
if __name__ == "__main__":
    folder = r"D:\keerthana-code\SigNeura\augmented_pressure_datasets\person1"

    # List all PNG files
    images = [f for f in os.listdir(folder) if f.endswith(".png")]
    if len(images) < 2:
        raise ValueError("Need at least two images in the folder to compare.")

    # Example: pick first two images (customize as needed)
    img_path1 = os.path.join(folder, images[0])
    img_path2 = os.path.join(folder, images[1])

    try:
        predict_signature(img_path1, img_path2)
    except Exception as e:
        print(f"Error: {e}")
