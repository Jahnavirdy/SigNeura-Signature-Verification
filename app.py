import os
import cv2
import numpy as np
import tempfile
import base64
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")  # IMPORTANT for Flask (no GUI)
import matplotlib.pyplot as plt

from flask import Flask, request, render_template
from keras.models import load_model
from keras.saving import register_keras_serializable
from keras import config

# ---------------------------------
# Enable unsafe deserialization (Lambda layers)
# ---------------------------------
config.enable_unsafe_deserialization()

# ---------------------------------
# Custom Lambda function
# ---------------------------------
@register_keras_serializable()
def abs_diff(tensors):
    return tf.abs(tensors[0] - tensors[1])

# ---------------------------------
# Load Siamese Model
# ---------------------------------
model = load_model(
    "models/signature_siamese_model.keras",
    custom_objects={"abs_diff": abs_diff},
    compile=False
)

app = Flask(__name__)

# ---------------------------------
# Generate Synthetic Pen Pressure Map
# ---------------------------------
def generate_pressure_map(img):
    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX)
    dist = dist.astype(np.uint8)
    dist = cv2.GaussianBlur(dist, (21, 21), 0)
    return dist

# ---------------------------------
# Convert Pressure Map → Pressure Graph
# ---------------------------------
def pressure_graph(pm):
    pressure_curve = np.mean(pm, axis=0) / 255.0

    plt.figure(figsize=(5, 2))
    plt.plot(pressure_curve, linewidth=2)
    plt.ylim(0, 1)
    plt.xlabel("Stroke Progression")
    plt.ylabel("Pen Pressure")
    plt.title("Pen Pressure Graph")
    plt.grid(True)
    plt.tight_layout()

    graph_path = os.path.join(tempfile.gettempdir(), "pressure_graph.png")
    plt.savefig(graph_path)
    plt.close()

    return cv2.imread(graph_path)

# ---------------------------------
# Preprocess Image + Pressure
# ---------------------------------
def preprocess_with_pressure(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (100, 100))

    pm = generate_pressure_map(img)

    img_input = img.astype("float32") / 255.0
    pm_input = pm.astype("float32") / 255.0

    img_input = np.expand_dims(img_input, axis=(0, -1))
    pm_input = np.expand_dims(pm_input, axis=(0, -1))

    pm_graph = pressure_graph(pm)

    return img_input, pm_input, img, pm_graph

# ---------------------------------
# Convert Image → Base64
# ---------------------------------
def img_to_base64(img):
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")

# ---------------------------------
# Flask Route
# ---------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    score_value = None

    img1 = img2 = pm1 = pm2 = None

    if request.method == "POST":
        file1 = request.files.get("file1")
        file2 = request.files.get("file2")

        if not file1 or not file2:
            prediction = "⚠️ Please upload both signature images"
        else:
            temp_dir = tempfile.gettempdir()
            path1 = os.path.join(temp_dir, file1.filename)
            path2 = os.path.join(temp_dir, file2.filename)

            file1.save(path1)
            file2.save(path2)

            img1_in, pm1_in, img1_org, pm1_graph = preprocess_with_pressure(path1)
            img2_in, pm2_in, img2_org, pm2_graph = preprocess_with_pressure(path2)

            score = model.predict(
                [img1_in, pm1_in, img2_in, pm2_in]
            )[0][0]

            score_value = round(float(score), 4)

            threshold = 0.55
            prediction = "✅ Genuine Signature" if score > threshold else "❌ Forged Signature"

            img1 = img_to_base64(img1_org)
            img2 = img_to_base64(img2_org)
            pm1 = img_to_base64(pm1_graph)
            pm2 = img_to_base64(pm2_graph)

    return render_template(
        "index.html",
        prediction=prediction,
        score=score_value,
        img1=img1,
        img2=img2,
        pm1=pm1,
        pm2=pm2
    )

# ---------------------------------
# Run App
# ---------------------------------
if __name__ == "__main__":
    app.run(debug=True)
