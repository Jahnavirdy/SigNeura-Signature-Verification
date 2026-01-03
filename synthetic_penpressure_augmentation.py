import os
import cv2
import numpy as np

# -----------------------------
# Input and output dataset paths
# -----------------------------
INPUT_DATASET = r"datasets"
OUTPUT_DATASET = r"augmented_pressure_datasets"

os.makedirs(OUTPUT_DATASET, exist_ok=True)

# -----------------------------
# Generate synthetic pressure map
# -----------------------------
def generate_pressure_map(img):
    # Invert and threshold to detect strokes
    _, binary = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)
    # Distance transform to simulate pressure intensity
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    return dist

# -----------------------------
# Apply synthetic pressure to image
# -----------------------------
def apply_pressure(img, pressure_map):
    img = img.astype(np.float32) / 255.0
    alpha = np.random.uniform(0.6, 1.4)  # Random pressure intensity
    pressured = img * (1 + alpha * pressure_map)
    pressured = np.clip(pressured, 0, 1.0)
    return (pressured * 255).astype(np.uint8)

# -----------------------------
# Apply small stroke variation
# -----------------------------
def stroke_variation(img):
    k = np.random.choice([1, 2, 3])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(img, kernel) if np.random.rand() > 0.5 else cv2.erode(img, kernel)

# -----------------------------
# Loop through each person and image
# -----------------------------
for person in os.listdir(INPUT_DATASET):
    person_path = os.path.join(INPUT_DATASET, person)
    if not os.path.isdir(person_path):
        continue

    out_person = os.path.join(OUTPUT_DATASET, person)
    os.makedirs(out_person, exist_ok=True)

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # Save original image as-is
        cv2.imwrite(os.path.join(out_person, img_name), img)

        base, ext = os.path.splitext(img_name)

        # -----------------------------
        # Generate augmented images
        # -----------------------------
        for i in range(4):
            pm = generate_pressure_map(img)       # Pressure map
            pimg = apply_pressure(img, pm)        # Apply pressure
            pimg = stroke_variation(pimg)         # Stroke variation

            # Save augmented image
            cv2.imwrite(
                os.path.join(out_person, f"{base}_pressure{i+1}_img{ext}"),
                pimg
            )

            # Save corresponding pressure map
            pm_uint8 = (pm * 255).astype(np.uint8)   # Convert to 0-255
            cv2.imwrite(
                os.path.join(out_person, f"{base}_pressure{i+1}_pm{ext}"),
                pm_uint8
            )

print("✅ Final pressure augmentation with maps completed")
