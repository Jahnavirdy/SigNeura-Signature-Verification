import os
import cv2
import numpy as np
from sklearn.utils import shuffle

# -----------------------------
# Load image + pressure map
# -----------------------------
def preprocess_pair(img_path, pm_path, size=(100, 100)):
    # Load and normalize signature image
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, size)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=-1)

    # Load and normalize pressure map
    pm = cv2.imread(pm_path, cv2.IMREAD_GRAYSCALE)
    pm = cv2.resize(pm, size)
    pm = pm.astype("float32") / 255.0
    pm = np.expand_dims(pm, axis=-1)

    return img, pm

# -----------------------------
# Create pairs for Siamese network
# -----------------------------
def create_signature_pairs(data_dir):
    X1_img, X1_pm, X2_img, X2_pm, y = [], [], [], [], []

    persons = sorted(os.listdir(data_dir))
    person_genuine = {}

    for person in persons:
        p_path = os.path.join(data_dir, person)
        if not os.path.isdir(p_path):
            continue

        # Collect all images and pressure maps
        files = os.listdir(p_path)
        genuine_files = sorted([f for f in files if "genuine" in f.lower() and "_img" in f.lower()])
        forged_files  = sorted([f for f in files if "forged" in f.lower() and "_img" in f.lower()])

        # Corresponding pressure maps
        genuine_pm = [f.replace("_img", "_pm") for f in genuine_files]
        forged_pm  = [f.replace("_img", "_pm") for f in forged_files]

        person_genuine[person] = list(zip(genuine_files, genuine_pm))

        # -----------------------------
        # Genuine–Genuine (positive)
        # -----------------------------
        for i in range(len(genuine_files)):
            for j in range(i + 1, len(genuine_files)):
                img1, pm1 = preprocess_pair(os.path.join(p_path, genuine_files[i]),
                                            os.path.join(p_path, genuine_pm[i]))
                img2, pm2 = preprocess_pair(os.path.join(p_path, genuine_files[j]),
                                            os.path.join(p_path, genuine_pm[j]))
                X1_img.append(img1)
                X1_pm.append(pm1)
                X2_img.append(img2)
                X2_pm.append(pm2)
                y.append(1)

        # -----------------------------
        # Genuine–Forged (negative)
        # -----------------------------
        for g_file, g_pm in zip(genuine_files, genuine_pm):
            for f_file, f_pm in zip(forged_files, forged_pm):
                img1, pm1 = preprocess_pair(os.path.join(p_path, g_file),
                                            os.path.join(p_path, g_pm))
                img2, pm2 = preprocess_pair(os.path.join(p_path, f_file),
                                            os.path.join(p_path, f_pm))
                X1_img.append(img1)
                X1_pm.append(pm1)
                X2_img.append(img2)
                X2_pm.append(pm2)
                y.append(0)

    # -----------------------------
    # Cross-person Genuine–Genuine (negative)
    # -----------------------------
    for i in range(len(persons)):
        for j in range(i + 1, len(persons)):
            for img1_file, pm1_file in person_genuine[persons[i]]:
                for img2_file, pm2_file in person_genuine[persons[j]]:
                    img1, pm1 = preprocess_pair(os.path.join(data_dir, persons[i], img1_file),
                                                os.path.join(data_dir, persons[i], pm1_file))
                    img2, pm2 = preprocess_pair(os.path.join(data_dir, persons[j], img2_file),
                                                os.path.join(data_dir, persons[j], pm2_file))
                    X1_img.append(img1)
                    X1_pm.append(pm1)
                    X2_img.append(img2)
                    X2_pm.append(pm2)
                    y.append(0)

    # Shuffle all data
    X1_img, X1_pm, X2_img, X2_pm, y = shuffle(
        np.array(X1_img),
        np.array(X1_pm),
        np.array(X2_img),
        np.array(X2_pm),
        np.array(y),
        random_state=42
    )

    print("Total pairs:", len(y))
    return (X1_img, X1_pm, X2_img, X2_pm), y
