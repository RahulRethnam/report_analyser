"""
BioInsight — Liver Ultrasound CNN Training Script
===================================================
Trains a MobileNetV2-based classifier on the Liver_Ultrasonic_Image_Dataset.
Classes: Benign | Malignant | Normal

Usage:
    python scripts/train_scan_model.py

Outputs:
    models/liver_cnn_v1.keras   — Keras saved model
    models/class_names.json     — class index → label mapping
    models/training_history.json — accuracy / loss curves
"""

import os
import sys
import json
import math
import numpy as np

# ------------------------------------------------------------------
# Path setup
# ------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

DATASET_DIR = os.path.join(PROJECT_ROOT, "Liver_Ultrasonic_Image_Dataset")
MODEL_DIR   = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH      = os.path.join(MODEL_DIR, "liver_cnn_v1.keras")
CLASS_JSON_PATH = os.path.join(MODEL_DIR, "class_names.json")
HISTORY_PATH    = os.path.join(MODEL_DIR, "training_history.json")

# ------------------------------------------------------------------
# Hyper-parameters
# ------------------------------------------------------------------
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 32
EPOCHS_HEAD = 10      # train only the new head first
EPOCHS_FINE = 15      # then unfreeze last 30 layers and fine-tune
VAL_SPLIT   = 0.2
SEED        = 42

# ------------------------------------------------------------------
# Dataset loading — each class lives in <Class>/Benign/image/
# e.g. Liver_Ultrasonic_Image_Dataset/Benign/Benign/image/*.jpg
# ------------------------------------------------------------------
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow version:", tf.__version__)

# Build file paths list manually so we control class order
CLASSES = ["Benign", "Malignant", "Normal"]
class_to_idx = {c: i for i, c in enumerate(CLASSES)}

all_paths  = []
all_labels = []

for cls in CLASSES:
    # Handles nested folder pattern: <Dataset>/<Class>/<Class>/image/
    img_dir_nested = os.path.join(DATASET_DIR, cls, cls, "image")
    # Also check flat pattern: <Dataset>/<Class>/image/
    img_dir_flat   = os.path.join(DATASET_DIR, cls, "image")

    img_dir = None
    if os.path.isdir(img_dir_nested):
        img_dir = img_dir_nested
    elif os.path.isdir(img_dir_flat):
        img_dir = img_dir_flat
    else:
        print(f"[WARNING] Could not find image folder for class '{cls}'. Skipping.")
        continue

    files = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    print(f"  {cls}: {len(files)} images  ->  {img_dir}")
    for f in files:
        all_paths.append(os.path.join(img_dir, f))
        all_labels.append(class_to_idx[cls])

all_paths  = np.array(all_paths)
all_labels = np.array(all_labels)

total = len(all_paths)
print(f"\nTotal images: {total}")
assert total > 0, "No images found! Check the dataset folder structure."

# ------------------------------------------------------------------
# Train / validation split
# ------------------------------------------------------------------
rng = np.random.default_rng(SEED)
indices = rng.permutation(total)
val_size = int(total * VAL_SPLIT)
val_idx, train_idx = indices[:val_size], indices[val_size:]

train_paths, train_labels = all_paths[train_idx], all_labels[train_idx]
val_paths,   val_labels   = all_paths[val_idx],   all_labels[val_idx]

print(f"Train: {len(train_paths)}  |  Val: {len(val_paths)}")

# ------------------------------------------------------------------
# Compute class weights to handle class imbalance
# ------------------------------------------------------------------
from sklearn.utils.class_weight import compute_class_weight

class_weights_arr = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels,
)
class_weight_dict = {i: w for i, w in enumerate(class_weights_arr)}
print("Class weights:", {CLASSES[k]: round(v, 3) for k, v in class_weight_dict.items()})

# ------------------------------------------------------------------
# tf.data pipeline
# ------------------------------------------------------------------
AUTOTUNE = tf.data.AUTOTUNE

def load_and_preprocess(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, max_delta=0.2)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    # Random rotation via tfa-free approach
    k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
    img = tf.image.rot90(img, k=k)
    img = tf.clip_by_value(img, 0.0, 1.0)
    return img, label

train_ds = (
    tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    .shuffle(buffer_size=len(train_paths), seed=SEED)
    .map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    .map(augment, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

val_ds = (
    tf.data.Dataset.from_tensor_slices((val_paths, val_labels))
    .map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# ------------------------------------------------------------------
# Model — MobileNetV2 base + custom head
# ------------------------------------------------------------------
base_model = keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # freeze base initially

num_classes = len(CLASSES)

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.summary()

# ------------------------------------------------------------------
# Phase 1 — Train head only
# ------------------------------------------------------------------
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
    ),
]

print("\n=== Phase 1: Training head (base frozen) ===")
hist1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1,
)

# ------------------------------------------------------------------
# Phase 2 — Fine-tune last 30 layers of base
# ------------------------------------------------------------------
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\n=== Phase 2: Fine-tuning (last 30 layers unfrozen) ===")
hist2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    class_weight=class_weight_dict,
    callbacks=callbacks,
    verbose=1,
)

# ------------------------------------------------------------------
# Final evaluation & save
# ------------------------------------------------------------------
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"\n[OK] Final Validation Accuracy: {val_acc * 100:.2f}%")
print(f"[OK] Final Validation Loss:     {val_loss:.4f}")

model.save(MODEL_PATH)
print(f"[OK] Model saved to: {MODEL_PATH}")

with open(CLASS_JSON_PATH, "w") as f:
    json.dump({"class_names": CLASSES, "class_to_idx": class_to_idx}, f, indent=2)
print(f"[OK] Class names saved to: {CLASS_JSON_PATH}")

# Merge history from both phases
history_data = {
    "val_accuracy": hist1.history["val_accuracy"] + hist2.history["val_accuracy"],
    "accuracy":     hist1.history["accuracy"]     + hist2.history["accuracy"],
    "val_loss":     hist1.history["val_loss"]     + hist2.history["val_loss"],
    "loss":         hist1.history["loss"]         + hist2.history["loss"],
    "final_val_accuracy": float(val_acc),
    "final_val_loss":     float(val_loss),
    "classes":            CLASSES,
}
with open(HISTORY_PATH, "w") as f:
    json.dump(history_data, f, indent=2)
print(f"[OK] Training history saved to: {HISTORY_PATH}")
print("\n=== Training complete ===")
