"""
BioInsight — Liver Fibrosis Staging CNN (VGG16 Fine-tuned)
=============================================================
Trains a VGG16-based classifier on the liver fibrosis histopathology dataset.
Classes: F0 (Normal) | F1 | F2 | F3 | F4 (Cirrhosis)

Dataset layout expected:
    Dataset/Dataset/F0/*.jpg
    Dataset/Dataset/F1/*.jpg
    ...

Usage:
    python scripts/train_fibrosis_model.py

Outputs:
    models/liver_fibrosis_vgg16.keras    — saved Keras model
    models/class_names.json              — class index → label mapping
    models/training_history.json         — accuracy / loss curves + final metrics
"""

import os
import sys
import json
import numpy as np

# ------------------------------------------------------------------
# Path setup
# ------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

DATASET_DIR = os.path.join(PROJECT_ROOT, "Dataset", "Dataset")
MODEL_DIR   = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH      = os.path.join(MODEL_DIR, "liver_fibrosis_vgg16.keras")
CLASS_JSON_PATH = os.path.join(MODEL_DIR, "class_names.json")
HISTORY_PATH    = os.path.join(MODEL_DIR, "training_history.json")

# ------------------------------------------------------------------
# Hyper-parameters
# ------------------------------------------------------------------
IMG_SIZE       = (224, 224)
BATCH_SIZE     = 32
EPOCHS_HEAD    = 5       # train new head only (base frozen)
EPOCHS_FINE    = 25      # fine-tune last 4 VGG16 layers
VAL_SPLIT      = 0.20
SEED           = 42
LR_HEAD        = 1e-3
LR_FINE        = 1e-5

CLASSES        = ["F0", "F1", "F2", "F3", "F4"]
class_to_idx   = {c: i for i, c in enumerate(CLASSES)}

# ------------------------------------------------------------------
# Dataset — read all paths & labels
# ------------------------------------------------------------------
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow version:", tf.__version__)
print(f"Dataset directory : {DATASET_DIR}")

all_paths, all_labels = [], []

for cls in CLASSES:
    cls_dir = os.path.join(DATASET_DIR, cls)
    if not os.path.isdir(cls_dir):
        print(f"[WARNING] Class folder not found: {cls_dir}")
        continue
    files = [
        f for f in os.listdir(cls_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]
    print(f"  {cls}: {len(files)} images")
    for fname in files:
        all_paths.append(os.path.join(cls_dir, fname))
        all_labels.append(class_to_idx[cls])

all_paths  = np.array(all_paths)
all_labels = np.array(all_labels)

total = len(all_paths)
print(f"\nTotal images: {total}")
assert total > 0, "No images found! Verify DATASET_DIR path."

# ------------------------------------------------------------------
# Stratified train / val split
# ------------------------------------------------------------------
from sklearn.model_selection import train_test_split

train_paths, val_paths, train_labels, val_labels = train_test_split(
    all_paths, all_labels,
    test_size=VAL_SPLIT,
    stratify=all_labels,
    random_state=SEED,
)
print(f"Train: {len(train_paths)}  |  Val: {len(val_paths)}")

# ------------------------------------------------------------------
# Class weights (handle F1/F2/F3 minority)
# ------------------------------------------------------------------
from sklearn.utils.class_weight import compute_class_weight

cw_arr = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels,
)
class_weight_dict = {i: float(w) for i, w in enumerate(cw_arr)}
print("Class weights:", {CLASSES[k]: round(v, 3) for k, v in class_weight_dict.items()})

# ------------------------------------------------------------------
# tf.data pipeline
# ------------------------------------------------------------------
AUTOTUNE = tf.data.AUTOTUNE

def load_and_preprocess(path, label):
    raw = tf.io.read_file(path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32)
    # VGG16 preprocessing: scale [0,255] → [-1,1] (BGR mean subtraction)
    img = keras.applications.vgg16.preprocess_input(img)
    return img, label

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    # Brightness / contrast on raw pixel range — safe after preprocess
    img = tf.image.random_brightness(img, max_delta=20.0)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    img = tf.image.rot90(img, k=k)
    return img, label

train_ds = (
    tf.data.Dataset.from_tensor_slices((train_paths, train_labels))
    .shuffle(len(train_paths), seed=SEED)
    .map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    .map(augment,             num_parallel_calls=AUTOTUNE)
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
# Model — VGG16 + custom head
# ------------------------------------------------------------------
num_classes = len(CLASSES)

base = keras.applications.VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(*IMG_SIZE, 3),
)
base.trainable = False  # phase 1: freeze all

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.summary()

# ------------------------------------------------------------------
# Phase 1 — Head only (base frozen)
# ------------------------------------------------------------------
model.compile(
    optimizer=keras.optimizers.Adam(LR_HEAD),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_phase1 = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3,
        restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2,
        min_lr=1e-7, verbose=1
    ),
]

print("\n=== Phase 1: Training head (VGG16 frozen) ===")
hist1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    class_weight=class_weight_dict,
    callbacks=callbacks_phase1,
    verbose=1,
)

# ------------------------------------------------------------------
# Phase 2 — Fine-tune last 4 VGG16 layers (block5_conv1–3 + pool)
# ------------------------------------------------------------------
base.trainable = True
for layer in base.layers:
    layer.trainable = False
# Unfreeze block5
for layer in base.layers[-4:]:
    layer.trainable = True

trainable_names = [l.name for l in base.layers if l.trainable]
print(f"\nUnfrozen layers: {trainable_names}")

model.compile(
    optimizer=keras.optimizers.RMSprop(LR_FINE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks_phase2 = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=5,
        restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3,
        min_lr=1e-8, verbose=1
    ),
    keras.callbacks.ModelCheckpoint(
        MODEL_PATH, monitor="val_accuracy",
        save_best_only=True, verbose=1
    ),
]

print("\n=== Phase 2: Fine-tuning (block5 unfrozen) ===")
hist2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    class_weight=class_weight_dict,
    callbacks=callbacks_phase2,
    verbose=1,
)

# ------------------------------------------------------------------
# Final evaluation
# ------------------------------------------------------------------
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"\n[OK] Final Validation Accuracy : {val_acc * 100:.2f}%")
print(f"[OK] Final Validation Loss     : {val_loss:.4f}")

# ------------------------------------------------------------------
# Save model + metadata
# ------------------------------------------------------------------
# ModelCheckpoint already saved the best weights; save again to be sure
model.save(MODEL_PATH)
print(f"[OK] Model saved  : {MODEL_PATH}")

class_meta = {
    "class_names": CLASSES,
    "class_to_idx": class_to_idx,
    "model_type": "fibrosis",
    "descriptions": {
        "F0": "No fibrosis (Normal liver)",
        "F1": "Portal fibrosis without septa",
        "F2": "Periportal fibrosis / few septa",
        "F3": "Bridging fibrosis (many septa)",
        "F4": "Cirrhosis",
    },
}
with open(CLASS_JSON_PATH, "w") as f:
    json.dump(class_meta, f, indent=2)
print(f"[OK] Class info   : {CLASS_JSON_PATH}")

# Merge both phases' history
history_data = {
    "accuracy":          hist1.history["accuracy"]     + hist2.history["accuracy"],
    "val_accuracy":      hist1.history["val_accuracy"] + hist2.history["val_accuracy"],
    "loss":              hist1.history["loss"]          + hist2.history["loss"],
    "val_loss":          hist1.history["val_loss"]      + hist2.history["val_loss"],
    "final_val_accuracy": float(val_acc),
    "final_val_loss":    float(val_loss),
    "classes":           CLASSES,
    "model":             "VGG16 fine-tuned",
}
with open(HISTORY_PATH, "w") as f:
    json.dump(history_data, f, indent=2)
print(f"[OK] History saved: {HISTORY_PATH}")
print("\n=== Training complete ===")
