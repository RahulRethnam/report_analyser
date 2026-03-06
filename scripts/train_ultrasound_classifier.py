"""
train_ultrasound_classifier.py
==============================
Trains a VGG16 classifier (Benign / Malignant / Normal) on liver ultrasound
images. Uses segmentation masks to focus the model on lesion regions during
training (soft mask: lesion at 100% brightness, background dimmed to 30%).

Dataset : D:\\report_analyzer\\Liver_Ultrasonic_Image_Dataset
Output  : models/liver_ultrasound_vgg16.keras
          models/ultrasound_class_names.json

Usage:
    cd d:\\report_analyzer
    python scripts/train_ultrasound_classifier.py
"""

import os, sys, json, cv2, numpy as np, warnings
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATASET_DIR = os.path.join(ROOT, "Liver_Ultrasonic_Image_Dataset")
MODELS_DIR  = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_SAVE = os.path.join(MODELS_DIR, "liver_ultrasound_vgg16.keras")
META_SAVE  = os.path.join(MODELS_DIR, "ultrasound_class_names.json")

CLASSES      = ["Benign", "Malignant", "Normal"]
class_to_idx = {c: i for i, c in enumerate(CLASSES)}
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 32
SEED         = 42

SEG_PRIORITY = {
    "Benign":    ["segmentation/liver", "segmentation"],
    "Malignant": ["segmentation/mass", "segmentation/liver", "segmentation/outline"],
    "Normal":    ["segmentation/liver", "segmentation"],
}


# ── mask utils ─────────────────────────────────────────────────────────────
def mask_from_json(json_path: str, img_shape: tuple) -> np.ndarray:
    with open(json_path, "r") as f:
        data = json.load(f)

    mask = np.zeros(img_shape[:2], dtype=np.uint8)

    def _fill(pts):
        pts = np.array(pts, dtype=np.int32)
        if pts.ndim == 3:
            pts = pts[0]
        if pts.ndim == 2 and len(pts) >= 3:
            pts[:, 0] = np.clip(pts[:, 0], 0, img_shape[1] - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, img_shape[0] - 1)
            cv2.fillPoly(mask, [pts], 255)

    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and "points" in item:
                _fill(item["points"])
            elif isinstance(item, list):
                _fill(item)
    elif isinstance(data, dict) and "shapes" in data:
        for shape in data["shapes"]:
            _fill(shape["points"])

    return mask


# ── load image with soft mask focus ────────────────────────────────────────
def load_image_with_mask(img_path: str, mask_path) -> np.ndarray:
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)

    if mask_path and os.path.exists(mask_path):
        try:
            orig = cv2.imread(img_path)
            mask = mask_from_json(mask_path, orig.shape)
            mask = cv2.resize(mask, IMG_SIZE)
            m = (mask > 127).astype(np.float32)
            # Lesion region = 100%, background = 30%
            blend = m + (1.0 - m) * 0.3
            img = (img.astype(np.float32) * blend[:, :, None]).astype(np.uint8)
        except Exception as e:
            pass  # fall back to plain image

    return img


# ── collect all paths ───────────────────────────────────────────────────────
def collect_data():
    all_paths, all_masks, all_labels = [], [], []
    for cls in CLASSES:
        img_dir = os.path.join(DATASET_DIR, cls, cls, "image")
        if not os.path.isdir(img_dir):
            print(f"  [WARN] Not found: {img_dir}")
            continue

        seg_dir = None
        for rel in SEG_PRIORITY.get(cls, []):
            cand = os.path.join(DATASET_DIR, cls, cls, *rel.split("/"))
            if os.path.isdir(cand):
                seg_dir = cand
                break

        seg_index = {}
        if seg_dir:
            seg_index = {
                os.path.splitext(f)[0]: os.path.join(seg_dir, f)
                for f in os.listdir(seg_dir) if f.endswith(".json")
            }

        imgs = sorted(f for f in os.listdir(img_dir)
                      if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for fname in imgs:
            stem = os.path.splitext(fname)[0]
            all_paths.append(os.path.join(img_dir, fname))
            all_labels.append(class_to_idx[cls])
            all_masks.append(seg_index.get(stem))

        print(f"  {cls}: {len(imgs)} images, {len(seg_index)} masks")

    return all_paths, all_masks, all_labels


# ── main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    from imblearn.over_sampling import RandomOverSampler

    print("TF:", tf.__version__)
    gpus = tf.config.list_physical_devices("GPU")
    print("GPU:", gpus if gpus else "None — using CPU")

    # 1. collect
    print("\n[1/6] Collecting data …")
    all_paths, all_masks, all_labels = collect_data()
    print(f"  Total: {len(all_paths)}")

    # 2. oversample
    print("\n[2/6] Balancing classes …")
    idx_arr = np.arange(len(all_paths)).reshape(-1, 1)
    lbl_arr = np.array(all_labels)
    ros = RandomOverSampler(random_state=SEED)
    idx_res, _ = ros.fit_resample(idx_arr, lbl_arr)
    all_paths  = [all_paths[i[0]]  for i in idx_res]
    all_masks  = [all_masks[i[0]]  for i in idx_res]
    all_labels = [all_labels[i[0]] for i in idx_res]
    print(f"  After balance: {len(all_paths)} samples")

    # 3. load images
    print("\n[3/6] Loading & preprocessing images …")
    images, labels = [], []
    for i, (path, mask_path, label) in enumerate(
            zip(all_paths, all_masks, all_labels)):
        img = load_image_with_mask(path, mask_path)
        images.append(img)
        labels.append(label)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(all_paths)}")

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels)

    # VGG16 preprocessing (subtracts ImageNet mean)
    images = keras.applications.vgg16.preprocess_input(images)
    print(f"  Shape: {images.shape}")

    X_train, X_val, y_train, y_val = train_test_split(
        images, labels, test_size=0.2, stratify=labels, random_state=SEED
    )
    print(f"  Train: {len(X_train)}  Val: {len(X_val)}")

    cw = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight_dict = {i: float(w) for i, w in enumerate(cw)}
    print("  Class weights:", {CLASSES[k]: round(v, 3) for k, v in class_weight_dict.items()})

    # 4. build model
    print("\n[4/6] Building VGG16 classifier …")
    base = keras.applications.VGG16(
        weights="imagenet", include_top=False, input_shape=(224, 224, 3)
    )
    base.trainable = False

    inputs  = keras.Input(shape=(224, 224, 3))
    x       = base(inputs, training=False)
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dense(256, activation="relu")(x)
    x       = layers.BatchNormalization()(x)
    x       = layers.Dropout(0.4)(x)
    outputs = layers.Dense(3, activation="softmax")(x)
    model   = keras.Model(inputs, outputs)

    # 5. phase 1 — train head only
    print("\n[5/6] Phase 1: Training classifier head …")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=3,
                restore_best_weights=True, verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5,
                patience=2, min_lr=1e-7, verbose=1
            ),
        ],
    )

    # 6. phase 2 — fine-tune top VGG16 block
    print("\n[6/6] Phase 2: Fine-tuning VGG16 block5 …")
    base.trainable = True
    for layer in base.layers:
        layer.trainable = False
    for layer in base.layers[-4:]:
        layer.trainable = True

    model.compile(
        optimizer=keras.optimizers.RMSprop(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=5,
                restore_best_weights=True, verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5,
                patience=3, min_lr=1e-8, verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                MODEL_SAVE, monitor="val_accuracy",
                save_best_only=True, verbose=1
            ),
        ],
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n✅ Final Val Accuracy: {val_acc * 100:.2f}%  Loss: {val_loss:.4f}")
    print(f"   Saved → {MODEL_SAVE}")

    with open(META_SAVE, "w") as f:
        json.dump({
            "class_names": CLASSES,
            "class_to_idx": class_to_idx,
            "model_type": "ultrasound",
            "descriptions": {
                "Benign":    "Benign liver growth — non-cancerous lesion",
                "Malignant": "Malignant tumour — possible liver cancer",
                "Normal":    "No significant lesion detected",
            },
            "risk_level": {
                "Benign":    "LOW RISK",
                "Malignant": "SIGNIFICANT RISK",
                "Normal":    "NO LESION DETECTED",
            },
        }, f, indent=2)
    print(f"   Meta → {META_SAVE}")
