"""
train_ultrasound_unet.py
========================
Trains a lightweight U-Net to segment liver lesions from ultrasound images.

Dataset : D:\\report_analyzer\\Liver_Ultrasonic_Image_Dataset
          └── Benign/Benign/image  +  /segmentation/liver/*.json
          └── Malignant/Malignant/image  +  /segmentation/mass/*.json
          └── Normal/Normal/image  +  /segmentation/liver/*.json

Output  : models/liver_unet_seg.keras
          models/unet_meta.json   (img_size, threshold)

Usage:
    cd d:\\report_analyzer
    python scripts/train_ultrasound_unet.py
"""

import os, sys, json, cv2, numpy as np, warnings
warnings.filterwarnings("ignore")

# ── project root ────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DATASET_DIR = os.path.join(ROOT, "Liver_Ultrasonic_Image_Dataset")
MODELS_DIR  = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

MODEL_SAVE   = os.path.join(MODELS_DIR, "liver_unet_seg.keras")
META_SAVE    = os.path.join(MODELS_DIR, "unet_meta.json")

CLASSES  = ["Benign", "Malignant", "Normal"]
IMG_SIZE = 128
BATCH    = 16
EPOCHS   = 20
SEED     = 42

# Segmentation sub-folder priority per class (mass > liver > outline)
SEG_PRIORITY = {
    "Benign":    ["segmentation/liver", "segmentation"],
    "Malignant": ["segmentation/mass", "segmentation/liver", "segmentation/outline"],
    "Normal":    ["segmentation/liver", "segmentation"],
}


# ── mask generator ─────────────────────────────────────────────────────────
def mask_from_json(json_path: str, img_shape: tuple) -> np.ndarray:
    """Convert a LabelMe-style JSON polygon annotation to a binary mask."""
    with open(json_path, "r") as f:
        data = json.load(f)

    mask = np.zeros(img_shape[:2], dtype=np.uint8)

    def _fill(pts):
        pts = np.array(pts, dtype=np.int32)
        if pts.ndim == 3:
            pts = pts[0]
        if pts.ndim == 2 and len(pts) >= 3:
            # Clip to image bounds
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


# ── collect file pairs ─────────────────────────────────────────────────────
def collect_pairs():
    img_paths, mask_paths = [], []
    for cls in CLASSES:
        img_dir = os.path.join(DATASET_DIR, cls, cls, "image")
        if not os.path.isdir(img_dir):
            print(f"  [WARN] Image dir not found: {img_dir}")
            continue

        # Find best available segmentation folder
        seg_dir = None
        for rel in SEG_PRIORITY.get(cls, []):
            cand = os.path.join(DATASET_DIR, cls, cls, *rel.split("/"))
            if os.path.isdir(cand):
                seg_dir = cand
                break

        if seg_dir is None:
            print(f"  [WARN] No segmentation dir for {cls}")
            continue

        seg_index = {
            os.path.splitext(f)[0]: os.path.join(seg_dir, f)
            for f in os.listdir(seg_dir) if f.endswith(".json")
        }

        imgs = sorted(f for f in os.listdir(img_dir)
                      if f.lower().endswith((".jpg", ".jpeg", ".png")))
        matched = 0
        for fname in imgs:
            stem = os.path.splitext(fname)[0]
            if stem in seg_index:
                img_paths.append(os.path.join(img_dir, fname))
                mask_paths.append(seg_index[stem])
                matched += 1

        print(f"  {cls}: {len(imgs)} images, {len(seg_index)} masks, {matched} paired")

    return img_paths, mask_paths


# ── load & preprocess ──────────────────────────────────────────────────────
def load_data(img_paths, mask_paths):
    images, masks = [], []
    for ipath, mpath in zip(img_paths, mask_paths):
        img = cv2.imread(ipath)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        try:
            # Read original size for mask generation, then resize
            orig = cv2.imread(ipath)
            mask = mask_from_json(mpath, orig.shape)
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
        except Exception as e:
            print(f"  [mask error] {mpath}: {e}")
            mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        images.append(img.astype(np.float32) / 255.0)
        masks.append((mask[..., np.newaxis] > 127).astype(np.float32))

    return np.array(images), np.array(masks)


# ── U-Net architecture ─────────────────────────────────────────────────────
def build_unet(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=input_shape)

    # Encoder
    c1 = layers.Conv2D(16, 3, activation="relu", padding="same")(inputs)
    c1 = layers.Conv2D(16, 3, activation="relu", padding="same")(c1)
    p1 = layers.MaxPooling2D()(c1)
    p1 = layers.Dropout(0.1)(p1)

    c2 = layers.Conv2D(32, 3, activation="relu", padding="same")(p1)
    c2 = layers.Conv2D(32, 3, activation="relu", padding="same")(c2)
    p2 = layers.MaxPooling2D()(c2)
    p2 = layers.Dropout(0.1)(p2)

    c3 = layers.Conv2D(64, 3, activation="relu", padding="same")(p2)
    c3 = layers.Conv2D(64, 3, activation="relu", padding="same")(c3)
    p3 = layers.MaxPooling2D()(c3)
    p3 = layers.Dropout(0.2)(p3)

    # Bottleneck
    b = layers.Conv2D(128, 3, activation="relu", padding="same")(p3)
    b = layers.Conv2D(128, 3, activation="relu", padding="same")(b)

    # Decoder
    u3 = layers.UpSampling2D()(b)
    u3 = layers.concatenate([u3, c3])
    c6 = layers.Conv2D(64, 3, activation="relu", padding="same")(u3)
    c6 = layers.Conv2D(64, 3, activation="relu", padding="same")(c6)

    u2 = layers.UpSampling2D()(c6)
    u2 = layers.concatenate([u2, c2])
    c7 = layers.Conv2D(32, 3, activation="relu", padding="same")(u2)
    c7 = layers.Conv2D(32, 3, activation="relu", padding="same")(c7)

    u1 = layers.UpSampling2D()(c7)
    u1 = layers.concatenate([u1, c1])
    c8 = layers.Conv2D(16, 3, activation="relu", padding="same")(u1)
    c8 = layers.Conv2D(16, 3, activation="relu", padding="same")(c8)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(c8)
    return models.Model(inputs, outputs, name="liver_unet")


# ── custom Dice loss ───────────────────────────────────────────────────────
def dice_loss(y_true, y_pred, smooth=1e-6):
    import tensorflow as tf
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1.0 - (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )

def bce_dice_loss(y_true, y_pred):
    import tensorflow as tf
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + dice_loss(y_true, y_pred)

def dice_coeff(y_true, y_pred, smooth=1e-6):
    import tensorflow as tf
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth
    )


# ── main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from imblearn.over_sampling import RandomOverSampler

    print("TF:", tf.__version__)
    gpus = tf.config.list_physical_devices("GPU")
    print("GPU:", gpus if gpus else "None — using CPU")

    # 1. collect
    print("\n[1/5] Collecting image-mask pairs …")
    img_paths, mask_paths = collect_pairs()
    print(f"  Total paired: {len(img_paths)}")
    if len(img_paths) == 0:
        print("ERROR: No paired images found. Check dataset path.")
        sys.exit(1)

    # 2. oversample so every class contributes equally
    print("\n[2/5] Balancing classes …")
    # derive label from path for oversampling
    labels_for_os = [
        0 if "Benign" in p else 1 if "Malignant" in p else 2
        for p in img_paths
    ]
    idx_arr = np.array(range(len(img_paths))).reshape(-1, 1)
    lbl_arr = np.array(labels_for_os)
    ros = RandomOverSampler(random_state=SEED)
    idx_res, _ = ros.fit_resample(idx_arr, lbl_arr)
    img_paths  = [img_paths[i[0]]  for i in idx_res]
    mask_paths = [mask_paths[i[0]] for i in idx_res]
    print(f"  After balance: {len(img_paths)} samples")

    # 3. load
    print("\n[3/5] Loading images & generating masks …")
    images, masks = load_data(img_paths, mask_paths)
    print(f"  Images: {images.shape}  Masks: {masks.shape}")

    X_train, X_val, y_train, y_val = train_test_split(
        images, masks, test_size=0.2, random_state=SEED
    )
    print(f"  Train: {len(X_train)}  Val: {len(X_val)}")

    # 4. build & compile
    print("\n[4/5] Building U-Net …")
    model = build_unet()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=bce_dice_loss,
        metrics=[dice_coeff],
    )
    model.summary(line_length=80)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_dice_coeff", mode="max",
            patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_dice_coeff", mode="max",
            factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_SAVE, monitor="val_dice_coeff", mode="max",
            save_best_only=True, verbose=1
        ),
    ]

    # 5. train
    print("\n[5/5] Training …")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=callbacks,
    )

    val_loss, val_dice = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n✅ Val Dice: {val_dice:.4f}  Loss: {val_loss:.4f}")
    print(f"   Saved → {MODEL_SAVE}")

    # Save metadata
    with open(META_SAVE, "w") as f:
        json.dump({
            "img_size": IMG_SIZE,
            "threshold": 0.5,
            "trained_classes": CLASSES,
        }, f, indent=2)
    print(f"   Meta → {META_SAVE}")
