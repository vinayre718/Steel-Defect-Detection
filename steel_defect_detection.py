"""Steel Surface Defect Detection using a U-Net model.

Run from the project directory:
    python steel_defect_detection.py

Expected dataset structure:
    data/train.csv
    data/train_images/<ImageId>
"""

import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, Model

# ----------------------------- Configuration -----------------------------
SEED = 42
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "data" / "train.csv"
IMAGE_DIR = BASE_DIR / "data" / "train_images"
IMG_H, IMG_W = 128, 800
MAX_IMAGES = 1200  # Set to None to use all annotated images (requires more RAM/GPU)
BATCH_SIZE = 8
EPOCHS = 10
MODEL_PATH = BASE_DIR / "steel_defect_unet.keras"
BEST_MODEL_PATH = BASE_DIR / "steel_unet_best.keras"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


def check_dataset():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(
            f"Could not find {CSV_PATH}. Put train.csv in the project's data folder."
        )
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"Could not find image folder {IMAGE_DIR}. Put training images in data/train_images/."
        )


def rle_to_mask(rle, height=256, width=1600):
    """Decode Kaggle RLE (1-indexed, column-major) into a 2D binary mask."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if pd.isna(rle) or str(rle).strip() == "":
        return mask.reshape((width, height)).T
    parts = np.asarray(str(rle).split(), dtype=int)
    starts = parts[0::2] - 1
    lengths = parts[1::2]
    for start, length in zip(starts, lengths):
        mask[start:start + length] = 1
    return mask.reshape((width, height)).T


def load_image(image_id):
    path = IMAGE_DIR / str(image_id)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_target_mask(row, out_h=IMG_H, out_w=IMG_W):
    masks = []
    for cls in range(1, 5):
        mask = rle_to_mask(row[cls])
        mask = cv2.resize(mask, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        masks.append(mask)
    return np.stack(masks, axis=-1).astype(np.float32)


def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return x


def build_unet(input_shape=(IMG_H, IMG_W, 3), n_classes=4):
    inputs = layers.Input(input_shape)
    c1 = conv_block(inputs, 16); p1 = layers.MaxPooling2D()(c1)
    c2 = conv_block(p1, 32); p2 = layers.MaxPooling2D()(c2)
    c3 = conv_block(p2, 64); p3 = layers.MaxPooling2D()(c3)
    c4 = conv_block(p3, 128); p4 = layers.MaxPooling2D()(c4)
    bn = conv_block(p4, 256)

    u4 = layers.Conv2DTranspose(128, 2, strides=2, padding="same")(bn)
    u4 = layers.Concatenate()([u4, c4]); c5 = conv_block(u4, 128)
    u3 = layers.Conv2DTranspose(64, 2, strides=2, padding="same")(c5)
    u3 = layers.Concatenate()([u3, c3]); c6 = conv_block(u3, 64)
    u2 = layers.Conv2DTranspose(32, 2, strides=2, padding="same")(c6)
    u2 = layers.Concatenate()([u2, c2]); c7 = conv_block(u2, 32)
    u1 = layers.Conv2DTranspose(16, 2, strides=2, padding="same")(c7)
    u1 = layers.Concatenate()([u1, c1]); c8 = conv_block(u1, 16)
    outputs = layers.Conv2D(n_classes, 1, activation="sigmoid")(c8)
    return Model(inputs, outputs)


def dice_loss(y_true, y_pred, smooth=1.0):
    axes = (1, 2)
    intersection = tf.reduce_sum(y_true * y_pred, axis=axes)
    union = tf.reduce_sum(y_true + y_pred, axis=axes)
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - tf.reduce_mean(dice)


def bce_dice_loss(y_true, y_pred):
    return tf.keras.losses.binary_crossentropy(y_true, y_pred) + dice_loss(y_true, y_pred)


def dice_iou_by_class(y_true, y_pred, eps=1e-7):
    results = []
    for c in range(y_true.shape[-1]):
        true_channel, pred_channel = y_true[..., c], y_pred[..., c]
        intersection = np.sum(true_channel * pred_channel)
        dice = (2 * intersection + eps) / (
            np.sum(true_channel) + np.sum(pred_channel) + eps
        )
        iou = (intersection + eps) / (
            intersection + np.sum((true_channel + pred_channel) > 0) - intersection + eps
        )
        results.append({"Class": c + 1, "Dice": dice, "IoU": iou})
    return pd.DataFrame(results)


def predict_image(path, model=None, threshold=0.5):
    """Predict four defect masks for one image and display the overlay."""
    if model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
        model = tf.keras.models.load_model(
            MODEL_PATH, custom_objects={"bce_dice_loss": bce_dice_loss, "dice_loss": dice_loss}
        )

    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    x = resized.astype(np.float32) / 255.0
    probabilities = model.predict(x[None, ...], verbose=0)[0]
    masks = (probabilities >= threshold).astype(np.uint8)

    plt.figure(figsize=(14, 4))
    plt.subplot(1, 3, 1); plt.imshow(resized); plt.title("Input"); plt.axis("off")
    plt.subplot(1, 3, 2); plt.imshow(np.max(masks, axis=-1), cmap="gray")
    plt.title("Predicted defect mask"); plt.axis("off")
    overlay = resized.copy()
    overlay[np.max(masks, axis=-1).astype(bool)] = [255, 40, 40]
    plt.subplot(1, 3, 3); plt.imshow(overlay); plt.title("Overlay"); plt.axis("off")
    plt.tight_layout(); plt.show()
    print("Predicted class presence:", {
        f"Class {c + 1}": bool(masks[..., c].any()) for c in range(4)
    })
    return masks, probabilities


def main():
    check_dataset()
    print("TensorFlow:", tf.__version__)
    print("GPU devices:", tf.config.list_physical_devices("GPU"))

    # Load and inspect annotation CSV
    df = pd.read_csv(CSV_PATH)
    required_columns = {"ImageId", "ClassId", "EncodedPixels"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"train.csv must contain columns: {sorted(required_columns)}")
    print(df.head())
    print("Rows:", len(df), "| Unique images:", df["ImageId"].nunique())
    print(df["ClassId"].value_counts().sort_index())
    df["ClassId"].value_counts().sort_index().plot(kind="bar")
    plt.title("Annotation counts by defect class")
    plt.xlabel("Defect class"); plt.ylabel("Rows / masks"); plt.show()

    # One row per image with four class masks
    wide = df.pivot(index="ImageId", columns="ClassId", values="EncodedPixels")
    wide = wide.reindex(columns=[1, 2, 3, 4]).reset_index()

    # Display one sample image and its masks
    sample_id = wide["ImageId"].iloc[0]
    sample = load_image(sample_id)
    plt.figure(figsize=(14, 4))
    plt.subplot(1, 5, 1); plt.imshow(sample); plt.title("Original"); plt.axis("off")
    for cls in range(1, 5):
        rle = wide.loc[wide.ImageId == sample_id, cls].iloc[0]
        plt.subplot(1, 5, cls + 1); plt.imshow(rle_to_mask(rle), cmap="gray")
        plt.title(f"Class {cls} mask"); plt.axis("off")
    plt.tight_layout(); plt.show()

    # Image preprocessing examples
    img = cv2.resize(sample, (IMG_W, IMG_H))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    sharp_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, sharp_kernel)
    edges = cv2.Canny(gray, 60, 150)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    morph = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fft = np.fft.fftshift(np.fft.fft2(gray))
    spectrum = 20 * np.log(np.abs(fft) + 1)
    views = [(img, "Original"), (gray, "Grayscale"), (blur, "Gaussian blur"),
             (sharp, "Sharpening"), (edges, "Canny edges"), (morph, "Otsu + opening"),
             (spectrum, "FFT magnitude")]
    plt.figure(figsize=(16, 8))
    for i, (view, title) in enumerate(views):
        plt.subplot(2, 4, i + 1)
        plt.imshow(view, cmap=None if view.ndim == 3 else "gray")
        plt.title(title); plt.axis("off")
    plt.tight_layout(); plt.show()

    # Build image and segmentation-mask arrays
    image_ids = wide["ImageId"].tolist()
    if MAX_IMAGES is not None:
        image_ids = image_ids[:MAX_IMAGES]
    X, Y = [], []
    for image_id in image_ids:
        row = wide.loc[wide.ImageId == image_id].iloc[0]
        try:
            image = cv2.resize(load_image(image_id), (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            X.append(image.astype(np.float32) / 255.0)
            Y.append(make_target_mask(row))
        except (FileNotFoundError, cv2.error) as exc:
            print("Skipping", image_id, exc)

    if len(X) < 3:
        raise RuntimeError("Not enough readable training images. Check your dataset folder and CSV.")
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    print("X:", X.shape, "Y:", Y.shape)
    print("Images containing any defect:", np.any(Y > 0, axis=(1, 2, 3)).sum())

    # Train / validation / test split
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X, Y, test_size=0.20, random_state=SEED
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=0.50, random_state=SEED
    )
    print("Train:", X_train.shape, "Validation:", X_val.shape, "Test:", X_test.shape)

    # Build and train U-Net
    model = build_unet()
    model.compile(optimizer="adam", loss=bce_dice_loss, metrics=["binary_accuracy"])
    model.summary()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            str(BEST_MODEL_PATH), monitor="val_loss", save_best_only=True
        ),
    ]
    history = model.fit(
        X_train, Y_train, validation_data=(X_val, Y_val), epochs=EPOCHS,
        batch_size=BATCH_SIZE, callbacks=callbacks, verbose=1
    )

    # Training curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history["binary_accuracy"], label="Train")
    plt.plot(history.history["val_binary_accuracy"], label="Validation")
    plt.title("Pixel-wise binary accuracy"); plt.xlabel("Epoch"); plt.legend()
    plt.tight_layout(); plt.show()

    # Evaluate on test set
    pred_prob = model.predict(X_test, batch_size=BATCH_SIZE)
    pred_mask = (pred_prob >= 0.5).astype(np.uint8)
    true_mask = (Y_test >= 0.5).astype(np.uint8)
    metrics_df = dice_iou_by_class(true_mask, pred_mask)
    print("Test metrics by class:")
    print(metrics_df.to_string(index=False))

    # Visualize a test example and predicted overlay
    idx = 0
    plt.figure(figsize=(16, 8))
    plt.subplot(2, 3, 1); plt.imshow(X_test[idx]); plt.title("Input image"); plt.axis("off")
    for c in range(4):
        plt.subplot(2, 3, c + 2)
        plt.imshow(true_mask[idx, :, :, c], cmap="gray")
        plt.title(f"Ground truth — Class {c + 1}"); plt.axis("off")
    plt.subplot(2, 3, 6)
    plt.imshow(np.max(pred_mask[idx], axis=-1), cmap="gray")
    plt.title("Predicted defect regions (all classes)"); plt.axis("off")
    plt.tight_layout(); plt.show()
    overlay = (X_test[idx] * 255).astype(np.uint8).copy()
    overlay[np.max(pred_mask[idx], axis=-1).astype(bool)] = [255, 40, 40]
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1); plt.imshow(X_test[idx]); plt.title("Original"); plt.axis("off")
    plt.subplot(1, 2, 2); plt.imshow(overlay); plt.title("Predicted defect overlay"); plt.axis("off")
    plt.show()

    model.save(MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")
    print("You can now run the Streamlit app with: streamlit run app.py")


if __name__ == "__main__":
    main()
