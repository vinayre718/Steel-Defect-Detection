"""Streamlit interface for the trained steel defect U-Net model."""
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from steel_defect_detection import (
    IMG_H, IMG_W, MODEL_PATH, bce_dice_loss, dice_loss
)

st.set_page_config(page_title="Steel Surface Defect Detection", layout="wide")
st.title("Steel Surface Defect Detection")
st.write("U-Net segmentation demo — Severstal dataset")

@st.cache_resource
def load_trained_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python steel_defect_detection.py` first."
        )
    return tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"bce_dice_loss": bce_dice_loss, "dice_loss": dice_loss},
    )

uploaded = st.file_uploader("Upload steel surface image", type=["png", "jpg", "jpeg"])
if uploaded is not None:
    pil_img = Image.open(uploaded).convert("RGB")
    image = np.array(pil_img)
    st.image(image, caption="Uploaded image", use_container_width=True)
    try:
        with st.spinner("Predicting defects..."):
            model = load_trained_model()
            resized = cv2.resize(image, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            normalized = resized.astype(np.float32) / 255.0
            probabilities = model.predict(normalized[None, ...], verbose=0)[0]
            mask = (probabilities >= 0.5).astype(np.uint8)
            overlay = resized.copy()
            overlay[np.max(mask, axis=-1).astype(bool)] = [255, 40, 40]
        col1, col2 = st.columns(2)
        with col1:
            st.image(np.max(mask, axis=-1) * 255, caption="Predicted defect mask", clamp=True)
        with col2:
            st.image(overlay, caption="Defect overlay", use_container_width=True)
        st.write("Class predictions:", {
            f"Class {i + 1}": bool(mask[..., i].any()) for i in range(4)
        })
    except Exception as exc:
        st.error(str(exc))
