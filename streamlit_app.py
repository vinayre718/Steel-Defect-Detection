from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image


# -----------------------------------------------------------------------------
# Streamlit page setup
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Steel Defect Detection | AI Inspection",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_CANDIDATES = [
    APP_DIR / "models" / "best_model.keras",
    APP_DIR / "models" / "steel_defect_unet.keras",
    APP_DIR / "best_model.keras",
    APP_DIR / "steel_defect_unet.keras",
    APP_DIR / "unet_model.keras",
    APP_DIR / "model.keras",
    APP_DIR / "best_model.h5",
    APP_DIR / "model.h5",
]

# A restrained dashboard style inspired by common Streamlit image-processing apps.
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1440px;}
      [data-testid="stSidebar"] {border-right: 1px solid rgba(120,130,150,.20);}
      .hero {
        padding: 1.5rem 1.7rem; border-radius: 18px;
        background: linear-gradient(120deg, #102a43 0%, #175b78 60%, #187c86 100%);
        color: white; margin-bottom: 1.2rem;
      }
      .hero h1 {font-size: clamp(1.8rem, 3vw, 2.6rem); margin: .3rem 0 .55rem 0; color: white;}
      .hero p {font-size: 1rem; margin: 0; color: #e4f1f7;}
      .eyebrow {font-size: .76rem; text-transform: uppercase; letter-spacing: .12em; font-weight: 700; color: #b8e5f2;}
      .metric-card {
        border: 1px solid rgba(120,130,150,.24); border-radius: 14px;
        padding: 1rem 1.1rem; background: rgba(120,130,150,.055); min-height: 96px;
      }
      .metric-label {font-size: .82rem; color: #778395; margin-bottom: .25rem;}
      .metric-value {font-size: 1.45rem; font-weight: 750;}
      .muted {color: #778395; font-size: .9rem;}
      .section-title {font-weight: 700; font-size: 1.12rem; margin: .35rem 0 .65rem 0;}
      div.stButton > button {border-radius: 10px; font-weight: 650; min-height: 2.7rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def find_default_model() -> Path | None:
    for candidate in DEFAULT_MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def load_keras_model(model_path: str) -> Any:
    """Load a Keras model lazily, without compiling training metrics/losses."""
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def get_model_input_size(model: Any, fallback: int) -> tuple[int, int, int]:
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    # Standard channels-last image model: (batch, height, width, channels)
    if len(shape) == 4:
        height = int(shape[1]) if shape[1] is not None else fallback
        width = int(shape[2]) if shape[2] is not None else fallback
        channels = int(shape[3]) if shape[3] is not None else 3
        return height, width, channels
    return fallback, fallback, 3


def prepare_image(image: Image.Image, target_size: tuple[int, int, int], normalize: bool) -> np.ndarray:
    height, width, channels = target_size
    if channels == 1:
        resized = image.convert("L").resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32)[..., np.newaxis]
    else:
        resized = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        array = np.asarray(resized, dtype=np.float32)
        if channels == 4:
            alpha = np.full((height, width, 1), 255.0, dtype=np.float32)
            array = np.concatenate([array, alpha], axis=-1)
        elif channels != 3:
            raise ValueError(
                f"This app supports models with 1, 3, or 4 input channels; model has {channels}."
            )
    if normalize:
        array = array / 255.0
    return np.expand_dims(array, axis=0)


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=axis, keepdims=True).clip(min=1e-12)


def prediction_to_mask(prediction: Any, threshold: float) -> tuple[np.ndarray, np.ndarray | None]:
    """Convert a dense binary or multi-class model output into a 2D label mask."""
    if isinstance(prediction, (list, tuple)):
        prediction = prediction[0]
    array = np.asarray(prediction)

    if array.ndim == 4:
        array = array[0]
    elif array.ndim == 3:
        # A 2D single-channel result can sometimes be returned without batch.
        pass
    elif array.ndim == 2:
        array = array[..., np.newaxis]
    else:
        raise ValueError(
            f"Expected a segmentation output (height, width, channels), got shape {array.shape}."
        )

    if array.ndim != 3:
        raise ValueError(f"Unsupported prediction shape: {array.shape}.")

    channels = array.shape[-1]
    if channels == 1:
        scores = array[..., 0].astype(np.float32)
        # Convert logits to probabilities when values are outside [0, 1].
        if scores.min() < 0.0 or scores.max() > 1.0:
            scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -80, 80)))
        mask = (scores >= threshold).astype(np.uint8)
        return mask, scores

    scores = array.astype(np.float32)
    # Keep existing probabilities; otherwise interpret output as logits.
    sums = scores.sum(axis=-1)
    looks_like_probabilities = (
        scores.min() >= -1e-4
        and scores.max() <= 1.0001
        and np.mean(np.abs(sums - 1.0)) < 0.08
    )
    probabilities = scores if looks_like_probabilities else _softmax(scores, axis=-1)
    mask = np.argmax(probabilities, axis=-1).astype(np.uint8)
    return mask, probabilities


def make_color_mask(mask: np.ndarray) -> Image.Image:
    # Index 0 is treated as background; subsequent indexes get distinct colors.
    palette = np.array(
        [
            [18, 24, 32],      # background
            [255, 80, 75],  # class 1
            [255, 190, 55],    # class 2
            [50, 190, 235],    # class 3
            [160, 105, 235],   # class 4
            [70, 195, 130],    # class 5+
        ],
        dtype=np.uint8,
    )
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for label in np.unique(mask):
        color = palette[int(label)] if int(label) < len(palette) else palette[-1]
        rgb[mask == label] = color
    return Image.fromarray(rgb, mode="RGB")


def make_overlay(original: Image.Image, color_mask: Image.Image, alpha: float) -> Image.Image:
    base = original.convert("RGB")
    colored = color_mask.resize(base.size, Image.Resampling.NEAREST)
    return Image.blend(base, colored, alpha)


def image_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def show_home() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Computer Vision • Quality Inspection</div>
          <h1>AI-Powered Steel Defect Detection</h1>
          <p>Inspect steel surfaces using your trained U-Net segmentation model. Upload an image,
          generate a defect mask, review the overlay, and export the result.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.subheader("Application overview")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="metric-card"><div class="metric-label">Input</div><div class="metric-value">Steel image</div><div class="muted">JPG, JPEG or PNG</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><div class="metric-label">AI model</div><div class="metric-value">U-Net</div><div class="muted">Semantic segmentation</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><div class="metric-label">Output</div><div class="metric-value">Defect mask</div><div class="muted">Mask, overlay and area summary</div></div>', unsafe_allow_html=True)

    st.markdown("### Workflow")
    st.write("1. Choose **Defect Detection** from the sidebar.")
    st.write("2. Upload a steel surface image.")
    st.write("3. Run prediction with your trained model.")
    st.write("4. Review the original image, predicted mask and overlay, then download the results.")


def show_detection(model_path: str, threshold: float, overlay_alpha: float, normalize: bool, fallback_size: int) -> None:
    st.markdown("## Steel surface inspection")
    st.caption("Upload one image to generate a segmentation result with your trained model.")

    uploaded = st.file_uploader(
        "Upload a steel surface image",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=False,
        help="Use an image similar to the images used to train your model.",
    )

    if uploaded is None:
        st.info("Upload a JPG or PNG image to begin.")
        return

    try:
        original = Image.open(uploaded).convert("RGB")
    except Exception as exc:
        st.error(f"The uploaded file could not be opened as an image: {exc}")
        return

    st.markdown('<div class="section-title">Input image</div>', unsafe_allow_html=True)
    st.image(original, caption=f"Uploaded image • {original.width} × {original.height}px", use_container_width=True)

    if not model_path:
        st.warning(
            "No trained model file was found. Add your trained `.keras` or `.h5` file, "
            "then enter its path in the sidebar. This app does not generate sample or fake predictions."
        )
        return
    if not Path(model_path).is_file():
        st.error(f"Model file not found: `{model_path}`. Check the path in the sidebar.")
        return

    if st.button("Run Defect Detection", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading model and analyzing the image..."):
                model = load_keras_model(model_path)
                input_size = get_model_input_size(model, fallback_size)
                model_input = prepare_image(original, input_size, normalize)
                raw_prediction = model.predict(model_input, verbose=0)
                mask, score_map = prediction_to_mask(raw_prediction, threshold)

                mask_image = Image.fromarray(mask.astype(np.uint8), mode="L")
                mask_resized = mask_image.resize(original.size, Image.Resampling.NEAREST)
                mask_array = np.asarray(mask_resized, dtype=np.uint8)
                color_mask = make_color_mask(mask_array)
                overlay = make_overlay(original, color_mask, overlay_alpha)

            st.success("Prediction completed.")
            tab_result, tab_mask, tab_overlay = st.tabs(["Result comparison", "Defect mask", "Overlay"])
            with tab_result:
                left, right = st.columns(2)
                with left:
                    st.image(original, caption="Original image", use_container_width=True)
                with right:
                    st.image(color_mask, caption="Predicted segmentation mask", use_container_width=True)
            with tab_mask:
                st.image(color_mask, caption="Color-coded prediction mask", use_container_width=True)
            with tab_overlay:
                st.image(overlay, caption="Defect regions overlaid on original image", use_container_width=True)

            total_pixels = int(mask_array.size)
            labels, counts = np.unique(mask_array, return_counts=True)
            foreground_pixels = int(mask_array[mask_array > 0].size)
            defect_percent = (foreground_pixels / total_pixels * 100.0) if total_pixels else 0.0

            st.markdown("### Detection summary")
            m1, m2, m3 = st.columns(3)
            m1.metric("Detected classes", int(np.sum(labels > 0)))
            m2.metric("Defect pixels", f"{foreground_pixels:,}")
            m3.metric("Image area marked", f"{defect_percent:.2f}%")

            rows = []
            for label, count in zip(labels.tolist(), counts.tolist()):
                if int(label) == 0:
                    continue
                rows.append(
                    {
                        "Predicted label": f"Class {int(label)}",
                        "Pixels": f"{int(count):,}",
                        "Image area": f"{(int(count) / total_pixels * 100.0):.2f}%",
                    }
                )
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.info("The predicted mask contains no foreground defect pixels at the selected threshold.")

            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download defect mask (PNG)",
                    data=image_bytes(mask_resized, "PNG"),
                    file_name="steel_defect_mask.png",
                    mime="image/png",
                    use_container_width=True,
                )
            with d2:
                st.download_button(
                    "Download overlay (PNG)",
                    data=image_bytes(overlay, "PNG"),
                    file_name="steel_defect_overlay.png",
                    mime="image/png",
                    use_container_width=True,
                )

            if score_map is not None and score_map.ndim == 2:
                st.caption("For a single-channel model, the selected threshold is applied to its predicted probability map.")
            st.caption(
                "Class numbers are shown as Class 1, Class 2, etc. Replace these labels with your dataset's "
                "official defect names once those names are confirmed."
            )
        except Exception as exc:
            st.error("Prediction could not be completed.")
            st.exception(exc)
            st.info(
                "Check that the model file is the trained segmentation model and that its input preprocessing "
                "matches the preprocessing used during training. If your model uses custom layers, its Python "
                "definitions must be available when loading it."
            )


def main() -> None:
    st.sidebar.title("🏭 Steel Defect AI")
    st.sidebar.caption("Deep-learning surface inspection")
    page = st.sidebar.radio("Navigation", ["Home", "Defect Detection", "About Project"])

    detected_model = find_default_model()
    default_model_path = str(detected_model) if detected_model else ""

    with st.sidebar.expander("Model settings", expanded=(not bool(default_model_path))):
        model_path = st.text_input(
            "Trained model path",
            value=default_model_path,
            placeholder="models/best_model.keras",
            help="Path to your trained Keras model. Use an absolute path or a path relative to this app.py file.",
        ).strip()
        threshold = st.slider("Binary mask threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
        overlay_alpha = st.slider("Overlay opacity", min_value=0.10, max_value=0.90, value=0.45, step=0.05)
        fallback_size = st.selectbox("Fallback image size", [128, 160, 224, 256, 320, 384, 512], index=3)
        normalize = st.checkbox("Normalize input to 0–1", value=True, help="Keep enabled if training images were divided by 255.")

    if model_path and Path(model_path).is_file():
        st.sidebar.success("Model file path found")
    elif model_path:
        st.sidebar.warning("Model path not found")
    else:
        st.sidebar.info("Add your trained model to enable prediction")

    st.sidebar.markdown("---")
    st.sidebar.caption("Steel Defect Detection • U-Net segmentation")

    if page == "Home":
        show_home()
    elif page == "Defect Detection":
        show_detection(model_path, threshold, overlay_alpha, normalize, int(fallback_size))
    else:
        st.markdown("## About this project")
        st.write(
            "This application provides a Streamlit interface for a steel surface defect segmentation model. "
            "The model is expected to take an image tensor and return a dense pixel-wise segmentation map."
        )
        st.markdown("### Current capabilities")
        st.write("- Steel image upload (PNG/JPG)")
        st.write("- Keras `.keras` and `.h5` model loading")
        st.write("- Binary or multi-class segmentation output")
        st.write("- Original image, color mask and overlay visualization")
        st.write("- Per-class pixel counts and downloadable PNG results")
        st.warning(
            "The class names, input normalization, image size and output interpretation must match your "
            "training code. The app currently uses generic Class 1, Class 2 labels because the official "
            "class-name mapping has not yet been provided."
        )


if __name__ == "__main__":
    main()
