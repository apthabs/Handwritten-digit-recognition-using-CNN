import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="Handwritten Digit & Number Recognition",
    page_icon="✍️",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("digit_cnn.keras")


def make_binary_ink(image):
    """Return a binary image where handwritten ink is white (255)."""
    gray = np.array(image.convert("L"))
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Detect whether the page/canvas background is light or dark.
    border = np.concatenate([
        gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
    ])
    if np.mean(border) > 127:
        ink = 255 - gray
    else:
        ink = gray.copy()

    # Otsu thresholding separates the writing from the background.
    _, binary = cv2.threshold(
        ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary


def segment_digits(image):
    """
    Find separate handwritten digit components from left to right.
    Works best when digits do not touch each other.
    """
    binary = make_binary_ink(image)

    # Remove tiny isolated noise.
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    components = []
    image_height, image_width = binary.shape

    for i in range(1, count):  # Skip background component 0.
        x, y, w, h, area = stats[i]

        # Ignore tiny specks/noise. Threshold is relative to image size.
        if area < max(8, int(image_height * image_width * 0.00008)):
            continue
        if w < 2 or h < 3:
            continue

        components.append((x, y, w, h, area))

    if not components:
        raise ValueError(
            "No handwritten digit was detected. Please write darker and more clearly."
        )

    # Reading order for a normal horizontal number.
    components.sort(key=lambda item: item[0])

    # Create one MNIST-like 28x28 image for each detected component.
    digit_images = []
    for x, y, w, h, area in components:
        crop = binary[y:y+h, x:x+w]

        # Add a small border so strokes do not touch the edge.
        crop = cv2.copyMakeBorder(
            crop, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0
        )

        # Fit the digit into a 20x20 area while preserving aspect ratio.
        height, width = crop.shape
        scale = 20.0 / max(height, width)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        resized = cv2.resize(
            crop, (new_width, new_height), interpolation=cv2.INTER_AREA
        )

        canvas = np.zeros((28, 28), dtype=np.uint8)
        x_offset = (28 - new_width) // 2
        y_offset = (28 - new_height) // 2
        canvas[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized

        digit_images.append(canvas)

    return digit_images


def predict_number(image, model):
    digit_images = segment_digits(image)
    batch = np.stack(digit_images).astype("float32") / 255.0
    batch = batch[..., np.newaxis]

    probabilities = model.predict(batch, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    confidences = np.max(probabilities, axis=1) * 100

    recognized_number = "".join(str(int(d)) for d in predictions)
    return recognized_number, digit_images, predictions, confidences


st.title("✍️ Handwritten Digit & Number Recognition")
st.write(
    "Draw or upload a handwritten number. The CNN recognizes each digit "
    "and joins the predictions from left to right."
)

try:
    model = load_model()
except Exception:
    st.error("Trained model not found. Run `python train_model.py` first.")
    st.stop()

mode = st.radio(
    "Choose input method",
    ["Draw a number", "Upload an image"],
    horizontal=True
)

input_image = None

if mode == "Draw a number":
    st.write("Write digits from left to right. Leave a small gap between digits.")
    canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 0)",
    stroke_width=15,
    stroke_color="#000000",
    background_color="#FFFFFF",
    height=180,
    width=560,
    drawing_mode="freedraw",
    key="number_canvas",
    return_image_data=True
)

    if canvas_result.image_data is not None:
        rgba = canvas_result.image_data.astype("uint8")
        if np.any(rgba[:, :, 3] > 0):
            input_image = Image.fromarray(rgba, "RGBA").convert("RGB")

else:
    uploaded_file = st.file_uploader(
        "Upload an image containing handwritten digits",
        type=["png", "jpg", "jpeg"]
    )
    if uploaded_file is not None:
        input_image = Image.open(uploaded_file).convert("RGB")
        st.image(input_image, caption="Uploaded image", use_container_width=True)

if input_image is not None:
    if st.button("Recognize Number", type="primary"):
        try:
            number, digit_images, predictions, confidences = predict_number(
                input_image, model
            )

            st.success(f"Recognized number: {number}")
            st.subheader("Detected digits")

            cols = st.columns(min(len(digit_images), 6))
            for index, digit_image in enumerate(digit_images):
                with cols[index % len(cols)]:
                    st.image(
                        digit_image,
                        caption=f"Digit {index + 1}: {int(predictions[index])}",
                        width=75
                    )
                    st.caption(f"{confidences[index]:.1f}%")

            st.info(
                "The number is created by reading the detected digit regions "
                "from left to right."
            )
            st.caption(
                "Confidence is the model's estimated probability for each "
                "digit, not a guarantee of correctness."
            )

        except Exception as error:
            st.error(str(error))

st.divider()
st.subheader("Tips for better results")
st.markdown(
    "- Write one number horizontally, from left to right.\n"
    "- Leave a small gap between neighboring digits.\n"
    "- Use dark, clear strokes on a plain background.\n"
    "- Upload an image containing one row of digits.\n"
    "- Touching or overlapping digits may be detected as one component "
    "and can be misread."
)
st.caption("Academic project | CNN trained on the MNIST dataset")
