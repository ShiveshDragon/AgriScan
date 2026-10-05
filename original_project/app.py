import os
import tempfile
from collections import Counter

import gdown
import imageio
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = "best.pt"

# Add GDRIVE_FILE_ID in Streamlit Cloud:
# Settings -> Secrets
# GDRIVE_FILE_ID = "your_google_drive_file_id"

DISEASE_INFO = {
    "Apple Scab Leaf": "Fungal disease associated with dark scabby lesions on leaves.",
    "Apple rust leaf": "Rust disease associated with orange/yellow spotting on apple leaves.",
    "Corn leaf blight": "Leaf blight disease producing lesions on corn leaves.",
    "Corn Gray leaf spot": "Gray/brown lesions commonly developing along corn leaf veins.",
    "Potato leaf early blight": "Early blight commonly produces dark lesions on potato leaves.",
    "Potato leaf late blight": "Late blight can produce dark, water-soaked lesions and can spread rapidly.",
    "Tomato leaf bacterial spot": "Bacterial spot can produce small dark lesions on tomato leaves.",
    "Tomato leaf late blight": "Late blight can cause dark lesions and rapid tissue damage.",
    "Tomato mold leaf": "Leaf mold can appear as pale areas on the upper leaf surface with mold growth underneath.",
    "Tomato leaf mosaic virus": "Mosaic virus can cause mottled light and dark green patterns.",
}


@st.cache_resource(show_spinner=False)
def load_model():
    if not os.path.exists(MODEL_PATH):
        file_id = st.secrets["GDRIVE_FILE_ID"]
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, MODEL_PATH, quiet=False)

    return YOLO(MODEL_PATH)


def run_image_detection(model, image, conf_threshold):
    image_array = np.array(image)
    results = model.predict(
        image_array,
        conf=conf_threshold,
        verbose=False
    )

    result = results[0]

    # Ultralytics plot() returns BGR; convert to RGB.
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1]

    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = model.names[class_id]
        confidence = float(box.conf[0])

        detections.append({
            "class": class_name,
            "confidence": confidence
        })

    return Image.fromarray(annotated_rgb), detections


def run_video_detection(model, video_path, conf_threshold):
    reader = imageio.get_reader(video_path)
    fps = reader.get_meta_data().get("fps", 25)

    frames = []
    all_detections = []

    MAX_FRAMES = 50

    progress = st.progress(0, text="Processing video frames...")

    for frame_count, frame in enumerate(reader):
        if frame_count >= MAX_FRAMES:
            break

        try:
            results = model.track(
                frame,
                persist=True,
                conf=conf_threshold,
                verbose=False
            )
        except Exception:
            results = model.predict(
                frame,
                conf=conf_threshold,
                verbose=False
            )

        annotated_bgr = results[0].plot()
        annotated_rgb = annotated_bgr[:, :, ::-1]

        frame_img = Image.fromarray(annotated_rgb).resize((640, 360))
        frames.append(frame_img)

        for box in results[0].boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            all_detections.append({
                "class": class_name,
                "confidence": confidence
            })

        progress.progress(
            (frame_count + 1) / MAX_FRAMES,
            text=f"Processing frame {frame_count + 1}/{MAX_FRAMES}..."
        )

    reader.close()
    progress.empty()

    output_path = video_path.rsplit(".", 1)[0] + "_detected.gif"

    if frames:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=int(1000 / fps)
        )

    return output_path, all_detections


# ============================================================
# UI
# ============================================================

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Plant Disease Detection")
st.write(
    "Upload a plant leaf image or video to detect plant species and "
    "disease classes using YOLOv8."
)

with st.sidebar:
    st.header("Settings")

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=1.00,
        value=0.50,
        step=0.05
    )

try:
    model = load_model()
    st.success("Model loaded successfully.")
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

tab_image, tab_video = st.tabs(
    ["📷 Image Detection", "🎥 Video Detection"]
)

# ============================================================
# IMAGE
# ============================================================

with tab_image:
    uploaded_image = st.file_uploader(
        "Upload a leaf image",
        type=["jpg", "jpeg", "png"],
        key="image_upload"
    )

    if uploaded_image:
        image = Image.open(uploaded_image).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(image, use_container_width=True)

        with st.spinner("Running detection..."):
            annotated_image, detections = run_image_detection(
                model,
                image,
                conf_threshold
            )

        with col2:
            st.subheader("Detection Results")
            st.image(annotated_image, use_container_width=True)

        if detections:
            st.subheader(f"Found {len(detections)} detection(s)")

            for detection in detections:
                disease = detection["class"]
                confidence = detection["confidence"] * 100
                info = DISEASE_INFO.get(
                    disease,
                    "Detected class from the trained dataset."
                )

                with st.expander(
                    f"{disease} — {confidence:.1f}% confidence"
                ):
                    st.write(info)
        else:
            st.info(
                "No detections found. Try lowering the confidence threshold."
            )

# ============================================================
# VIDEO
# ============================================================

with tab_video:
    uploaded_video = st.file_uploader(
        "Upload a plant video",
        type=["mp4", "mov", "avi"],
        key="video_upload"
    )

    if uploaded_video:
        suffix = os.path.splitext(uploaded_video.name)[1] or ".mp4"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as tmp:
            tmp.write(uploaded_video.read())
            video_path = tmp.name

        st.video(video_path)

        if st.button(
            "Run Detection on Video",
            type="primary"
        ):
            try:
                with st.spinner("Analyzing video..."):
                    output_path, detections = run_video_detection(
                        model,
                        video_path,
                        conf_threshold
                    )

                st.success("Video processing complete!")

                if os.path.exists(output_path):
                    st.image(
                        output_path,
                        caption="Detected frames"
                    )

                if detections:
                    st.subheader("Detection Summary")

                    counts = Counter(
                        item["class"]
                        for item in detections
                    )

                    for cls, count in counts.most_common():
                        confidences = [
                            item["confidence"]
                            for item in detections
                            if item["class"] == cls
                        ]

                        avg_confidence = (
                            sum(confidences) / len(confidences) * 100
                        )

                        st.write(
                            f"**{cls}** — {count} detection(s), "
                            f"average confidence "
                            f"{avg_confidence:.1f}%"
                        )
                else:
                    st.info("No detections found in the video.")

            except Exception as e:
                st.error(f"Video processing failed: {e}")

        # Remove temporary input after processing.
        try:
            os.unlink(video_path)
        except OSError:
            pass
