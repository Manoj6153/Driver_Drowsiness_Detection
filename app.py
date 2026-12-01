
from pathlib import Path
from functools import partial

import av
import cv2
import streamlit as st

from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
)

from src.drowsiness_detector import DrowsinessMonitor, process_frame
from src.eye_detection import load_cascades

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "drowsiness_model.keras"


st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)


@st.cache_resource
def load_resources():
    import tensorflow as tf

    model = tf.keras.models.load_model(
        MODEL_PATH, compile=False
    )
    face_cascade, eye_cascade = load_cascades()
    return model, face_cascade, eye_cascade


class RealtimeProcessor(VideoProcessorBase):

    def __init__(
        self, model, face_cascade, eye_cascade, threshold
    ):
        self.model = model
        self.face_cascade = face_cascade
        self.eye_cascade = eye_cascade

        self.monitor = DrowsinessMonitor(threshold)

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        annotated, _ = process_frame(
            image,
            self.model,
            self.face_cascade,
            self.eye_cascade,
            self.monitor,
            alert=None
        )

        return av.VideoFrame.from_ndarray(
            annotated, format="bgr24"
        )


st.title("🚗 Driver Drowsiness Detection")
st.caption(
    "Real-time eye monitoring using CNN and OpenCV"
)

st.sidebar.header("Settings")

threshold = st.sidebar.slider(
    "Drowsiness threshold (seconds)",
    1.0, 5.0, 2.0, 0.5
)

st.sidebar.info(
    "A visual warning appears after the selected closure duration "
    "and remains until the eyes reopen. Automatic audio alerts are off."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found in models/")
    st.stop()

try:
    model, face_cascade, eye_cascade = load_resources()
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()

st.subheader("Live Webcam Monitoring")

webrtc_streamer(
    key="driver-drowsiness",
    video_processor_factory=partial(
        RealtimeProcessor,
        model=model,
        face_cascade=face_cascade,
        eye_cascade=eye_cascade,
        threshold=threshold
    ),
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True,
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    }
)

st.info("Start the camera; detection status is displayed on the video.")

st.divider()

st.caption(
    "Educational project only. Not a certified automotive "
    "safety system."
)
