from functools import partial
from pathlib import Path

import av
import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "drowsiness_model.keras"

print("Diagnostic: Python imports complete", flush=True)


@st.cache_resource
def load_main_process_resources():
    print("Diagnostic: importing TensorFlow", flush=True)
    import tensorflow as tf
    from src.eye_detection import load_cascades

    print("Diagnostic: loading model", flush=True)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("Diagnostic: model loaded; loading cascades", flush=True)
    face_cascade, eye_cascade = load_cascades()
    print("Diagnostic: cascades loaded", flush=True)
    return tf, model, face_cascade, eye_cascade


st.title("Deployment startup diagnostic")
st.write(f"Model file exists: {MODEL_PATH.is_file()}")
st.subheader("Main Streamlit process")

print("Diagnostic: importing application modules", flush=True)
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
from src.drowsiness_detector import DrowsinessMonitor, process_frame

print("Diagnostic: loading cached resources", flush=True)
tf, model, face_cascade, eye_cascade = load_main_process_resources()
print("Diagnostic: cached resources ready", flush=True)
st.write(f"TensorFlow version: {tf.__version__}")
st.write(f"OpenCV: {cv2.__version__}; PyAV: {av.__version__}")
monitor = DrowsinessMonitor()
st.success("Model and cascades loaded in the Streamlit process.")
st.write(f"Monitor status: {monitor.update(False)[0]}")
st.write(f"Frame processor imported: {process_frame.__name__}")


class DiagnosticProcessor(VideoProcessorBase):
    def __init__(self, model, face_cascade, eye_cascade, threshold):
        self.model = model
        self.face_cascade = face_cascade
        self.eye_cascade = eye_cascade
        self.monitor = DrowsinessMonitor(threshold)

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        annotated, status = process_frame(
            image,
            self.model,
            self.face_cascade,
            self.eye_cascade,
            self.monitor,
            alert=None,
        )
        cv2.putText(
            annotated,
            "SERVER PROCESSING",
            (15, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
        )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


st.subheader("WebRTC component")
print("Diagnostic: creating WebRTC component", flush=True)
webrtc_streamer(
    key="driver-drowsiness",
    video_processor_factory=partial(
        DiagnosticProcessor,
        model=model,
        face_cascade=face_cascade,
        eye_cascade=eye_cascade,
        threshold=2.0,
    ),
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    },
)
print("Diagnostic: WebRTC component created", flush=True)
st.info("Start the camera; detection results are displayed on the video.")
