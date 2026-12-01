import threading
import time
from functools import partial
from pathlib import Path

import av
import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "drowsiness_model.keras"
ALERT_PATH = ROOT / "assets" / "alert.wav"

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


def render_diagnostic():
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
            self.lock = threading.Lock()
            self.status = "WAITING FOR CAMERA"
            self.duration = 0.0
            self.alert_count = 0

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
            duration = 0.0
            if self.monitor.closed_since is not None:
                duration = time.monotonic() - self.monitor.closed_since
            with self.lock:
                self.alert_count = self.monitor.alert_count
                self.status = status
                self.duration = duration
            return av.VideoFrame.from_ndarray(
                annotated,
                format="bgr24",
            )

        def get_state(self):
            with self.lock:
                return self.status, self.duration, self.alert_count

    st.subheader("WebRTC component")
    print("Diagnostic: creating WebRTC component", flush=True)
    ctx = webrtc_streamer(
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

    status_area = st.empty()
    duration_area = st.empty()
    alert_area = st.empty()

    @st.fragment(run_every=0.5)
    def update_status():
        if not ctx.state.playing or ctx.video_processor is None:
            status_area.info("Start the camera to begin monitoring.")
            duration_area.empty()
            return
        status, duration, alert_count = ctx.video_processor.get_state()
        if status == "DROWSINESS DETECTED":
            status_area.error("DROWSINESS ALERT")
        elif status == "EYES CLOSED":
            status_area.warning("Eyes closed")
        elif status == "NO EYES DETECTED":
            status_area.warning("Eyes not detected")
        else:
            status_area.success("NORMAL - Driver alert")
        duration_area.metric("Continuous eye closure", f"{duration:.1f} seconds")

        if "last_alert_count" not in st.session_state:
            st.session_state.last_alert_count = 0
        processor_id = id(ctx.video_processor)
        if st.session_state.get("alert_processor_id") != processor_id:
            st.session_state.alert_processor_id = processor_id
            st.session_state.last_alert_count = 0
        if alert_count > st.session_state.last_alert_count:
            st.session_state.last_alert_count = alert_count
            if ALERT_PATH.exists():
                alert_area.audio(
                    ALERT_PATH.read_bytes(),
                    format="audio/wav",
                    autoplay=True,
                )

    update_status()
    print("Diagnostic: status fragment initialized", flush=True)


render_diagnostic()
