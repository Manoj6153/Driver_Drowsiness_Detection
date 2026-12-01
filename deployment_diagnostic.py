import subprocess
import sys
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

CHECKS = [
    (
        "TensorFlow import",
        "import tensorflow as tf; print(tf.__version__)",
    ),
    (
        "Model load",
        "import tensorflow as tf; "
        f"tf.keras.models.load_model({str(MODEL_PATH)!r}, compile=False); "
        "print('Model loaded')",
    ),
    (
        "OpenCV import",
        "import cv2; print(cv2.__version__)",
    ),
    (
        "PyAV import",
        "import av; print(av.__version__)",
    ),
    (
        "Combined imports",
        "import av, cv2, tensorflow as tf; "
        "print(tf.__version__, cv2.__version__, av.__version__)",
    ),
    (
        "Application module imports",
        "from src.drowsiness_detector import DrowsinessMonitor, process_frame; "
        "from src.eye_detection import load_cascades; "
        "print('Application modules imported')",
    ),
    (
        "Cascade loading",
        "from src.eye_detection import load_cascades; "
        "face, eyes = load_cascades(); "
        "print(face.empty(), eyes.left.empty(), eyes.right.empty())",
    ),
    (
        "WebRTC import",
        "from streamlit_webrtc import VideoProcessorBase, webrtc_streamer; "
        "print('WebRTC imported')",
    ),
]


@st.cache_data(show_spinner="Running deployment checks...")
def run_subprocess_checks():
    results = []
    for label, code in CHECKS:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        results.append((label, result.returncode, result.stdout, result.stderr))
        if result.returncode != 0:
            break
    return results


@st.cache_resource
def load_main_process_resources():
    import tensorflow as tf
    from src.eye_detection import load_cascades

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    face_cascade, eye_cascade = load_cascades()
    return tf, model, face_cascade, eye_cascade


st.title("Deployment startup diagnostic")
st.write(f"Model file exists: {MODEL_PATH.is_file()}")

results = run_subprocess_checks()
for label, returncode, stdout, stderr in results:
    st.subheader(label)
    st.write(f"Exit code: {returncode}")
    if stdout:
        st.code(stdout)
    if stderr:
        st.code(stderr)
    if returncode != 0:
        st.error(f"{label} failed; later checks were skipped.")

all_passed = bool(results) and all(returncode == 0 for _, returncode, _, _ in results)
if all_passed:
    st.subheader("Main Streamlit process")

    from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
    from src.drowsiness_detector import DrowsinessMonitor, process_frame

    tf, model, face_cascade, eye_cascade = load_main_process_resources()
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
