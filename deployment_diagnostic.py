import subprocess
import sys
import threading
from pathlib import Path

import av
import cv2
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "drowsiness_model.keras"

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

st.title("Deployment startup diagnostic")
st.write(f"Model file exists: {MODEL_PATH.is_file()}")

all_passed = True
for label, code in CHECKS:
    st.subheader(label)
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    st.write(f"Exit code: {result.returncode}")
    if result.stdout:
        st.code(result.stdout)
    if result.stderr:
        st.code(result.stderr)
    if result.returncode != 0:
        st.error(f"{label} failed; later checks were skipped.")
        all_passed = False
        break

if all_passed:
    st.subheader("Main Streamlit process")

    import tensorflow as tf
    from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
    from src.drowsiness_detector import DrowsinessMonitor, process_frame
    from src.eye_detection import load_cascades

    st.write(f"TensorFlow version: {tf.__version__}")
    st.write(f"OpenCV: {cv2.__version__}; PyAV: {av.__version__}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    face_cascade, eye_cascade = load_cascades()
    monitor = DrowsinessMonitor()
    st.success("Model and cascades loaded in the Streamlit process.")
    st.write(f"Monitor status: {monitor.update(False)[0]}")
    st.write(f"Frame processor imported: {process_frame.__name__}")

    class DiagnosticProcessor(VideoProcessorBase):
        def __init__(self):
            self.monitor = DrowsinessMonitor()
            self.lock = threading.Lock()
            self.frames_processed = 0
            self.status = "WAITING FOR VIDEO"

        def recv(self, frame):
            image = frame.to_ndarray(format="bgr24")
            annotated, status = process_frame(
                image,
                model,
                face_cascade,
                eye_cascade,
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
            with self.lock:
                self.frames_processed += 1
                self.status = status
            return av.VideoFrame.from_ndarray(
                annotated,
                format="bgr24",
            )

        def get_state(self):
            with self.lock:
                return self.frames_processed, self.status

    st.subheader("WebRTC component")
    ctx = webrtc_streamer(
        key="deployment-diagnostic",
        video_processor_factory=DiagnosticProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        },
    )

    @st.fragment(run_every=0.5)
    def show_processor_state():
        if not ctx.state.playing or ctx.video_processor is None:
            st.info("Start the camera to check server-side frame processing.")
            return
        count, status = ctx.video_processor.get_state()
        st.success(f"Processed frames: {count} | Detection status: {status}")

    show_processor_state()
