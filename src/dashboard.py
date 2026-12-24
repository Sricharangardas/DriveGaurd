"""Local Streamlit dashboard with browser camera input and SQLite history."""

from threading import Lock
import time

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from src.monitor_engine import DriverMonitor
from src.storage import (
    DEFAULT_DB_PATH,
    finish_session,
    initialize_database,
    list_events,
    list_sessions,
    record_event,
    start_session,
)


def _format_duration(seconds: float) -> str:
    """Format elapsed session seconds as H:MM:SS or M:SS."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"


class DashboardProcessor(VideoProcessorBase):
    """Run DriveGuard frame processing and safely expose current metrics to UI."""

    def __init__(self) -> None:
        self.monitor = DriverMonitor()
        self.lock = Lock()
        self.session_id = None
        self.session_started_monotonic = None
        self.metrics = {
            "face_detected": False,
            "eye_status": "WAITING",
            "ear": None,
            "drowsy": False,
            "alert_count": 0,
            "yawn_count": 0,
            "yawn_status": "WAITING",
            "head_down": False,
            "pitch": None,
            "frame_count": 0,
            "average_ear": None,
            "minimum_ear": None,
        }
        self.last_error = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        """Process one browser webcam frame and return its annotated image."""
        image = frame.to_ndarray(format="bgr24")
        annotated, metrics, events = self.monitor.process_frame(image)
        if self.session_id is None:
            self.session_id = start_session()
            self.session_started_monotonic = time.monotonic()
        metrics["duration_seconds"] = max(0.0, time.monotonic() - self.session_started_monotonic)
        for event in events:
            try:
                record_event(
                    self.session_id,
                    event["event_type"],
                    float(event["value"]),
                    event["details"],
                )
            except Exception as error:  # Keep camera preview alive if storage is unavailable.
                self.last_error = f"Could not save event: {error}"
        with self.lock:
            self.metrics = dict(metrics)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def snapshot(self) -> tuple[dict, str | None, str | None]:
        """Return a thread-safe copy of metrics, session ID, and storage error."""
        with self.lock:
            return dict(self.metrics), self.session_id, self.last_error

    def on_ended(self) -> None:
        """Close the active session and release the MediaPipe model on stop."""
        metrics, session_id, _ = self.snapshot()
        if session_id is not None:
            try:
                frame_count = int(metrics.get("frame_count", 0))
                average_ear = metrics.get("average_ear")
                minimum_ear = metrics.get("minimum_ear")
                finish_session(session_id, frame_count, average_ear, minimum_ear)
            except Exception as error:
                self.last_error = f"Could not close session: {error}"
        self.monitor.close()


st.set_page_config(page_title="DriveGuard AI", page_icon="🚗", layout="wide")
initialize_database()

st.title("DriveGuard AI")
st.caption("Local driver drowsiness prototype · Webcam frames are processed on this computer")
st.warning("Prototype only. Do not use this app as a certified safety system or while driving.")
st.markdown(
    "Click **START** in the camera panel. Your browser may ask for camera permission. "
    "The video and landmark processing stay local when you open this app on localhost."
)

camera_context = webrtc_streamer(
    key="driveguard-live-camera",
    video_processor_factory=DashboardProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)


@st.fragment(run_every=1)
def live_metrics() -> None:
    processor = camera_context.video_processor
    if processor is None:
        st.info("Camera is stopped. Press START in the video panel to begin a monitoring session.")
        return

    metrics, session_id, storage_error = processor.snapshot()
    status = "DROWSY" if metrics.get("drowsy") else "ALERT"
    eye_status = metrics.get("eye_status", "WAITING")
    if not metrics.get("face_detected"):
        status = "NO FACE"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Driver status", status)
    col2.metric("Eye status", eye_status)
    col3.metric("EAR", "—" if metrics.get("ear") is None else f"{metrics['ear']:.3f}")
    col4.metric("Monitoring duration", _format_duration(metrics.get("duration_seconds", 0.0)))
    if session_id:
        st.caption(f"Session ID: {session_id}")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Drowsiness alerts", int(metrics.get("alert_count", 0)))
    col6.metric("Yawn count", int(metrics.get("yawn_count", 0)))
    col7.metric("Yawn indicator", metrics.get("yawn_status", "WAITING"))
    pitch = metrics.get("pitch")
    col8.metric("Head posture", "DOWN" if metrics.get("head_down") else "Normal",
                help="Approximate head pitch" if pitch is None else f"Estimated pitch: {pitch:.1f} degrees")

    if storage_error:
        st.error(storage_error)

    st.subheader("Session history")
    sessions = pd.DataFrame(list_sessions(limit=25))
    if sessions.empty:
        st.caption("No sessions have been saved yet. Start the camera to create the first session.")
    else:
        display_columns = [
            "session_id", "started_at", "ended_at", "duration_seconds",
            "alert_count", "yawn_count", "frame_count", "average_ear", "minimum_ear",
        ]
        st.dataframe(sessions[display_columns], use_container_width=True, hide_index=True)
        chart_data = sessions.head(12).set_index("session_id")[["alert_count", "yawn_count"]]
        st.bar_chart(chart_data)

    st.subheader("Recent events")
    events = pd.DataFrame(list_events(limit=50))
    if events.empty:
        st.caption("No alert or yawn events recorded yet.")
    else:
        st.dataframe(events, use_container_width=True, hide_index=True)


live_metrics()
st.caption(f"Local SQLite database: {DEFAULT_DB_PATH}")
