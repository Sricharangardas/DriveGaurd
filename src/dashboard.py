"""Local Streamlit dashboard with OpenCV webcam input and SQLite history."""

import time

import cv2
import pandas as pd
import streamlit as st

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


def _finish_camera_session(session: dict) -> None:
    """Release local camera/model resources and finish the stored session."""
    camera = session.get("camera")
    if camera is not None:
        camera.release()
    monitor = session.get("monitor")
    if monitor is not None:
        monitor.close()
    session_id = session.get("session_id")
    if session_id is not None:
        metrics = session.get("metrics", {})
        finish_session(
            session_id,
            int(metrics.get("frame_count", 0)),
            metrics.get("average_ear"),
            metrics.get("minimum_ear"),
        )


def _start_camera_session() -> tuple[dict | None, str | None]:
    """Open the default Windows webcam and prepare a local monitoring session."""
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        return None, (
            "Could not open camera 0. Close other camera apps, check Windows camera "
            "permissions, or try camera index 1."
        )
    try:
        monitor = DriverMonitor()
        session_id = start_session()
    except Exception:
        camera.release()
        raise
    return {
        "camera": camera,
        "monitor": monitor,
        "session_id": session_id,
        "started_monotonic": time.monotonic(),
        "metrics": {"face_detected": False, "eye_status": "WAITING", "frame_count": 0},
        "last_error": None,
    }, None


st.set_page_config(page_title="DriveGuard AI", page_icon="🚗", layout="wide")
initialize_database()
st.title("DriveGuard AI")
st.caption("Local driver drowsiness prototype · Webcam frames are processed on this computer")
st.warning("Prototype only. Do not use this app as a certified safety system or while driving.")
st.markdown(
    "The camera opens directly on this computer through OpenCV. Close other camera apps "
    "before starting; browser camera permissions and WebRTC are not used."
)

if "camera_session" not in st.session_state:
    st.session_state.camera_session = None
if "camera_error" not in st.session_state:
    st.session_state.camera_error = None

if st.session_state.camera_session is None:
    if st.button("START CAMERA", type="primary"):
        try:
            session, error = _start_camera_session()
            st.session_state.camera_session = session
            st.session_state.camera_error = error
        except Exception as error:
            st.session_state.camera_session = None
            st.session_state.camera_error = f"Could not start monitoring: {error}"
        st.rerun()
else:
    if st.button("STOP CAMERA", type="primary"):
        _finish_camera_session(st.session_state.camera_session)
        st.session_state.camera_session = None
        st.session_state.camera_error = None
        st.rerun()

if st.session_state.camera_error:
    st.error(st.session_state.camera_error)


@st.fragment(run_every=0.15)
def live_monitoring() -> None:
    session = st.session_state.camera_session
    if session is None:
        st.info("Camera is stopped. Press START CAMERA to begin a monitoring session.")
        return

    ok, frame = session["camera"].read()
    if not ok:
        session["last_error"] = "The webcam opened, but a frame could not be read."
        st.error(session["last_error"])
        return

    try:
        # Mirror the camera pixels before annotation so the preview feels natural
        # while landmark overlays and status text remain readable.
        mirrored_frame = cv2.flip(frame, 1)
        annotated, metrics, events = session["monitor"].process_frame(mirrored_frame)
    except Exception as error:
        session["last_error"] = f"Frame processing failed: {error}"
        st.error(session["last_error"])
        return

    metrics["duration_seconds"] = time.monotonic() - session["started_monotonic"]
    session["metrics"] = metrics
    for event in events:
        try:
            record_event(
                session["session_id"],
                event["event_type"],
                float(event["value"]),
                event["details"],
            )
        except Exception as error:
            session["last_error"] = f"Could not save event: {error}"

    preview = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    st.image(preview, channels="RGB", width="stretch")

    status = "DROWSY" if metrics.get("drowsy") else "ALERT"
    if not metrics.get("face_detected"):
        status = "NO FACE"
    columns = st.columns(4)
    columns[0].metric("Driver status", status)
    columns[1].metric("Eye status", metrics.get("eye_status", "WAITING"))
    ear = metrics.get("ear")
    columns[2].metric("EAR", "—" if ear is None else f"{ear:.3f}")
    columns[3].metric("Monitoring duration", _format_duration(metrics.get("duration_seconds", 0)))

    columns = st.columns(4)
    columns[0].metric("Drowsiness alerts", int(metrics.get("alert_count", 0)))
    columns[1].metric("Yawn count", int(metrics.get("yawn_count", 0)))
    columns[2].metric("Yawn indicator", metrics.get("yawn_status", "WAITING"))
    pitch = metrics.get("pitch")
    columns[3].metric(
        "Head posture",
        "DOWN" if metrics.get("head_down") else "Normal",
        help="Approximate head pitch" if pitch is None else f"Estimated pitch: {pitch:.1f} degrees",
    )
    st.caption(f"Session ID: {session['session_id']} · Frames processed: {metrics.get('frame_count', 0)}")
    if session.get("last_error"):
        st.error(session["last_error"])


live_monitoring()


@st.fragment(run_every=2)
def session_history() -> None:
    st.subheader("Session history")
    sessions = pd.DataFrame(list_sessions(limit=25))
    if sessions.empty:
        st.caption("No completed sessions have been saved yet.")
    else:
        display_columns = [
            "session_id", "started_at", "ended_at", "duration_seconds",
            "alert_count", "yawn_count", "frame_count", "average_ear", "minimum_ear",
        ]
        st.dataframe(sessions[display_columns], width="stretch", hide_index=True)
        chart_data = sessions.head(12).set_index("session_id")[["alert_count", "yawn_count"]]
        st.bar_chart(chart_data)

    st.subheader("Recent events")
    events = pd.DataFrame(list_events(limit=50))
    if events.empty:
        st.caption("No alert or yawn events recorded yet.")
    else:
        st.dataframe(events, width="stretch", hide_index=True)


session_history()
st.caption(f"Local SQLite database: {DEFAULT_DB_PATH}")
