"""Day 3: warn when smoothed eye closure lasts longer than a set duration."""

from collections import deque
from pathlib import Path
import threading
import time
import winsound

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "face_landmarker.task"

LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
EAR_THRESHOLD = 0.21
SMOOTHING_FRAMES = 5
CLOSED_EYE_SECONDS = 2.0


class ClosureMonitor:
    """Track one continuous eye-closure episode and issue one alert per episode."""

    def __init__(self, threshold_seconds: float) -> None:
        self.threshold_seconds = threshold_seconds
        self.closed_since = None
        self.alarmed_this_closure = False
        self.alert_count = 0

    def update(self, eyes_closed: bool, now: float) -> tuple[float, bool, bool]:
        """Return (closed duration, drowsy state, whether to sound a new alarm)."""
        if not eyes_closed:
            self.reset()
            return 0.0, False, False

        if self.closed_since is None:
            self.closed_since = now
        closed_seconds = max(0.0, now - self.closed_since)
        drowsy = closed_seconds >= self.threshold_seconds
        new_alert = drowsy and not self.alarmed_this_closure
        if new_alert:
            self.alarmed_this_closure = True
            self.alert_count += 1
        return closed_seconds, drowsy, new_alert

    def reset(self) -> None:
        """Clear timing and re-arm the next closure episode."""
        self.closed_since = None
        self.alarmed_this_closure = False


def eye_aspect_ratio(points: np.ndarray) -> float:
    """Return the eye aspect ratio from six ordered 2D eye contour points."""
    if points.shape != (6, 2):
        raise ValueError("EAR calculation needs exactly six (x, y) points.")
    vertical_a = np.linalg.norm(points[1] - points[5])
    vertical_b = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])
    if horizontal == 0:
        return 0.0
    return float((vertical_a + vertical_b) / (2.0 * horizontal))


def landmark_points(landmarks, indices, width: int, height: int) -> np.ndarray:
    """Convert normalized landmark coordinates to pixel coordinates."""
    return np.array(
        [[landmarks[i].x * width, landmarks[i].y * height] for i in indices],
        dtype=np.float32,
    )


def play_alarm() -> None:
    """Play a short Windows tone without blocking camera frame processing."""
    try:
        winsound.Beep(1200, 700)
    except RuntimeError:
        # Some audio configurations do not support the generated system tone.
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file missing: {MODEL_PATH}\n"
            "Download it with the PowerShell command in README.md."
        )

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera 0. Run webcam_test.py and check camera permissions.")

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    ear_history = deque(maxlen=SMOOTHING_FRAMES)
    start = time.monotonic()
    previous_timestamp_ms = -1
    closure_monitor = ClosureMonitor(CLOSED_EYE_SECONDS)

    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            print("Drowsiness monitor running. Press Q in the video window to quit.")
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("The webcam stopped returning frames.")

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = max(int((time.monotonic() - start) * 1000), previous_timestamp_ms + 1)
                previous_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                height, width = frame.shape[:2]
                now = time.monotonic()
                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    left = landmark_points(landmarks, LEFT_EYE, width, height)
                    right = landmark_points(landmarks, RIGHT_EYE, width, height)
                    ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0
                    ear_history.append(ear)
                    smooth_ear = float(np.mean(ear_history))
                    eyes_closed = smooth_ear < EAR_THRESHOLD
                    closed_seconds, drowsy, new_alert = closure_monitor.update(eyes_closed, now)
                    if new_alert:
                        threading.Thread(target=play_alarm, daemon=True).start()

                    color = (0, 0, 255) if drowsy else (0, 220, 80)
                    eye_status = "CLOSED" if eyes_closed else "OPEN"
                    for point in np.vstack((left, right)):
                        cv2.circle(frame, (int(point[0]), int(point[1])), 3, color, -1)

                    cv2.putText(frame, f"EAR: {smooth_ear:.3f} | Eyes: {eye_status}", (15, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                    cv2.putText(frame, f"Closure: {closed_seconds:.1f}s / {CLOSED_EYE_SECONDS:.1f}s",
                                (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
                    cv2.putText(frame, f"Drowsiness alerts: {closure_monitor.alert_count}", (15, 85),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
                    if drowsy:
                        cv2.rectangle(frame, (0, height - 65), (width, height), (0, 0, 210), -1)
                        cv2.putText(frame, "DROWSY - PLEASE TAKE A BREAK", (15, height - 23),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                else:
                    ear_history.clear()
                    closure_monitor.reset()
                    cv2.putText(frame, "No face detected", (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (0, 0, 255), 2)

                cv2.imshow("DriveGuard - Drowsiness Monitor (press Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
