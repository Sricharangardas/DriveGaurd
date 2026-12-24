"""Shared per-frame face, eye, yawn, and head-pitch monitoring engine."""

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
HEAD_POSE_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)
HEAD_POSE_LANDMARKS = (1, 152, 33, 263, 61, 291)

EAR_THRESHOLD = 0.21
SMOOTHING_FRAMES = 5
CLOSED_EYE_SECONDS = 2.0
MOUTH_OPEN_THRESHOLD = 0.50
YAWN_HOLD_SECONDS = 1.0
HEAD_DOWN_PITCH_DEGREES = -15.0


class ClosureMonitor:
    """Track one continuous eye-closure episode and issue one alert per episode."""

    def __init__(self, threshold_seconds: float) -> None:
        self.threshold_seconds = threshold_seconds
        self.closed_since = None
        self.alarmed_this_closure = False
        self.alert_count = 0

    def update(self, eyes_closed: bool, now: float) -> tuple[float, bool, bool]:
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
        self.closed_since = None
        self.alarmed_this_closure = False


class YawnMonitor:
    """Count mouth-opening episodes that remain above threshold long enough."""

    def __init__(self, mouth_threshold: float, hold_seconds: float) -> None:
        self.mouth_threshold = mouth_threshold
        self.hold_seconds = hold_seconds
        self.opened_since = None
        self.counted_this_episode = False
        self.yawn_count = 0

    def update(self, mouth_ratio: float, now: float) -> tuple[bool, bool]:
        mouth_open = mouth_ratio >= self.mouth_threshold
        if not mouth_open:
            self.opened_since = None
            self.counted_this_episode = False
            return False, False
        if self.opened_since is None:
            self.opened_since = now
        new_yawn = now - self.opened_since >= self.hold_seconds and not self.counted_this_episode
        if new_yawn:
            self.counted_this_episode = True
            self.yawn_count += 1
        return True, new_yawn


def eye_aspect_ratio(points: np.ndarray) -> float:
    """Return EAR from six ordered 2D eye contour points."""
    if points.shape != (6, 2):
        raise ValueError("EAR calculation needs exactly six (x, y) points.")
    vertical_a = np.linalg.norm(points[1] - points[5])
    vertical_b = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])
    return 0.0 if horizontal == 0 else float((vertical_a + vertical_b) / (2.0 * horizontal))


def landmark_points(landmarks, indices, width: int, height: int) -> np.ndarray:
    """Convert normalized face landmarks to pixel coordinates."""
    return np.array(
        [[landmarks[i].x * width, landmarks[i].y * height] for i in indices],
        dtype=np.float32,
    )


def mouth_open_ratio(landmarks, width: int, height: int) -> float:
    """Measure inner-lip opening divided by mouth width."""
    upper_lower = landmark_points(landmarks, (13, 14), width, height)
    corners = landmark_points(landmarks, (78, 308), width, height)
    mouth_width = np.linalg.norm(corners[0] - corners[1])
    return 0.0 if mouth_width == 0 else float(np.linalg.norm(upper_lower[0] - upper_lower[1]) / mouth_width)


def estimate_head_pitch(landmarks, width: int, height: int) -> float | None:
    """Estimate pitch in degrees with a simple six-point solvePnP face model."""
    image_points = landmark_points(landmarks, HEAD_POSE_LANDMARKS, width, height).astype(np.float64)
    focal_length = float(width)
    camera_matrix = np.array(
        [[focal_length, 0.0, width / 2.0], [0.0, focal_length, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)
    success, rotation_vector, translation_vector = cv2.solvePnP(
        HEAD_POSE_MODEL_POINTS,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    projection = np.hstack((rotation_matrix, translation_vector))
    return float(cv2.decomposeProjectionMatrix(projection)[6].flatten()[0])


def play_alarm() -> None:
    """Play one short Windows tone without blocking frame processing."""
    try:
        winsound.Beep(1200, 700)
    except RuntimeError:
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)


class DriverMonitor:
    """Own MediaPipe and temporal state, and annotate one BGR frame at a time."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model file missing: {model_path}\nDownload it with the command in README.md."
            )
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.started_monotonic = time.monotonic()
        self.last_timestamp_ms = -1
        self.ear_history = deque(maxlen=SMOOTHING_FRAMES)
        self.mouth_history = deque(maxlen=SMOOTHING_FRAMES)
        self.pitch_history = deque(maxlen=SMOOTHING_FRAMES)
        self.closure_monitor = ClosureMonitor(CLOSED_EYE_SECONDS)
        self.yawn_monitor = YawnMonitor(MOUTH_OPEN_THRESHOLD, YAWN_HOLD_SECONDS)
        self.frame_count = 0
        self.face_frame_count = 0
        self.ear_total = 0.0
        self.ear_min = None
        self.closed = False

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, dict, list[dict]]:
        """Return annotated BGR frame, current metrics, and newly raised events."""
        now = time.monotonic()
        self.frame_count += 1
        height, width = frame_bgr.shape[:2]
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = max(int((now - self.started_monotonic) * 1000), self.last_timestamp_ms + 1)
        self.last_timestamp_ms = timestamp_ms
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        events = []

        if not result.face_landmarks:
            self.ear_history.clear()
            self.mouth_history.clear()
            self.pitch_history.clear()
            self.closure_monitor.reset()
            self.yawn_monitor.update(0.0, now)
            metrics = self._metrics(face_detected=False)
            cv2.putText(frame_bgr, "No face detected", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return frame_bgr, metrics, events

        landmarks = result.face_landmarks[0]
        self.face_frame_count += 1
        left = landmark_points(landmarks, LEFT_EYE, width, height)
        right = landmark_points(landmarks, RIGHT_EYE, width, height)
        ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0
        self.ear_history.append(ear)
        smooth_ear = float(np.mean(self.ear_history))
        self.ear_total += smooth_ear
        self.ear_min = smooth_ear if self.ear_min is None else min(self.ear_min, smooth_ear)
        eyes_closed = smooth_ear < EAR_THRESHOLD
        closed_seconds, drowsy, new_alert = self.closure_monitor.update(eyes_closed, now)
        if new_alert:
            events.append({"event_type": "drowsiness", "value": closed_seconds, "details": "Prolonged eye closure"})
            threading.Thread(target=play_alarm, daemon=True).start()

        mouth_ratio = mouth_open_ratio(landmarks, width, height)
        self.mouth_history.append(mouth_ratio)
        smooth_mouth = float(np.mean(self.mouth_history))
        mouth_open, new_yawn = self.yawn_monitor.update(smooth_mouth, now)
        if new_yawn:
            events.append({"event_type": "yawn", "value": smooth_mouth, "details": "Sustained mouth opening"})

        pitch = estimate_head_pitch(landmarks, width, height)
        if pitch is not None:
            self.pitch_history.append(pitch)
        smooth_pitch = float(np.mean(self.pitch_history)) if self.pitch_history else 0.0
        head_down = bool(self.pitch_history and smooth_pitch <= HEAD_DOWN_PITCH_DEGREES)
        self._annotate(frame_bgr, left, right, smooth_ear, eyes_closed, closed_seconds, drowsy,
                       smooth_mouth, mouth_open, head_down, smooth_pitch)
        metrics = self._metrics(
            face_detected=True,
            ear=smooth_ear,
            eye_status="CLOSED" if eyes_closed else "OPEN",
            closed_seconds=closed_seconds,
            drowsy=drowsy,
            alert_count=self.closure_monitor.alert_count,
            mouth_ratio=smooth_mouth,
            yawn_status="YAWN" if self.yawn_monitor.counted_this_episode else "MOUTH OPEN" if mouth_open else "NORMAL",
            yawn_count=self.yawn_monitor.yawn_count,
            pitch=smooth_pitch,
            head_down=head_down,
        )
        return frame_bgr, metrics, events

    def _metrics(self, face_detected: bool, **values) -> dict:
        metrics = {
            "face_detected": face_detected,
            "ear": None,
            "eye_status": "UNKNOWN",
            "closed_seconds": 0.0,
            "drowsy": False,
            "alert_count": self.closure_monitor.alert_count,
            "mouth_ratio": None,
            "yawn_status": "UNKNOWN",
            "yawn_count": self.yawn_monitor.yawn_count,
            "pitch": None,
            "head_down": False,
            "frame_count": self.frame_count,
            "average_ear": self.ear_total / max(self.face_frame_count, 1),
            "minimum_ear": self.ear_min,
        }
        metrics.update(values)
        return metrics

    @staticmethod
    def _annotate(frame, left, right, ear, eyes_closed, closed_seconds, drowsy,
                  mouth_ratio, mouth_open, head_down, pitch) -> None:
        height, width = frame.shape[:2]
        eye_color = (0, 0, 255) if drowsy else (0, 220, 80)
        for point in np.vstack((left, right)):
            cv2.circle(frame, (int(point[0]), int(point[1])), 3, eye_color, -1)
        cv2.putText(frame, f"EAR: {ear:.3f} | Eyes: {'CLOSED' if eyes_closed else 'OPEN'}", (15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, eye_color, 2)
        cv2.putText(frame, f"Closure: {closed_seconds:.1f}s / {CLOSED_EYE_SECONDS:.1f}s", (15, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        cv2.putText(frame, f"Mouth: {mouth_ratio:.2f} | Yawn: {'OPEN' if mouth_open else 'NORMAL'}", (15, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
        cv2.putText(frame, f"Pitch: {pitch:.1f} deg | {'HEAD DOWN' if head_down else 'HEAD NORMAL'}", (15, 106),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 165, 255) if head_down else (255, 255, 255), 1)
        if head_down and not drowsy:
            cv2.rectangle(frame, (0, height - 60), (width, height), (0, 115, 210), -1)
            cv2.putText(frame, "HEAD DOWN - CHECK POSTURE", (15, height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
        if drowsy:
            cv2.rectangle(frame, (0, height - 60), (width, height), (0, 0, 210), -1)
            cv2.putText(frame, "DROWSY - PLEASE TAKE A BREAK", (15, height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

    def close(self) -> None:
        if not self.closed:
            self.landmarker.close()
            self.closed = True
