"""Day 2: estimate eye openness from Face Landmarker points and display EAR."""

from collections import deque
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "face_landmarker.task"

# Face Landmarker eye contour points, ordered as p1..p6 for the EAR formula.
# The same geometric pattern is used for the two eyes.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
EAR_THRESHOLD = 0.21
SMOOTHING_FRAMES = 5


def eye_aspect_ratio(points: np.ndarray) -> float:
    """Compute EAR from six 2D points: vertical eye height / horizontal width."""
    if points.shape != (6, 2):
        raise ValueError("EAR calculation needs exactly six (x, y) points.")

    vertical_a = np.linalg.norm(points[1] - points[5])
    vertical_b = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])
    if horizontal == 0:
        return 0.0
    return float((vertical_a + vertical_b) / (2.0 * horizontal))


def landmark_points(landmarks, indices, width: int, height: int) -> np.ndarray:
    """Convert selected normalized MediaPipe landmarks into pixel coordinates."""
    return np.array(
        [[landmarks[i].x * width, landmarks[i].y * height] for i in indices],
        dtype=np.float32,
    )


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
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            print("Eye EAR monitor running. Press Q in the video window to quit.")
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
                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    left = landmark_points(landmarks, LEFT_EYE, width, height)
                    right = landmark_points(landmarks, RIGHT_EYE, width, height)
                    left_ear = eye_aspect_ratio(left)
                    right_ear = eye_aspect_ratio(right)
                    ear = (left_ear + right_ear) / 2.0
                    ear_history.append(ear)
                    smooth_ear = float(np.mean(ear_history))
                    eye_status = "CLOSED" if smooth_ear < EAR_THRESHOLD else "OPEN"
                    color = (0, 0, 255) if eye_status == "CLOSED" else (0, 220, 80)

                    for point in np.vstack((left, right)):
                        cv2.circle(frame, (int(point[0]), int(point[1])), 3, color, -1)
                    cv2.putText(frame, f"EAR: {smooth_ear:.3f}  ({eye_status})", (15, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                    cv2.putText(frame, f"Threshold: {EAR_THRESHOLD:.2f} | smoothing: {SMOOTHING_FRAMES} frames",
                                (15, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
                else:
                    ear_history.clear()
                    cv2.putText(frame, "No face detected", (15, 32), cv2.FONT_HERSHEY_SIMPLEX,
                                0.75, (0, 0, 255), 2)

                cv2.imshow("DriveGuard - Eye Monitor (press Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
