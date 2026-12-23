"""Real-time face landmark demo using MediaPipe Tasks Face Landmarker."""

from pathlib import Path
import time

import cv2
import mediapipe as mp


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "face_landmarker.task"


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

    start = time.monotonic()
    previous_timestamp_ms = -1
    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            print("Face landmark demo running. Press Q in the video window to quit.")
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("The webcam stopped returning frames.")

                # MediaPipe expects RGB pixels; OpenCV supplies BGR pixels.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = max(int((time.monotonic() - start) * 1000), previous_timestamp_ms + 1)
                previous_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                height, width = frame.shape[:2]
                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    for point in landmarks:
                        x = min(max(int(point.x * width), 0), width - 1)
                        y = min(max(int(point.y * height), 0), height - 1)
                        cv2.circle(frame, (x, y), 1, (0, 220, 80), -1)
                    status = f"Face tracked: {len(landmarks)} landmarks"
                    color = (0, 220, 80)
                else:
                    status = "No face detected"
                    color = (0, 0, 255)

                cv2.putText(frame, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.imshow("DriveGuard - Face Landmarks (press Q to quit)", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
