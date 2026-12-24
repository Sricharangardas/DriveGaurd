"""Standalone OpenCV window for the shared DriveGuard monitoring engine."""

import cv2

from monitor_engine import DriverMonitor


def main() -> None:
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera 0. Check webcam permissions or try camera index 1.")

    monitor = None
    try:
        monitor = DriverMonitor()
        print("DriveGuard monitor running. Press Q in the video window to quit.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("The webcam stopped returning frames.")
            annotated_frame, _, _ = monitor.process_frame(frame)
            cv2.imshow("DriveGuard - Drowsiness Monitor (press Q to quit)", annotated_frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        camera.release()
        if monitor is not None:
            monitor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
