"""Check that OpenCV can open and display a webcam."""

import cv2


def main() -> None:
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open camera 0. Close other camera apps, check Windows camera permissions, "
            "or try changing 0 to 1 in this file."
        )

    print("Webcam opened. Press Q in the video window to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("The webcam opened, but a frame could not be read.")
            cv2.imshow("DriveGuard - Webcam Test (press Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
