"""Deterministic checks for the monitoring logic used by CLI and dashboard."""

import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from src.monitor_engine import (
    HEAD_POSE_LANDMARKS,
    HEAD_POSE_MODEL_POINTS,
    ClosureMonitor,
    YawnMonitor,
    estimate_head_pitch,
    eye_aspect_ratio,
    mouth_open_ratio,
)


class MonitorEngineTests(unittest.TestCase):
    def test_ear_open_shape_exceeds_closed_shape(self) -> None:
        open_eye = np.array([[0, 5], [3, 2], [7, 2], [10, 5], [7, 8], [3, 8]], dtype=np.float32)
        closed_eye = np.array([[0, 5], [3, 4.8], [7, 4.8], [10, 5], [7, 5.2], [3, 5.2]], dtype=np.float32)
        self.assertGreater(eye_aspect_ratio(open_eye), eye_aspect_ratio(closed_eye))

    def test_closure_alerts_once_then_rearms(self) -> None:
        monitor = ClosureMonitor(2.0)
        self.assertEqual(monitor.update(True, 1.0), (0.0, False, False))
        self.assertEqual(monitor.update(True, 2.9)[1:], (False, False))
        self.assertEqual(monitor.update(True, 3.1)[1:], (True, True))
        self.assertEqual(monitor.update(True, 4.0)[1:], (True, False))
        monitor.update(False, 4.1)
        monitor.update(True, 5.0)
        self.assertEqual(monitor.update(True, 7.1)[1:], (True, True))
        self.assertEqual(monitor.alert_count, 2)

    def test_yawn_counts_only_sustained_opening(self) -> None:
        monitor = YawnMonitor(0.5, 1.0)
        self.assertEqual(monitor.update(0.1, 0.0), (False, False))
        self.assertEqual(monitor.update(0.7, 1.0), (True, False))
        self.assertEqual(monitor.update(0.7, 2.1), (True, True))
        self.assertEqual(monitor.update(0.7, 2.2), (True, False))
        self.assertEqual(monitor.yawn_count, 1)

    def test_mouth_ratio_rises_with_opening(self) -> None:
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
        landmarks[13] = SimpleNamespace(x=0.5, y=0.48)
        landmarks[14] = SimpleNamespace(x=0.5, y=0.52)
        landmarks[78] = SimpleNamespace(x=0.4, y=0.5)
        landmarks[308] = SimpleNamespace(x=0.6, y=0.5)
        slightly_open = mouth_open_ratio(landmarks, 640, 480)
        landmarks[13] = SimpleNamespace(x=0.5, y=0.40)
        landmarks[14] = SimpleNamespace(x=0.5, y=0.60)
        wide_open = mouth_open_ratio(landmarks, 640, 480)
        self.assertGreater(wide_open, slightly_open)

    def test_head_pitch_recovers_known_synthetic_pose(self) -> None:
        width, height = 640, 480
        camera = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], dtype=np.float64)
        distortion = np.zeros((4, 1), dtype=np.float64)
        for expected in (-20.0, 20.0):
            rotation = np.array([np.deg2rad(expected), 0.0, 0.0], dtype=np.float64)
            translation = np.array([0.0, 0.0, 1000.0], dtype=np.float64)
            pixels, _ = cv2.projectPoints(HEAD_POSE_MODEL_POINTS, rotation, translation, camera, distortion)
            landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
            for index, point in zip(HEAD_POSE_LANDMARKS, pixels.reshape(-1, 2)):
                landmarks[index] = SimpleNamespace(x=float(point[0] / width), y=float(point[1] / height))
            measured = estimate_head_pitch(landmarks, width, height)
            self.assertIsNotNone(measured)
            self.assertAlmostEqual(measured, expected, delta=1.0)


if __name__ == "__main__":
    unittest.main()
