"""Streamlit page smoke test with the browser-only WebRTC control stubbed."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class DashboardSmokeTests(unittest.TestCase):
    def test_dashboard_renders_without_app_exception(self) -> None:
        with patch("streamlit_webrtc.webrtc_streamer", return_value=SimpleNamespace(video_processor=None)):
            app = AppTest.from_file("src/dashboard.py").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any("DriveGuard AI" in item.value for item in app.title))
        self.assertTrue(any("Camera is stopped" in item.value for item in app.info))


if __name__ == "__main__":
    unittest.main()
