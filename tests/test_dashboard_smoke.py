"""Streamlit dashboard smoke test without opening a physical webcam."""

import unittest

from streamlit.testing.v1 import AppTest


class DashboardSmokeTests(unittest.TestCase):
    def test_dashboard_renders_without_app_exception(self) -> None:
        app = AppTest.from_file("src/dashboard.py").run(timeout=30)
        self.assertFalse(app.exception)
        self.assertTrue(any("DriveGuard AI" in item.value for item in app.title))
        self.assertTrue(any("Camera is stopped" in item.value for item in app.info))
        self.assertTrue(any("START CAMERA" in item.label for item in app.button))


if __name__ == "__main__":
    unittest.main()
