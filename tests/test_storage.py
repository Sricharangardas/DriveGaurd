"""Isolated SQLite persistence tests."""

import tempfile
import unittest
from pathlib import Path

from src.storage import (
    finish_session,
    initialize_database,
    list_events,
    list_sessions,
    record_event,
    start_session,
)


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test-driveguard.db"
        initialize_database(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_session_and_events_are_saved_with_counts(self) -> None:
        session_id = start_session(self.db_path)
        record_event(session_id, "drowsiness", 2.1, "Prolonged eye closure", self.db_path)
        record_event(session_id, "yawn", 0.72, "Sustained mouth opening", self.db_path)
        finish_session(session_id, 120, 0.29, 0.18, self.db_path)

        session = list_sessions(db_path=self.db_path)[0]
        events = list_events(db_path=self.db_path)
        self.assertEqual(session["session_id"], session_id)
        self.assertEqual(session["alert_count"], 1)
        self.assertEqual(session["yawn_count"], 1)
        self.assertEqual(session["frame_count"], 120)
        self.assertEqual(session["average_ear"], 0.29)
        self.assertIsNotNone(session["ended_at"])
        self.assertEqual({event["event_type"] for event in events}, {"drowsiness", "yawn"})

    def test_empty_database_returns_empty_lists(self) -> None:
        self.assertEqual(list_sessions(db_path=self.db_path), [])
        self.assertEqual(list_events(db_path=self.db_path), [])


if __name__ == "__main__":
    unittest.main()
