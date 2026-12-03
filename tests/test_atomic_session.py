import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rlm.session import Session


class SessionTests(unittest.TestCase):
    def test_failed_save_preserves_previous_session(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Session("work", directory)
            session.save([], {"step": 1})
            with patch("rlm.session.json.dump", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    session.save([], {"step": 2})
            self.assertEqual(session.load()["variables"], {"step": 1})
            self.assertEqual(list(Path(directory).iterdir()), [session.path])
            session.save([], {"step": 3})
            self.assertEqual(session.load()["variables"], {"step": 3})
