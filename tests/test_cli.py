import contextlib
import io
import sys
import unittest
from unittest.mock import patch

import main
import menu
from config import Config


class CliArgumentTests(unittest.TestCase):
    def _run(self, argv):
        output = io.StringIO()
        with patch.object(sys, "argv", argv):
            with contextlib.redirect_stdout(output):
                with contextlib.redirect_stderr(output):
                    with self.assertRaises(SystemExit) as caught:
                        main.main()
        return caught.exception.code, output.getvalue()

    def test_version(self):
        code, output = self._run(["reccli", "--version"])
        self.assertEqual(code, 0)
        self.assertIn("1.0.0", output)

    def test_duration_must_be_positive(self):
        code, _ = self._run(["reccli", "--screen", "--duration", "-1"])
        self.assertEqual(code, 2)

    def test_duration_rejects_non_finite(self):
        code, _ = self._run(["reccli", "--screen", "--duration", "inf"])
        self.assertEqual(code, 2)

    def test_region_requires_screen(self):
        code, _ = self._run(["reccli", "--audio", "--region", "0,0,10,10"])
        self.assertEqual(code, 2)

    def test_direct_mode_requires_a_source(self):
        code, _ = self._run(["reccli", "--duration", "5"])
        self.assertEqual(code, 2)

    def test_clip_duration_rejects_out_of_range(self):
        code_low, _ = self._run(["reccli", "--screen", "--clip-duration", "9"])
        self.assertEqual(code_low, 2)
        code_high, _ = self._run(["reccli", "--screen", "--clip-duration", "121"])
        self.assertEqual(code_high, 2)

    def test_clip_flag_dispatches_to_run_cli_recording(self):
        with patch.object(sys, "argv", ["reccli", "--screen", "--audio", "--clip", "--clip-duration", "90"]):
            with patch("menu.run_cli_recording") as runner:
                with patch("config.load_config", return_value=Config()):
                    main.main()
        runner.assert_called_once()
        kwargs = runner.call_args[1]
        self.assertTrue(kwargs["clip"])
        self.assertEqual(kwargs["clip_duration"], 90)
        self.assertTrue(kwargs["screen"])
        self.assertTrue(kwargs["record_system"])
        self.assertFalse(kwargs["record_mic"])


class CliRecordingTests(unittest.TestCase):
    def test_missing_ffmpeg_raises(self):
        with patch.object(menu, "check_ffmpeg", return_value=False):
            with self.assertRaises(RuntimeError):
                menu.run_cli_recording(
                    Config(),
                    screen=True,
                    record_system=False,
                    record_mic=False,
                    duration=1.0,
                    region=None,
                )


if __name__ == "__main__":
    unittest.main()
