import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import menu


class PromptRecordingNameTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.recording = self.folder / "recording_2026.mp4"
        self.recording.write_bytes(b"fake video")

    def _rename(self, answer):
        with patch.object(menu.Prompt, "ask", return_value=answer):
            return Path(menu._prompt_recording_name(self.recording))

    def test_keep_current_name(self):
        result = self._rename("recording_2026")
        self.assertEqual(result, self.recording)
        self.assertTrue(self.recording.exists())

    def test_sanitises_unsafe_characters(self):
        result = self._rename('a/b\\c:d*e?"f')
        self.assertEqual(result.name, "a_b_c_d_e__f.mp4")

    def test_does_not_duplicate_extension(self):
        result = self._rename("my clip.mp4")
        self.assertEqual(result.name, "my clip.mp4")

    def test_appends_extension_when_missing(self):
        result = self._rename("my clip")
        self.assertEqual(result.name, "my clip.mp4")

    def test_avoids_overwriting_existing_file(self):
        (self.folder / "my clip.mp4").write_bytes(b"old")
        result = self._rename("my clip")
        self.assertEqual(result.name, "my clip (2).mp4")


class ShowSaveResultTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.recording = self.folder / "recording_2026.mp4"
        self.recording.write_bytes(b"fake video")

    def _run(self, final_path, expected_path, answers):
        output = io.StringIO()
        with patch.object(menu.Prompt, "ask", side_effect=answers):
            with contextlib.redirect_stdout(output):
                menu._show_save_result(
                    final_path, expected_path, interactive=True
                )
        return output.getvalue()

    def test_renamed_recording_reports_success(self):
        text = self._run(
            str(self.recording),
            str(self.recording),
            ["my clip", "2"],
        )
        self.assertIn("Recording Saved Successfully", text)
        self.assertTrue((self.folder / "my clip.mp4").exists())
        self.assertFalse(self.recording.exists())

    def test_missing_file_reports_warning(self):
        missing = str(self.folder / "missing.mp4")
        text = self._run(missing, missing, ["2"])
        self.assertIn("may not have saved correctly", text)

    def test_non_interactive_prints_path(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            menu._show_save_result(
                str(self.recording), str(self.recording), interactive=False
            )
        self.assertIn("Recording saved:", output.getvalue())

    def test_non_interactive_missing_output_raises(self):
        missing = str(self.folder / "missing.mp4")
        with self.assertRaises(RuntimeError):
            menu._show_save_result(None, missing, interactive=False)


class ClipMenuTests(unittest.TestCase):
    def test_screen_menu_lists_both_clip_options(self):
        output = io.StringIO()
        with patch.object(menu.Prompt, "ask", return_value="4") as ask:
            with contextlib.redirect_stdout(output):
                choice = menu.display_screen_menu(120)
        self.assertEqual(choice, "4")
        text = output.getvalue()
        self.assertIn(
            "Retroactive Recording (120s Pre-Buffer): Screen + System Audio + Microphone",
            text,
        )
        self.assertIn(
            "Retroactive Recording (120s Pre-Buffer): Screen + System Audio",
            text,
        )
        self.assertEqual(ask.call_args[1]["choices"], ["1", "2", "3", "4", "5", "6"])

    def test_audio_menu_lists_clip_options(self):
        output = io.StringIO()
        with patch.object(menu.Prompt, "ask", return_value="6") as ask:
            with contextlib.redirect_stdout(output):
                choice = menu.display_audio_menu(120)
        self.assertEqual(choice, "6")
        text = output.getvalue()
        self.assertIn("Retroactive Recording (120s Pre-Buffer): System Audio", text)
        self.assertIn("Retroactive Recording (120s Pre-Buffer): Microphone", text)
        self.assertIn(
            "Retroactive Recording (120s Pre-Buffer): System + Microphone", text
        )
        self.assertEqual(ask.call_args[1]["choices"], ["1", "2", "3", "4", "5", "6", "7"])

    def test_live_clip_loop_promotes_on_r_and_saves_on_s(self):
        from config import Config

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "out.mp4"

            class _FakeSession:
                config = Config(output_folder=tmp)
                output_folder = tmp
                extension = "mp4"
                clip_duration = 120
                cached_seconds = 35
                prebuffer_seconds = 35
                recording_elapsed_seconds = 4.0
                is_paused = False
                is_recording_forward = False
                error = None
                is_running = True

                def promote_to_recording(self):
                    self.is_recording_forward = True
                    return True

                def pause(self):
                    self.is_paused = not self.is_paused

                def stop_and_save(self):
                    self.is_running = False
                    out_file.write_bytes(b"video")
                    return str(out_file)

                def stop(self):
                    self.is_running = False

            session = _FakeSession()
            with patch.object(menu, "read_key", side_effect=["r", "s"]):
                with patch.object(menu.Prompt, "ask", side_effect=["", "2"]):
                    with contextlib.redirect_stdout(io.StringIO()):
                        menu._live_clip_loop(
                            session, "Screen + System Audio", interactive=True
                        )
            self.assertTrue(session.is_recording_forward)
            self.assertFalse(session.is_running)
            self.assertTrue(out_file.exists())


if __name__ == "__main__":
    unittest.main()
