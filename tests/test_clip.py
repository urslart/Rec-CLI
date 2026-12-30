import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import clip
from clip import AudioClipSession, ChunkRecord, ClipBufferRing, ScreenClipSession, clamp_clip_duration
from config import Config


class _FakeMediaRecorder:
    def __init__(self, output_path: str, payload: bytes = b"fake-media", fail_start: bool = False):
        self.output_path = output_path
        self.payload = payload
        self.fail_start = fail_start
        self.started = False
        self.stopped = False

    def initialize(self) -> bool:
        return True

    def start(self) -> bool:
        if self.fail_start:
            return False
        self.started = True
        Path(self.output_path).write_bytes(self.payload)
        return True

    def stop(self):
        self.stopped = True
        if Path(self.output_path).exists():
            return self.output_path
        return None


class ClampClipDurationTests(unittest.TestCase):
    def test_valid_values_preserved(self):
        self.assertEqual(clamp_clip_duration(10), 10)
        self.assertEqual(clamp_clip_duration(30), 30)
        self.assertEqual(clamp_clip_duration(120), 120)

    def test_invalid_values_default_to_120(self):
        for bad in (0, 9, 121, -5, "120", None, True):
            self.assertEqual(clamp_clip_duration(bad), 120)


class ClipBufferRingTests(unittest.TestCase):
    def test_prunes_expired_chunks_beyond_120_seconds(self):
        with tempfile.TemporaryDirectory() as tmp:
            ring = ClipBufferRing(max_duration=120)
            files = []
            for i in range(15):
                p = Path(tmp) / f"chunk_{i}.mp4"
                p.write_bytes(b"data")
                files.append(p)
                ring.add_chunk(ChunkRecord(path=p, duration=10.0, created_at=time.time()))

            self.assertEqual(len(ring.chunks), 12)
            self.assertEqual(ring.total_duration, 120.0)
            self.assertEqual(ring.cached_seconds, 120.0)
            for expired in files[:3]:
                self.assertFalse(expired.exists())
            for kept in files[3:]:
                self.assertTrue(kept.exists())

    def test_clean_control_under_limit_keeps_all_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ring = ClipBufferRing(max_duration=120)
            for i in range(4):
                p = Path(tmp) / f"chunk_{i}.mp4"
                p.write_bytes(b"data")
                ring.add_chunk(ChunkRecord(path=p, duration=10.0, created_at=time.time()))

            chunks, trim_start = ring.snapshot_for_save()
            self.assertEqual(len(chunks), 4)
            self.assertEqual(trim_start, 0.0)
            self.assertEqual(ring.cached_seconds, 40.0)

    def test_snapshot_trims_leading_excess_when_partial_chunk_exceeds_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            ring = ClipBufferRing(max_duration=30)
            for i, dur in enumerate((10.0, 10.0, 15.0)):
                p = Path(tmp) / f"chunk_{i}.mp4"
                p.write_bytes(b"data")
                ring.add_chunk(ChunkRecord(path=p, duration=dur, created_at=time.time()))

            chunks, trim_start = ring.snapshot_for_save()
            self.assertEqual(len(chunks), 3)
            self.assertAlmostEqual(trim_start, 5.0)


class ClipSessionTests(unittest.TestCase):
    def test_screen_session_promotes_to_continuous_recording_and_saves(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(output_folder=tmp, clip_duration=120)
            created = []

            def factory(**kwargs):
                rec = _FakeMediaRecorder(kwargs["output_path"], payload=b"mp4bytes")
                created.append((rec, kwargs))
                return rec

            session = ScreenClipSession(
                cfg,
                output_folder=tmp,
                record_system_audio=True,
                record_mic=True,
                chunk_seconds=60.0,
                recorder_factory=factory,
            )

            def fake_concat(chunks, trim_start, out, **kwargs):
                out.write_bytes(b"saved-continuous-mp4")
                return str(out)

            with patch.object(clip, "_concat_chunks_ffmpeg", side_effect=fake_concat):
                self.assertTrue(session.start())
                temp_dir = session._temp_dir
                self.assertIsNotNone(temp_dir)
                self.assertTrue(temp_dir.exists())
                self.assertFalse(session.is_recording_forward)

                # Promote seamlessly without cutting the active recorder.
                self.assertTrue(session.promote_to_recording())
                self.assertTrue(session.is_recording_forward)
                self.assertEqual(len(created), 1)
                self.assertFalse(created[0][0].stopped)

                saved = session.stop_and_save()
                self.assertIsNotNone(saved)
                self.assertTrue(Path(saved).exists())
                self.assertFalse(session.is_running)
                self.assertFalse(session.is_recording_forward)
                self.assertFalse(temp_dir.exists())
                self.assertTrue(created[0][1]["record_system_audio"])
                self.assertTrue(created[0][1]["record_mic"])

    def test_audio_session_promotes_and_saves_mp3(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(output_folder=tmp, clip_duration=120)

            def factory(**kwargs):
                return _FakeMediaRecorder(kwargs["output_path"], payload=b"mp3bytes")

            session = AudioClipSession(
                cfg,
                output_folder=tmp,
                record_system=True,
                record_mic=False,
                chunk_seconds=60.0,
                recorder_factory=factory,
            )

            def fake_concat(chunks, trim_start, out, **kwargs):
                out.write_bytes(b"saved-mp3")
                return str(out)

            with patch.object(clip, "_concat_chunks_ffmpeg", side_effect=fake_concat):
                self.assertTrue(session.start())
                self.assertTrue(session.promote_to_recording())
                saved = session.stop_and_save()
                self.assertIsNotNone(saved)
                self.assertTrue(saved.endswith(".mp3"))
                self.assertFalse(session.is_running)

    def test_stop_and_save_when_inactive_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = AudioClipSession(Config(output_folder=tmp), output_folder=tmp)
            self.assertIsNone(session.stop_and_save())

    def test_failed_stop_and_save_preserves_chunks_and_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(output_folder=tmp, clip_duration=120)

            def factory(**kwargs):
                return _FakeMediaRecorder(kwargs["output_path"], payload=b"mp4bytes")

            session = ScreenClipSession(
                cfg,
                output_folder=tmp,
                chunk_seconds=60.0,
                recorder_factory=factory,
            )
            with patch.object(clip, "_concat_chunks_ffmpeg", return_value=None):
                self.assertTrue(session.start())
                temp_dir = session._temp_dir
                self.assertTrue(session.promote_to_recording())
                self.assertIsNone(session.stop_and_save())
                self.assertIsNotNone(temp_dir)
                self.assertTrue(temp_dir.exists())
                self.assertTrue(any(temp_dir.glob("chunk_*.mp4")))
                self.assertIn("preserved", session.error or "")
                session.stop()

    def test_continuous_mkv_segments_concat_without_gaps(self):
        import shutil
        import subprocess

        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("ffmpeg/ffprobe not installed")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            seg_pattern = str(p / "chunk_%05d.mkv")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=160x120:rate=15:duration=6",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=48000:duration=6",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-g",
                    "15",
                    "-keyint_min",
                    "15",
                    "-sc_threshold",
                    "0",
                    "-c:a",
                    "aac",
                    "-f",
                    "segment",
                    "-segment_time",
                    "2",
                    "-reset_timestamps",
                    "1",
                    seg_pattern,
                ],
                check=True,
                capture_output=True,
            )
            chunks = [
                ChunkRecord(path=f, duration=2.0, created_at=time.time())
                for f in sorted(p.glob("chunk_*.mkv"))
            ]
            self.assertGreaterEqual(len(chunks), 3)
            out = p / "joined.mp4"
            saved = clip._concat_chunks_ffmpeg(chunks, 0.0, out, is_video=True)
            self.assertEqual(saved, str(out))
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            dur = float(probe.stdout.strip())
            self.assertGreaterEqual(dur, 5.5)
            self.assertLessEqual(dur, 6.5)

    def test_audio_pipeline_immediate_exit_surfaces_ffmpeg_stderr(self):
        class _FakeDeadProc:
            def __init__(self, stderr_file):
                stderr_file.write(b"Error opening input pulse: Connection refused\n")
                stderr_file.flush()

            def poll(self):
                return 1

        with tempfile.TemporaryDirectory() as tmp:
            session = AudioClipSession(
                Config(output_folder=tmp),
                output_folder=tmp,
                record_system=True,
                record_mic=False,
            )

            def fake_popen(cmd, **kwargs):
                return _FakeDeadProc(kwargs["stderr"])

            with patch.object(clip, "_get_pipewire_monitor", return_value="sink.monitor"):
                with patch.object(clip.subprocess, "Popen", side_effect=fake_popen):
                    self.assertFalse(session.start())
            self.assertIn("Connection refused", session.error or "")

    def test_wayland_runtime_exit_surfaces_wf_recorder_stderr(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = ScreenClipSession(Config(output_folder=tmp), output_folder=tmp)
            wf_log = Path(tmp) / "wf_stderr.log"
            wf_log.write_text("compositor disconnected")
            session._wf_log_path = wf_log
            session._wf_process = type("_DeadWf", (), {"poll": lambda self: 1})()
            self.assertFalse(session._is_pipeline_alive())
            self.assertIn("compositor disconnected", session.error or "")

    def test_wayland_command_does_not_throttle_to_single_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = ScreenClipSession(Config(output_folder=tmp, fps=60), output_folder=tmp)
            session._temp_dir = Path(tmp)
            seen_cmds = []

            class _FakeAliveProc:
                stdout = None

                def poll(self):
                    return None

            def fake_popen(cmd, **kwargs):
                seen_cmds.append(cmd)
                return _FakeAliveProc()

            with patch.dict("os.environ", {"WAYLAND_DISPLAY": "wayland-1"}):
                with patch.object(clip.shutil, "which", return_value="/usr/bin/wf-recorder"):
                    with patch.object(clip, "_get_pipewire_monitor", return_value="sink.monitor"):
                        with patch.object(clip.subprocess, "Popen", side_effect=fake_popen):
                            self.assertTrue(session._start_pipeline())

            wf_cmd = next(c for c in seen_cmds if c[0] == "wf-recorder")
            self.assertEqual(wf_cmd[0], "wf-recorder")
            self.assertNotIn("threads=1", wf_cmd)
            self.assertNotIn("filter_threads=1", wf_cmd)
            self.assertIn("threads=0", wf_cmd)
            self.assertIn("preset=ultrafast", wf_cmd)

    def test_wayland_save_concat_aligns_by_probed_media_durations(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            v_chunk = p / "chunk_00000.mkv"
            a_chunk = p / "achunk_00000.mka"
            v_chunk.write_bytes(b"v")
            a_chunk.write_bytes(b"a")
            out = p / "out.mp4"

            session = ScreenClipSession(Config(output_folder=tmp), output_folder=tmp)
            session._temp_dir = p

            seen = []

            def fake_run(cmd, **kwargs):
                seen.append(cmd)
                out.write_bytes(b"ok")
                return type("_Res", (), {"returncode": 0, "stderr": ""})()

            def fake_probe(path):
                return 11.5 if path == a_chunk else 10.0

            with patch.object(clip, "_probe_media_duration", side_effect=fake_probe):
                with patch.object(clip.subprocess, "run", side_effect=fake_run):
                    result = session._save_concat(
                        [ChunkRecord(path=v_chunk, duration=5.0, created_at=time.time())],
                        0.0,
                        out,
                    )

            self.assertEqual(result, str(out))
            cmd = seen[0]
            self.assertIn("-ss", cmd)
            self.assertIn("1.500", cmd)
            self.assertIn("copy", cmd)

    def test_failed_start_cleans_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            def factory(**kwargs):
                return _FakeMediaRecorder(kwargs["output_path"], fail_start=True)

            session = ScreenClipSession(
                Config(output_folder=tmp),
                output_folder=tmp,
                recorder_factory=factory,
            )
            self.assertFalse(session.start())
            self.assertIsNone(session._temp_dir)
            self.assertFalse(session.is_running)


if __name__ == "__main__":
    unittest.main()
