"""Continuous zero-cut retroactive pre-buffer and recording for RecCLI (up to 2 minutes)."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from rich.console import Console

from audio import _get_pipewire_monitor
from config import (
    DEFAULT_CLIP_DURATION,
    MAX_CLIP_DURATION,
    MIN_CLIP_DURATION,
    Config,
)
from utils import (
    ensure_output_folder,
    generate_filename,
    get_quality_crf,
    get_quality_preset,
    unique_output_path,
)

try:
    import mss
except ImportError:
    mss = None

console = Console()

DEFAULT_CHUNK_SECONDS: float = 10.0


def clamp_clip_duration(value: object) -> int:
    """Validate and return clip duration in seconds (10..120), defaulting to 120."""
    if type(value) is not int or value < MIN_CLIP_DURATION or value > MAX_CLIP_DURATION:
        return DEFAULT_CLIP_DURATION
    return value


def _get_pipewire_mic() -> Optional[str]:
    """Return the default non-monitor PulseAudio/PipeWire microphone source."""
    if not shutil.which("pactl"):
        return None
    try:
        default_src = subprocess.run(
            ["pactl", "get-default-source"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        if default_src and not default_src.endswith(".monitor"):
            return default_src
        sources = subprocess.run(
            ["pactl", "list", "short", "sources"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.splitlines()
        for line in sources:
            parts = line.split()
            if len(parts) > 1 and not parts[1].endswith(".monitor"):
                return parts[1]
    except (OSError, subprocess.SubprocessError):
        pass
    return None


@dataclass
class ChunkRecord:
    """Metadata for one completed media segment in the rolling buffer."""

    path: Path
    duration: float
    created_at: float


class ClipBufferRing:
    """Bounded rolling ring of completed media segments up to ``max_duration`` seconds."""

    def __init__(self, max_duration: float = DEFAULT_CLIP_DURATION) -> None:
        if max_duration < MIN_CLIP_DURATION or max_duration > MAX_CLIP_DURATION:
            raise ValueError(
                f"max_duration must be between {MIN_CLIP_DURATION} and {MAX_CLIP_DURATION}"
            )
        self.max_duration = float(max_duration)
        self._chunks: list[ChunkRecord] = []
        self._total_duration: float = 0.0

    @property
    def chunks(self) -> list[ChunkRecord]:
        """Return a shallow copy of retained chunks."""
        return list(self._chunks)

    @property
    def total_duration(self) -> float:
        """Total duration of retained chunks on disk."""
        return self._total_duration

    @property
    def cached_seconds(self) -> float:
        """Duration available to save, capped at ``max_duration``."""
        return min(self.max_duration, self._total_duration)

    def add_chunk(self, record: ChunkRecord, *, prune: bool = True) -> list[Path]:
        """Append a completed chunk and optionally prune expired chunks beyond ``max_duration``."""
        if record.duration <= 0:
            return []
        self._chunks.append(record)
        self._total_duration += record.duration
        removed: list[Path] = []
        if not prune:
            return removed
        # Keep the oldest chunk if dropping it would leave fewer than max_duration seconds.
        while (
            len(self._chunks) > 1
            and (self._total_duration - self._chunks[0].duration) >= self.max_duration
        ):
            oldest = self._chunks.pop(0)
            self._total_duration -= oldest.duration
            removed.append(oldest.path)
            try:
                oldest.path.unlink()
            except OSError:
                pass
        return removed

    def snapshot_for_save(self) -> tuple[list[ChunkRecord], float]:
        """Return ``(chunks, trim_start_seconds)`` covering at most ``max_duration``."""
        if not self._chunks:
            return [], 0.0
        trim_start = max(0.0, self._total_duration - self.max_duration)
        return list(self._chunks), trim_start

    def clear(self) -> None:
        """Delete all retained chunk files and reset ring state."""
        for chunk in self._chunks:
            try:
                chunk.path.unlink()
            except OSError:
                pass
        self._chunks.clear()
        self._total_duration = 0.0


def _concat_chunks_ffmpeg(
    chunks: list[ChunkRecord],
    trim_start: float,
    output_path: Path,
    *,
    is_video: bool,
    crf: int = 18,
    preset: str = "fast",
) -> Optional[str]:
    """Concatenate continuous segments and trim leading excess via FFmpeg."""
    if not chunks:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    concat_file = output_path.parent / f".{output_path.stem}_concat.txt"
    try:
        lines = [
            f"file '{str(chunk.path).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
            for chunk in chunks
        ]
        concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file)]
        if trim_start > 0.05:
            cmd += ["-ss", f"{trim_start:.3f}"]

        if is_video:
            if trim_start > 0.05:
                cmd += [
                    "-c:v",
                    "libx264",
                    "-preset",
                    preset,
                    "-crf",
                    str(crf),
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                ]
            else:
                cmd += ["-c", "copy"]
            cmd += ["-movflags", "+faststart"]
        else:
            if trim_start > 0.05:
                cmd += ["-codec:a", "libmp3lame", "-q:a", "2"]
            else:
                cmd += ["-c", "copy"]

        cmd.append(str(output_path))
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if result.returncode != 0 or not output_path.exists():
            console.print(
                f"[red]FFmpeg error saving recording: {result.stderr[-400:]}[/red]"
            )
            return None
        return str(output_path)
    except (OSError, subprocess.SubprocessError) as exc:
        console.print(f"[red]Could not save recording: {exc}[/red]")
        return None
    finally:
        try:
            concat_file.unlink()
        except OSError:
            pass


def _read_log_tail(log_path: Optional[Path], limit: int = 300) -> str:
    """Return the tail of a subprocess stderr log file if readable."""
    if log_path is None or not log_path.exists():
        return ""
    try:
        text = log_path.read_text(errors="replace").strip()
        return text[-limit:] if text else ""
    except OSError:
        return ""


def _stop_process_gracefully(proc: Optional[subprocess.Popen], timeout: float = 8.0) -> None:
    """Stop an ffmpeg/wf-recorder subprocess cleanly so it flushes the active segment."""
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class _BaseClipSession:
    """Continuous zero-cut rolling pre-buffer + forward recording session."""

    def __init__(
        self,
        config: Config,
        output_folder: str,
        clip_duration: Optional[int] = None,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        extension: str = "mp4",
        segment_extension: Optional[str] = None,
    ) -> None:
        self.config = config
        self.output_folder = output_folder
        self.clip_duration = clamp_clip_duration(
            config.clip_duration if clip_duration is None else clip_duration
        )
        self.chunk_seconds = max(2.0, float(chunk_seconds))
        self.extension = extension
        self.segment_extension = segment_extension or extension

        self.ring = ClipBufferRing(max_duration=self.clip_duration)
        self._temp_dir: Optional[Path] = None
        self._seen_segments: set[Path] = set()
        self._current_segment_started_at: float = 0.0
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._watcher_thread: Optional[threading.Thread] = None
        self._is_running: bool = False
        self._is_recording_forward: bool = False
        self._is_paused: bool = False
        self._prebuffer_seconds_locked: float = 0.0
        self._trim_start_locked: float = 0.0
        self._recording_started_at: float = 0.0
        self._error: Optional[str] = None
        self._last_output_path: Optional[str] = None
        self._active_recorder = None  # used when recorder_factory is injected in tests

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def is_recording_forward(self) -> bool:
        return self._is_recording_forward

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def last_output_path(self) -> Optional[str]:
        return self._last_output_path

    @property
    def prebuffer_seconds(self) -> float:
        with self._lock:
            if self._is_recording_forward:
                return self._prebuffer_seconds_locked
            return self.cached_seconds

    @property
    def recording_elapsed_seconds(self) -> float:
        with self._lock:
            if not self._is_recording_forward:
                return 0.0
            return max(0.0, time.monotonic() - self._recording_started_at)

    @property
    def cached_seconds(self) -> float:
        with self._lock:
            if self._is_recording_forward:
                return self._prebuffer_seconds_locked
            active_elapsed = (
                max(0.0, time.monotonic() - self._current_segment_started_at)
                if self._is_running
                else 0.0
            )
            return min(
                float(self.clip_duration),
                self.ring.cached_seconds + min(self.chunk_seconds, active_elapsed),
            )

    def _start_pipeline(self) -> bool:
        raise NotImplementedError

    def _stop_pipeline(self) -> Optional[Path]:
        """Stop the continuous capture pipeline; optionally return a single-file path (mock mode)."""
        raise NotImplementedError

    def _pause_pipeline(self, paused: bool) -> None:
        pass

    def _is_pipeline_alive(self) -> bool:
        return True

    def _save_concat(self, chunks: list[ChunkRecord], trim_start: float, out: Path) -> Optional[str]:
        raise NotImplementedError

    def _scan_segments(self) -> None:
        """Register completed segments from ``_temp_dir`` and prune old ones if pre-buffering."""
        if self._temp_dir is None or not self._temp_dir.exists():
            return
        files = sorted(self._temp_dir.glob(f"chunk_*.{self.segment_extension}"))
        if len(files) <= 1:
            return
        # Every file except the newest is complete; the newest is still being written.
        for seg_path in files[:-1]:
            if seg_path in self._seen_segments:
                continue
            if seg_path.stat().st_size <= 0:
                continue
            self._seen_segments.add(seg_path)
            self.ring.add_chunk(
                ChunkRecord(
                    path=seg_path,
                    duration=self.chunk_seconds,
                    created_at=time.time(),
                ),
                prune=not self._is_recording_forward,
            )
            self._current_segment_started_at = time.monotonic()

    def _watcher_loop(self) -> None:
        while not self._stop_event.wait(timeout=0.5):
            with self._lock:
                if not self._is_running:
                    break
                if not self._is_pipeline_alive():
                    self._error = self._error or "Capture process exited unexpectedly."
                    self._is_running = False
                    self._stop_event.set()
                    break
                self._scan_segments()

    def start(self) -> bool:
        """Start continuous background pre-buffer capture."""
        with self._lock:
            if self._is_running:
                return False
            self._error = None
            self._is_recording_forward = False
            self._is_paused = False
            self._prebuffer_seconds_locked = 0.0
            self._trim_start_locked = 0.0
            self._seen_segments.clear()
            self._stop_event.clear()
            self._temp_dir = Path(tempfile.mkdtemp(prefix="reccli_clip_"))
            if not self._start_pipeline():
                self._cleanup_temp_dir()
                return False
            self._current_segment_started_at = time.monotonic()
            self._is_running = True
            self._watcher_thread = threading.Thread(
                target=self._watcher_loop, daemon=True
            )
            self._watcher_thread.start()
            return True

    def promote_to_recording(self) -> bool:
        """Transition seamlessly from rolling pre-buffer into continuous recording without a cut."""
        with self._lock:
            if not self._is_running or self._is_recording_forward:
                return False
            self._scan_segments()
            now = time.monotonic()
            active_elapsed = min(
                self.chunk_seconds,
                max(0.0, now - self._current_segment_started_at),
            )
            total_pre = self.ring.total_duration + active_elapsed
            self._trim_start_locked = max(0.0, total_pre - float(self.clip_duration))
            self._prebuffer_seconds_locked = min(float(self.clip_duration), total_pre)
            self._recording_started_at = now
            self._is_recording_forward = True
            return True

    def pause(self) -> None:
        """Pause or resume the continuous capture pipeline after promotion."""
        with self._lock:
            if not self._is_recording_forward or not self._is_running:
                return
            self._is_paused = not self._is_paused
            self._pause_pipeline(self._is_paused)

    def stop_and_save(self, output_path: Optional[str] = None) -> Optional[str]:
        """Stop continuous capture and save [up to 2m pre-buffer] + [forward recording] as one file."""
        self._stop_event.set()
        if self._watcher_thread is not None and self._watcher_thread is not threading.current_thread():
            self._watcher_thread.join(timeout=10)
        self._watcher_thread = None

        with self._lock:
            if not self._is_running and not self.ring.chunks:
                return None
            if self._is_paused:
                self._is_paused = False
                self._pause_pipeline(False)

            mock_single = self._stop_pipeline()

            chunks: list[ChunkRecord] = []
            if self._temp_dir is not None and self._temp_dir.exists():
                for seg_path in sorted(
                    self._temp_dir.glob(f"chunk_*.{self.segment_extension}")
                ):
                    if seg_path.exists() and seg_path.stat().st_size > 0:
                        chunks.append(
                            ChunkRecord(
                                path=seg_path,
                                duration=self.chunk_seconds,
                                created_at=time.time(),
                            )
                        )
            if not chunks and mock_single is not None and mock_single.exists():
                chunks.append(
                    ChunkRecord(
                        path=mock_single,
                        duration=max(0.5, time.monotonic() - self._current_segment_started_at),
                        created_at=time.time(),
                    )
                )

            trim_start = (
                self._trim_start_locked
                if self._is_recording_forward
                else max(0.0, sum(c.duration for c in chunks) - float(self.clip_duration))
            )

            self._is_running = False
            self._is_recording_forward = False

        if not chunks:
            self.ring.clear()
            self._cleanup_temp_dir()
            return None

        if output_path is None:
            folder = ensure_output_folder(self.output_folder)
            filename = generate_filename(self.config.filename_format, self.extension)
            dest = unique_output_path(folder, filename)
        else:
            dest = Path(output_path)

        saved = self._save_concat(chunks, trim_start, dest)
        if not saved:
            self._error = (
                f"Failed to save recording; raw chunks preserved in {self._temp_dir}"
            )
            console.print(f"[yellow]{self._error}[/yellow]")
            return None

        self._last_output_path = saved
        for chunk in chunks:
            try:
                chunk.path.unlink()
            except OSError:
                pass
        self.ring.clear()
        self._cleanup_temp_dir()
        return saved

    def stop(self) -> None:
        """Cancel capture and remove all temporary buffer files."""
        self._stop_event.set()
        if self._watcher_thread is not None and self._watcher_thread is not threading.current_thread():
            self._watcher_thread.join(timeout=10)
        self._watcher_thread = None
        with self._lock:
            if self._is_paused:
                self._is_paused = False
                self._pause_pipeline(False)
            self._stop_pipeline()
            self._is_running = False
            self._is_recording_forward = False
            self.ring.clear()
            self._cleanup_temp_dir()

    def _cleanup_temp_dir(self) -> None:
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None


class ScreenClipSession(_BaseClipSession):
    """Continuous zero-cut screen+audio retroactive recording (up to 2-minute pre-buffer)."""

    def __init__(
        self,
        config: Config,
        output_folder: Optional[str] = None,
        *,
        record_system_audio: bool = True,
        record_mic: bool = False,
        clip_duration: Optional[int] = None,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        region: Optional[tuple[int, int, int, int]] = None,
        recorder_factory: Optional[Callable[..., object]] = None,
    ) -> None:
        super().__init__(
            config=config,
            output_folder=output_folder or config.output_folder,
            clip_duration=clip_duration,
            chunk_seconds=chunk_seconds,
            extension="mp4",
            segment_extension="mp4" if recorder_factory is not None else "mkv",
        )
        self.record_system_audio = record_system_audio
        self.record_mic = record_mic
        self.region = region
        self._recorder_factory = recorder_factory

        self._wf_process: Optional[subprocess.Popen] = None
        self._ffmpeg_process: Optional[subprocess.Popen] = None
        self._audio_ffmpeg_process: Optional[subprocess.Popen] = None
        self._audio_ffmpeg_log_path: Optional[Path] = None
        self._first_audio_at: Optional[float] = None
        self._first_video_at: Optional[float] = None
        self._feeder_thread: Optional[threading.Thread] = None
        self._feeder_stop = threading.Event()
        self._capture_monitor: Optional[dict[str, int]] = None

    def _build_audio_input_args(self) -> tuple[list[str], list[str], bool]:
        """Build continuous PulseAudio/PipeWire FFmpeg inputs so audio never restarts."""
        input_args: list[str] = []
        audio_sources: list[str] = []

        if self.record_system_audio:
            mon = _get_pipewire_monitor()
            if not mon:
                self._error = "No PipeWire/PulseAudio system audio monitor found."
                return [], [], False
            audio_sources.append(mon)

        if self.record_mic:
            mic = _get_pipewire_mic()
            if not mic:
                self._error = "No PipeWire/PulseAudio microphone source found."
                return [], [], False
            audio_sources.append(mic)

        for src in audio_sources:
            input_args += ["-f", "pulse", "-fragment_size", "4096", "-i", src]

        map_args: list[str] = []
        if len(audio_sources) == 2:
            map_args = [
                "-filter_complex",
                "[1:a]aresample=async=1,aformat=sample_rates=48000:channel_layouts=stereo[a0];"
                "[2:a]aresample=async=1,aformat=sample_rates=48000:channel_layouts=stereo[a1];"
                "[a0][a1]amix=inputs=2:duration=longest:normalize=0:dropout_transition=0,alimiter=limit=0.95[aout]",
                "-map",
                "0:v",
                "-map",
                "[aout]",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        elif len(audio_sources) == 1:
            map_args = [
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-af",
                "aresample=async=1,aformat=sample_rates=48000:channel_layouts=stereo",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        else:
            map_args = ["-map", "0:v", "-an"]

        return input_args, map_args, True

    def _start_pipeline(self) -> bool:
        assert self._temp_dir is not None
        if self._recorder_factory is not None:
            chunk_path = self._temp_dir / f"chunk_00001.{self.segment_extension}"
            rec = self._recorder_factory(
                config=self.config,
                output_path=str(chunk_path),
                record_system_audio=self.record_system_audio,
                record_mic=self.record_mic,
                region=self.region,
            )
            if not rec.initialize() or not rec.start():
                self._error = "Failed to start mock screen recorder."
                return False
            self._active_recorder = rec
            return True

        audio_inputs, map_args, ok = self._build_audio_input_args()
        if not ok:
            return False

        seg_pattern = str(self._temp_dir / f"chunk_%05d.{self.segment_extension}")
        crf = get_quality_crf(self.config.quality)
        preset = get_quality_preset(self.config.quality)
        fps = self.config.fps
        gop = max(fps, fps * 2)

        if os.environ.get("WAYLAND_DISPLAY"):
            if not shutil.which("wf-recorder"):
                self._error = "wf-recorder was not found on PATH."
                return False

            self._first_audio_at = None
            self._first_video_at = None

            # Start audio first and wait for the first audio bytes so video
            # does not run ahead of PipeWire/PulseAudio startup latency.
            if audio_inputs:
                a_seg_pattern = str(self._temp_dir / "achunk_%05d.mka")
                a_log = self._temp_dir / "audio_ffmpeg_stderr.log"
                self._audio_ffmpeg_log_path = a_log
                a_cmd = ["ffmpeg", "-y", *audio_inputs]
                if len(audio_inputs) >= 8:  # 2 pulse inputs (each has 4 tokens)
                    a_cmd += [
                        "-filter_complex",
                        "[0:a]aresample=async=1,aformat=sample_rates=48000:channel_layouts=stereo[a0];"
                        "[1:a]aresample=async=1,aformat=sample_rates=48000:channel_layouts=stereo[a1];"
                        "[a0][a1]amix=inputs=2:duration=longest:normalize=0:dropout_transition=0,alimiter=limit=0.95[aout]",
                        "-map",
                        "[aout]",
                    ]
                else:
                    a_cmd += [
                        "-af",
                        "aresample=async=1,aformat=sample_rates=48000:channel_layouts=stereo",
                    ]
                a_cmd += [
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-f",
                    "segment",
                    "-segment_time",
                    f"{self.chunk_seconds:.3f}",
                    "-reset_timestamps",
                    "1",
                    a_seg_pattern,
                ]
                a_err_f = open(a_log, "wb")
                try:
                    self._audio_ffmpeg_process = subprocess.Popen(
                        a_cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=a_err_f,
                    )
                except OSError as exc:
                    a_err_f.close()
                    self._error = f"Could not start ffmpeg audio segmenter: {exc}"
                    return False
                finally:
                    a_err_f.close()

                first_a = self._temp_dir / "achunk_00000.mka"
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline:
                    if self._audio_ffmpeg_process.poll() is not None:
                        tail = _read_log_tail(a_log)
                        self._error = (
                            f"Wayland audio capture exited immediately (audio: {tail})"
                            if tail
                            else "Wayland audio capture exited immediately."
                        )
                        self._audio_ffmpeg_process = None
                        return False
                    if first_a.exists() and first_a.stat().st_size > 0:
                        self._first_audio_at = time.monotonic()
                        break
                    time.sleep(0.05)

            wf_cmd = [
                "wf-recorder",
                "-y",
                "-D",
                "-r",
                str(fps),
                "-c",
                "libx264",
                "-p",
                f"crf={crf}",
                "-p",
                "preset=ultrafast",
                "-p",
                "tune=zerolatency",
                "-p",
                "threads=0",
                "-m",
                "matroska",
                "-f",
                "/dev/stdout",
            ]
            if self.region:
                x, y, w, h = self.region
                wf_cmd += ["-g", f"{x},{y} {w}x{h}"]
            wf_log = self._temp_dir / "wf_stderr.log"
            ff_log = self._temp_dir / "ffmpeg_stderr.log"
            self._wf_log_path = wf_log
            self._ffmpeg_log_path = ff_log
            wf_err_f = open(wf_log, "wb")
            ff_err_f = open(ff_log, "wb")
            try:
                self._wf_process = subprocess.Popen(
                    wf_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=wf_err_f,
                )
            except OSError as exc:
                wf_err_f.close()
                ff_err_f.close()
                self._error = f"Could not start wf-recorder: {exc}"
                _stop_process_gracefully(self._audio_ffmpeg_process)
                self._audio_ffmpeg_process = None
                return False

            # Decouple video segmenter from PipeWire audio so pulse I/O never
            # backpressures wf-recorder's stdout pipe (keeps full 60 fps).
            ff_cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "matroska",
                "-i",
                "pipe:0",
                "-map",
                "0:v",
                "-c:v",
                "copy",
                "-f",
                "segment",
                "-segment_time",
                f"{self.chunk_seconds:.3f}",
                "-reset_timestamps",
                "1",
                seg_pattern,
            ]
            try:
                self._ffmpeg_process = subprocess.Popen(
                    ff_cmd,
                    stdin=self._wf_process.stdout,
                    stdout=subprocess.DEVNULL,
                    stderr=ff_err_f,
                )
                if self._wf_process.stdout is not None:
                    self._wf_process.stdout.close()
            except OSError as exc:
                wf_err_f.close()
                ff_err_f.close()
                self._error = f"Could not start ffmpeg segmenter: {exc}"
                _stop_process_gracefully(self._wf_process)
                _stop_process_gracefully(self._audio_ffmpeg_process)
                self._wf_process = None
                self._audio_ffmpeg_process = None
                return False
            finally:
                wf_err_f.close()
                ff_err_f.close()

            first_v = self._temp_dir / f"chunk_00000.{self.segment_extension}"
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if self._wf_process.poll() is not None or self._ffmpeg_process.poll() is not None:
                    break
                if first_v.exists() and first_v.stat().st_size > 0:
                    self._first_video_at = time.monotonic()
                    break
                time.sleep(0.05)

            wf_dead = self._wf_process.poll() is not None
            ff_dead = self._ffmpeg_process.poll() is not None
            af_dead = (
                self._audio_ffmpeg_process is not None
                and self._audio_ffmpeg_process.poll() is not None
            )
            if wf_dead or ff_dead or af_dead:
                details = []
                if wf_dead and wf_log.exists():
                    wf_err = wf_log.read_text(errors="replace").strip()
                    if wf_err:
                        details.append(f"wf-recorder: {wf_err[-300:]}")
                if ff_dead and ff_log.exists():
                    ff_err = ff_log.read_text(errors="replace").strip()
                    if ff_err:
                        details.append(f"ffmpeg: {ff_err[-300:]}")
                if af_dead and self._audio_ffmpeg_log_path is not None:
                    af_err = _read_log_tail(self._audio_ffmpeg_log_path)
                    if af_err:
                        details.append(f"audio: {af_err}")
                self._error = (
                    "Wayland continuous capture exited immediately"
                    + (f" ({'; '.join(details)})" if details else ".")
                )
                _stop_process_gracefully(self._wf_process)
                _stop_process_gracefully(self._ffmpeg_process)
                _stop_process_gracefully(self._audio_ffmpeg_process)
                self._wf_process = None
                self._ffmpeg_process = None
                self._audio_ffmpeg_process = None
                return False
            return True

        # X11 continuous capture via mss -> single ffmpeg segmenter
        if mss is None:
            self._error = "mss is not installed. Run: pip install mss"
            return False
        try:
            with mss.mss() as sct:
                mon = sct.monitors[1]
                if self.region:
                    x, y, w, h = self.region
                    cap = {
                        "left": mon["left"] + x,
                        "top": mon["top"] + y,
                        "width": w if w % 2 == 0 else w - 1,
                        "height": h if h % 2 == 0 else h - 1,
                    }
                else:
                    cap = {
                        "left": mon["left"],
                        "top": mon["top"],
                        "width": mon["width"] if mon["width"] % 2 == 0 else mon["width"] - 1,
                        "height": mon["height"] if mon["height"] % 2 == 0 else mon["height"] - 1,
                    }
                self._capture_monitor = cap
        except Exception as exc:
            self._error = f"Could not query screen dimensions: {exc}"
            return False

        ff_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgra",
            "-video_size",
            f"{self._capture_monitor['width']}x{self._capture_monitor['height']}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            *audio_inputs,
            *map_args,
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-g",
            str(gop),
            "-keyint_min",
            str(fps),
            "-sc_threshold",
            "0",
            "-f",
            "segment",
            "-segment_time",
            f"{self.chunk_seconds:.3f}",
            "-reset_timestamps",
            "1",
            seg_pattern,
        ]
        ff_log = self._temp_dir / "ffmpeg_stderr.log"
        self._ffmpeg_log_path = ff_log
        ff_err_f = open(ff_log, "wb")
        try:
            self._ffmpeg_process = subprocess.Popen(
                ff_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=ff_err_f,
            )
        except OSError as exc:
            ff_err_f.close()
            self._error = f"Could not start ffmpeg segmenter: {exc}"
            return False
        finally:
            ff_err_f.close()

        time.sleep(0.2)
        if self._ffmpeg_process.poll() is not None:
            tail = _read_log_tail(ff_log)
            self._error = (
                f"X11 continuous capture exited immediately (ffmpeg: {tail})"
                if tail
                else "X11 continuous capture exited immediately."
            )
            self._ffmpeg_process = None
            return False

        self._feeder_stop.clear()
        self._feeder_thread = threading.Thread(
            target=self._x11_feeder_loop, daemon=True
        )
        self._feeder_thread.start()
        return True

    def _x11_feeder_loop(self) -> None:
        assert self._capture_monitor is not None
        assert self._ffmpeg_process is not None
        frame_interval = 1.0 / max(1, self.config.fps)
        next_frame_at = time.perf_counter()
        last_frame: Optional[bytes] = None
        try:
            with mss.mss() as sct:
                while not self._feeder_stop.is_set():
                    if self._is_paused:
                        time.sleep(0.05)
                        next_frame_at = time.perf_counter()
                        continue
                    now = time.perf_counter()
                    if now < next_frame_at:
                        time.sleep(min(0.02, next_frame_at - now))
                        continue
                    img = sct.grab(self._capture_monitor)
                    last_frame = bytes(img.bgra)
                    while next_frame_at <= now and not self._feeder_stop.is_set():
                        if self._ffmpeg_process.poll() is not None:
                            return
                        if self._ffmpeg_process.stdin is not None:
                            self._ffmpeg_process.stdin.write(last_frame)
                        next_frame_at += frame_interval
        except (OSError, ValueError):
            pass

    def _scan_segments(self) -> None:
        super()._scan_segments()
        if self._temp_dir is None or self._is_recording_forward:
            return
        v_files = sorted(self._temp_dir.glob(f"chunk_*.{self.segment_extension}"))
        a_files = sorted(self._temp_dir.glob("achunk_*.mka"))
        if v_files and len(a_files) > len(v_files):
            for extra in a_files[: len(a_files) - len(v_files)]:
                try:
                    extra.unlink()
                except OSError:
                    pass

    def _is_pipeline_alive(self) -> bool:
        if self._active_recorder is not None:
            return True
        if self._wf_process is not None and self._wf_process.poll() is not None:
            tail = _read_log_tail(getattr(self, "_wf_log_path", None))
            if tail:
                self._error = f"wf-recorder exited unexpectedly: {tail}"
            return False
        if self._ffmpeg_process is not None and self._ffmpeg_process.poll() is not None:
            tail = _read_log_tail(getattr(self, "_ffmpeg_log_path", None))
            if tail:
                self._error = f"ffmpeg exited unexpectedly: {tail}"
            return False
        if (
            self._audio_ffmpeg_process is not None
            and self._audio_ffmpeg_process.poll() is not None
        ):
            tail = _read_log_tail(getattr(self, "_audio_ffmpeg_log_path", None))
            if tail:
                self._error = f"audio ffmpeg exited unexpectedly: {tail}"
            return False
        return True

    def _pause_pipeline(self, paused: bool) -> None:
        if self._active_recorder is not None:
            pause_fn = getattr(self._active_recorder, "pause", None)
            if pause_fn is not None:
                pause_fn()
            return
        sig = signal.SIGSTOP if paused else signal.SIGCONT
        for proc in (self._wf_process, self._ffmpeg_process, self._audio_ffmpeg_process):
            if proc is not None and proc.poll() is None:
                try:
                    os.kill(proc.pid, sig)
                except OSError:
                    pass

    def _stop_pipeline(self) -> Optional[Path]:
        if self._active_recorder is not None:
            rec = self._active_recorder
            self._active_recorder = None
            out = rec.stop()
            return Path(out) if out else None

        self._feeder_stop.set()
        if self._feeder_thread is not None and self._feeder_thread is not threading.current_thread():
            self._feeder_thread.join(timeout=5)
        self._feeder_thread = None

        if self._audio_ffmpeg_process is not None:
            _stop_process_gracefully(self._audio_ffmpeg_process)
            self._audio_ffmpeg_process = None

        if self._wf_process is not None:
            _stop_process_gracefully(self._wf_process)
            self._wf_process = None
            if self._ffmpeg_process is not None:
                try:
                    self._ffmpeg_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    _stop_process_gracefully(self._ffmpeg_process)
                self._ffmpeg_process = None
        elif self._ffmpeg_process is not None:
            if self._ffmpeg_process.stdin is not None:
                try:
                    self._ffmpeg_process.stdin.close()
                except OSError:
                    pass
            try:
                self._ffmpeg_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _stop_process_gracefully(self._ffmpeg_process)
            self._ffmpeg_process = None
        return None

    def _save_concat(self, chunks: list[ChunkRecord], trim_start: float, out: Path) -> Optional[str]:
        audio_chunks = (
            sorted(self._temp_dir.glob("achunk_*.mka"))
            if self._temp_dir is not None and self._temp_dir.exists()
            else []
        )
        audio_chunks = [p for p in audio_chunks if p.exists() and p.stat().st_size > 0]
        if not audio_chunks:
            return _concat_chunks_ffmpeg(
                chunks,
                trim_start,
                out,
                is_video=True,
                crf=get_quality_crf(self.config.quality),
                preset=get_quality_preset(self.config.quality),
            )

        out.parent.mkdir(parents=True, exist_ok=True)
        v_concat = out.parent / f".{out.stem}_vconcat.txt"
        a_concat = out.parent / f".{out.stem}_aconcat.txt"
        saved = False
        try:
            v_lines = [
                f"file '{str(c.path).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                for c in chunks
            ]
            a_lines = [
                f"file '{str(p).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
                for p in audio_chunks
            ]
            v_concat.write_text("\n".join(v_lines) + "\n", encoding="utf-8")
            a_concat.write_text("\n".join(a_lines) + "\n", encoding="utf-8")

            av_offset = 0.0
            if self._first_video_at is not None and self._first_audio_at is not None:
                av_offset = self._first_video_at - self._first_audio_at

            cmd = ["ffmpeg", "-y"]
            if av_offset < -0.05:
                cmd += ["-ss", f"{abs(av_offset):.3f}"]
            cmd += ["-f", "concat", "-safe", "0", "-i", str(v_concat)]
            if av_offset > 0.05:
                cmd += ["-ss", f"{av_offset:.3f}"]
            cmd += ["-f", "concat", "-safe", "0", "-i", str(a_concat)]

            if trim_start > 0.05:
                cmd += [
                    "-ss",
                    f"{trim_start:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    get_quality_preset(self.config.quality),
                    "-crf",
                    str(get_quality_crf(self.config.quality)),
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                ]
            elif av_offset > 0.05:
                # Re-encode only the trimmed audio stream so video stays copy-fast.
                cmd += ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
            elif av_offset < -0.05:
                cmd += [
                    "-c:v",
                    "libx264",
                    "-preset",
                    get_quality_preset(self.config.quality),
                    "-crf",
                    str(get_quality_crf(self.config.quality)),
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "copy",
                ]
            else:
                cmd += ["-c", "copy"]
            cmd += ["-map", "0:v:0", "-map", "1:a:0", "-shortest", "-movflags", "+faststart", str(out)]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if result.returncode != 0 or not out.exists():
                console.print(f"[red]FFmpeg error saving recording: {result.stderr[-400:]}[/red]")
                return None
            saved = True
            return str(out)
        except (OSError, subprocess.SubprocessError) as exc:
            console.print(f"[red]Could not save recording: {exc}[/red]")
            return None
        finally:
            for f in (v_concat, a_concat):
                try:
                    f.unlink()
                except OSError:
                    pass
            if saved:
                for p in audio_chunks:
                    try:
                        p.unlink()
                    except OSError:
                        pass


class AudioClipSession(_BaseClipSession):
    """Continuous zero-cut audio retroactive recording (up to 2-minute pre-buffer)."""

    def __init__(
        self,
        config: Config,
        output_folder: Optional[str] = None,
        *,
        record_system: bool = True,
        record_mic: bool = False,
        clip_duration: Optional[int] = None,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        recorder_factory: Optional[Callable[..., object]] = None,
    ) -> None:
        super().__init__(
            config=config,
            output_folder=output_folder or config.output_folder,
            clip_duration=clip_duration,
            chunk_seconds=chunk_seconds,
            extension="mp3",
            segment_extension="mp3",
        )
        self.record_system = record_system
        self.record_mic = record_mic
        self._recorder_factory = recorder_factory
        self._ffmpeg_process: Optional[subprocess.Popen] = None

    def _start_pipeline(self) -> bool:
        assert self._temp_dir is not None
        if self._recorder_factory is not None:
            chunk_path = self._temp_dir / f"chunk_00001.{self.segment_extension}"
            rec = self._recorder_factory(
                output_path=str(chunk_path),
                record_system=self.record_system,
                record_mic=self.record_mic,
            )
            if not rec.initialize() or not rec.start():
                self._error = "Failed to start mock audio recorder."
                return False
            self._active_recorder = rec
            return True

        sources: list[str] = []
        if self.record_system:
            mon = _get_pipewire_monitor()
            if not mon:
                self._error = "No PipeWire/PulseAudio system audio monitor found."
                return False
            sources.append(mon)
        if self.record_mic:
            mic = _get_pipewire_mic()
            if not mic:
                self._error = "No PipeWire/PulseAudio microphone source found."
                return False
            sources.append(mic)
        if not sources:
            self._error = "No audio source selected."
            return False

        cmd = ["ffmpeg", "-y"]
        for src in sources:
            cmd += ["-f", "pulse", "-fragment_size", "4096", "-i", src]
        if len(sources) == 2:
            cmd += [
                "-filter_complex",
                "[0:a]aresample=async=1:first_pts=0,aformat=sample_rates=48000:channel_layouts=stereo[a0];"
                "[1:a]aresample=async=1:first_pts=0,aformat=sample_rates=48000:channel_layouts=stereo[a1];"
                "[a0][a1]amix=inputs=2:duration=longest:normalize=0:dropout_transition=0,alimiter=limit=0.95[aout]",
                "-map",
                "[aout]",
            ]
        else:
            cmd += [
                "-af",
                "aresample=async=1:first_pts=0,aformat=sample_rates=48000:channel_layouts=stereo",
            ]

        seg_pattern = str(self._temp_dir / f"chunk_%05d.{self.segment_extension}")
        cmd += [
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "2",
            "-f",
            "segment",
            "-segment_time",
            f"{self.chunk_seconds:.3f}",
            "-reset_timestamps",
            "1",
            seg_pattern,
        ]
        ff_log = self._temp_dir / "ffmpeg_stderr.log"
        self._ffmpeg_log_path = ff_log
        ff_err_f = open(ff_log, "wb")
        try:
            self._ffmpeg_process = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=ff_err_f,
            )
        except OSError as exc:
            ff_err_f.close()
            self._error = f"Could not start ffmpeg audio segmenter: {exc}"
            return False
        finally:
            ff_err_f.close()

        time.sleep(0.2)
        if self._ffmpeg_process.poll() is not None:
            tail = _read_log_tail(ff_log)
            self._error = (
                f"Audio segmenter exited immediately (ffmpeg: {tail})"
                if tail
                else "Audio segmenter exited immediately."
            )
            self._ffmpeg_process = None
            return False
        return True

    def _is_pipeline_alive(self) -> bool:
        if self._active_recorder is not None:
            return True
        if self._ffmpeg_process is not None and self._ffmpeg_process.poll() is not None:
            tail = _read_log_tail(getattr(self, "_ffmpeg_log_path", None))
            if tail:
                self._error = f"Audio segmenter exited unexpectedly: {tail}"
            return False
        return True

    def _pause_pipeline(self, paused: bool) -> None:
        if self._active_recorder is not None:
            pause_fn = getattr(self._active_recorder, "pause", None)
            if pause_fn is not None:
                pause_fn()
            return
        if self._ffmpeg_process is not None and self._ffmpeg_process.poll() is None:
            try:
                os.kill(
                    self._ffmpeg_process.pid,
                    signal.SIGSTOP if paused else signal.SIGCONT,
                )
            except OSError:
                pass

    def _stop_pipeline(self) -> Optional[Path]:
        if self._active_recorder is not None:
            rec = self._active_recorder
            self._active_recorder = None
            out = rec.stop()
            return Path(out) if out else None

        _stop_process_gracefully(self._ffmpeg_process)
        self._ffmpeg_process = None
        return None

    def _save_concat(self, chunks: list[ChunkRecord], trim_start: float, out: Path) -> Optional[str]:
        return _concat_chunks_ffmpeg(
            chunks,
            trim_start,
            out,
            is_video=False,
        )
