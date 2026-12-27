"""Rolling replay-clip buffer for RecCLI (Medal-style up to 2 minutes)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from rich.console import Console

from audio import AudioRecorder
from config import (
    DEFAULT_CLIP_DURATION,
    MAX_CLIP_DURATION,
    MIN_CLIP_DURATION,
    Config,
)
from recorder import ScreenRecorder
from utils import ensure_output_folder, generate_filename, unique_output_path

console = Console()

DEFAULT_CHUNK_SECONDS: float = 10.0


def clamp_clip_duration(value: object) -> int:
    """Validate and return clip duration in seconds (10..120), defaulting to 120."""
    if type(value) is not int or value < MIN_CLIP_DURATION or value > MAX_CLIP_DURATION:
        return DEFAULT_CLIP_DURATION
    return value


@dataclass
class ChunkRecord:
    """Metadata for one completed media chunk in the rolling buffer."""

    path: Path
    duration: float
    created_at: float


class ClipBufferRing:
    """Bounded rolling ring of completed media chunks up to ``max_duration`` seconds."""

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

    def add_chunk(self, record: ChunkRecord) -> list[Path]:
        """Append a completed chunk and prune expired chunks beyond ``max_duration``."""
        if record.duration <= 0:
            return []
        self._chunks.append(record)
        self._total_duration += record.duration
        removed: list[Path] = []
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
    """Concatenate rolling chunks and trim leading excess via FFmpeg."""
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
                f"[red]FFmpeg error saving clip: {result.stderr[-400:]}[/red]"
            )
            return None
        return str(output_path)
    except (OSError, subprocess.SubprocessError) as exc:
        console.print(f"[red]Could not save clip: {exc}[/red]")
        return None
    finally:
        try:
            concat_file.unlink()
        except OSError:
            pass


class _BaseClipSession:
    """Shared rolling-chunk lifecycle for screen and audio clip buffers."""

    def __init__(
        self,
        config: Config,
        output_folder: str,
        clip_duration: Optional[int] = None,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        extension: str = "mp4",
    ) -> None:
        self.config = config
        self.output_folder = output_folder
        self.clip_duration = clamp_clip_duration(
            config.clip_duration if clip_duration is None else clip_duration
        )
        self.chunk_seconds = max(2.0, float(chunk_seconds))
        self.extension = extension

        self.ring = ClipBufferRing(max_duration=self.clip_duration)
        self._temp_dir: Optional[Path] = None
        self._chunk_index: int = 0
        self._active_recorder = None
        self._active_started_at: float = 0.0
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._is_running: bool = False
        self._is_recording_forward: bool = False
        self._prebuffer_seconds_locked: float = 0.0
        self._trim_start_locked: float = 0.0
        self._recording_started_at: float = 0.0
        self._error: Optional[str] = None
        self._last_output_path: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def is_recording_forward(self) -> bool:
        return self._is_recording_forward

    @property
    def is_paused(self) -> bool:
        with self._lock:
            if self._is_recording_forward and self._active_recorder is not None:
                return bool(getattr(self._active_recorder, "is_paused", False))
            return False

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
            if self._active_recorder is not None and hasattr(
                self._active_recorder, "elapsed_time"
            ):
                return max(0.0, float(self._active_recorder.elapsed_time) - (
                    self._recording_started_at - self._active_started_at
                ))
            return max(0.0, time.monotonic() - self._recording_started_at)

    @property
    def cached_seconds(self) -> float:
        with self._lock:
            if self._is_recording_forward:
                return self._prebuffer_seconds_locked
            active_elapsed = 0.0
            if self._is_running and self._active_recorder is not None:
                active_elapsed = max(0.0, time.monotonic() - self._active_started_at)
            return min(float(self.clip_duration), self.ring.cached_seconds + active_elapsed)

    def _new_chunk_recorder(self, chunk_path: Path):
        raise NotImplementedError

    def _save_concat(self, chunks: list[ChunkRecord], trim_start: float, out: Path) -> Optional[str]:
        raise NotImplementedError

    def _next_chunk_path(self) -> Path:
        assert self._temp_dir is not None
        self._chunk_index += 1
        return self._temp_dir / f"chunk_{self._chunk_index:05d}.{self.extension}"

    def _start_next_chunk(self) -> bool:
        chunk_path = self._next_chunk_path()
        rec = self._new_chunk_recorder(chunk_path)
        if not rec.initialize():
            self._error = "Failed to initialize clip chunk recorder."
            return False
        if not rec.start():
            self._error = "Failed to start clip chunk recorder."
            return False
        self._active_recorder = rec
        self._active_started_at = time.monotonic()
        return True

    def _rotate_active_chunk(self, *, start_next: bool) -> Optional[ChunkRecord]:
        with self._lock:
            rec = self._active_recorder
            started_at = self._active_started_at
            self._active_recorder = None
            record: Optional[ChunkRecord] = None
            if rec is not None:
                elapsed = max(0.0, time.monotonic() - started_at)
                finalized = rec.stop()
                if finalized and Path(finalized).exists() and Path(finalized).stat().st_size > 0:
                    record = ChunkRecord(
                        path=Path(finalized),
                        duration=max(0.5, elapsed),
                        created_at=time.time(),
                    )
                    self.ring.add_chunk(record)
            if start_next and not self._stop_event.is_set():
                if not self._start_next_chunk():
                    self._stop_event.set()
                    self._is_running = False
            return record

    def _rotation_loop(self) -> None:
        while not self._stop_event.wait(timeout=self.chunk_seconds):
            if self._stop_event.is_set() or self._is_recording_forward:
                break
            self._rotate_active_chunk(start_next=True)

    def start(self) -> bool:
        """Start background rolling pre-buffer capture."""
        with self._lock:
            if self._is_running:
                return False
            self._error = None
            self._is_recording_forward = False
            self._prebuffer_seconds_locked = 0.0
            self._trim_start_locked = 0.0
            self._stop_event.clear()
            self._temp_dir = Path(tempfile.mkdtemp(prefix="reccli_clip_"))
            if not self._start_next_chunk():
                self._cleanup_temp_dir()
                return False
            self._is_running = True
            self._worker = threading.Thread(
                target=self._rotation_loop, daemon=True
            )
            self._worker.start()
            return True

    def promote_to_recording(self) -> bool:
        """Transition seamlessly from rolling pre-buffer into continuous recording without a cut."""
        with self._lock:
            if not self._is_running or self._is_recording_forward:
                return False
            now = time.monotonic()
            active_pre_elapsed = (
                max(0.0, now - self._active_started_at)
                if self._active_recorder is not None
                else 0.0
            )
            total_pre = self.ring.total_duration + active_pre_elapsed
            self._trim_start_locked = max(0.0, total_pre - float(self.clip_duration))
            self._prebuffer_seconds_locked = min(float(self.clip_duration), total_pre)
            self._recording_started_at = now
            self._is_recording_forward = True
            return True

    def pause(self) -> None:
        """Pause or resume the active recording after promotion."""
        with self._lock:
            if self._is_recording_forward and self._active_recorder is not None:
                pause_fn = getattr(self._active_recorder, "pause", None)
                if pause_fn is not None:
                    pause_fn()

    def stop_and_save(self, output_path: Optional[str] = None) -> Optional[str]:
        """Stop recording and save one continuous file: [up to 2m pre-buffer] + [forward recording]."""
        self._stop_event.set()
        if self._worker is not None and self._worker is not threading.current_thread():
            self._worker.join(timeout=10)
        self._worker = None

        with self._lock:
            if not self._is_running and not self.ring.chunks:
                return None

            # Stop the active continuous recorder without pruning the ring.
            rec = self._active_recorder
            started_at = self._active_started_at
            self._active_recorder = None
            chunks = list(self.ring.chunks)
            if rec is not None:
                elapsed = max(0.0, time.monotonic() - started_at)
                finalized = rec.stop()
                if finalized and Path(finalized).exists() and Path(finalized).stat().st_size > 0:
                    chunks.append(
                        ChunkRecord(
                            path=Path(finalized),
                            duration=max(0.5, elapsed),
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
        # Clean up temp chunk files and temp dir only after a successful save.
        for chunk in chunks:
            try:
                chunk.path.unlink()
            except OSError:
                pass
        self.ring.clear()
        self._cleanup_temp_dir()
        return saved

    def stop(self) -> None:
        """Cancel rolling pre-buffer capture and remove all temporary buffer files."""
        self._stop_event.set()
        if self._worker is not None and self._worker is not threading.current_thread():
            self._worker.join(timeout=10)
        self._worker = None
        with self._lock:
            self._rotate_active_chunk(start_next=False)
            self._is_running = False
            self._is_recording_forward = False
            self.ring.clear()
            self._cleanup_temp_dir()

    def _cleanup_temp_dir(self) -> None:
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None


class ScreenClipSession(_BaseClipSession):
    """Medal-style rolling screen+audio clip buffer (up to 2 minutes)."""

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
        recorder_factory: Optional[Callable[..., ScreenRecorder]] = None,
    ) -> None:
        super().__init__(
            config=config,
            output_folder=output_folder or config.output_folder,
            clip_duration=clip_duration,
            chunk_seconds=chunk_seconds,
            extension="mp4",
        )
        self.record_system_audio = record_system_audio
        self.record_mic = record_mic
        self.region = region
        self._recorder_factory = recorder_factory or ScreenRecorder

    def _new_chunk_recorder(self, chunk_path: Path):
        return self._recorder_factory(
            config=self.config,
            output_path=str(chunk_path),
            record_system_audio=self.record_system_audio,
            record_mic=self.record_mic,
            region=self.region,
        )

    def _save_concat(self, chunks: list[ChunkRecord], trim_start: float, out: Path) -> Optional[str]:
        from utils import get_quality_crf, get_quality_preset

        return _concat_chunks_ffmpeg(
            chunks,
            trim_start,
            out,
            is_video=True,
            crf=get_quality_crf(self.config.quality),
            preset=get_quality_preset(self.config.quality),
        )


class AudioClipSession(_BaseClipSession):
    """Rolling audio-only clip buffer (up to 2 minutes)."""

    def __init__(
        self,
        config: Config,
        output_folder: Optional[str] = None,
        *,
        record_system: bool = True,
        record_mic: bool = False,
        clip_duration: Optional[int] = None,
        chunk_seconds: float = DEFAULT_CHUNK_SECONDS,
        recorder_factory: Optional[Callable[..., AudioRecorder]] = None,
    ) -> None:
        super().__init__(
            config=config,
            output_folder=output_folder or config.output_folder,
            clip_duration=clip_duration,
            chunk_seconds=chunk_seconds,
            extension="mp3",
        )
        self.record_system = record_system
        self.record_mic = record_mic
        self._recorder_factory = recorder_factory or AudioRecorder

    def _new_chunk_recorder(self, chunk_path: Path):
        return self._recorder_factory(
            output_path=str(chunk_path),
            record_system=self.record_system,
            record_mic=self.record_mic,
        )

    def _save_concat(self, chunks: list[ChunkRecord], trim_start: float, out: Path) -> Optional[str]:
        return _concat_chunks_ffmpeg(
            chunks,
            trim_start,
            out,
            is_video=False,
        )
