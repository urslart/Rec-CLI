"""Property checks for clip.py and config.py."""

import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clip
from clip import ChunkRecord, ClipBufferRing, ScreenClipSession, clamp_clip_duration
from config import Config


def check_clip_duration_invariant() -> None:
    samples = [0, 1, 9, 10, 30, 120, 121, 999, -5, "120", None, True, False, 15.5]
    for val in samples:
        clamped = clamp_clip_duration(val)
        assert 10 <= clamped <= 120, f"clamp_clip_duration({val!r}) -> {clamped}"
        cfg = Config.from_dict({"clip_duration": val})
        assert 10 <= cfg.clip_duration <= 120, f"Config.from_dict({val!r}) -> {cfg.clip_duration}"


def check_ring_bound_invariant() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for max_dur in (10, 30, 120):
            ring = ClipBufferRing(max_duration=max_dur)
            for i in range(20):
                p = Path(tmp) / f"c_{max_dur}_{i}.mp4"
                p.write_bytes(b"x")
                ring.add_chunk(ChunkRecord(path=p, duration=10.0, created_at=time.time()))
                assert ring.cached_seconds <= max_dur
                if len(ring.chunks) > 1:
                    assert (ring.total_duration - ring.chunks[0].duration) < max_dur
            ring.clear()


def check_promote_and_cleanup() -> None:
    class _FakeRec:
        def __init__(self, **kwargs):
            self.output_path = kwargs["output_path"]
        def initialize(self):
            return True
        def start(self):
            Path(self.output_path).write_bytes(b"x")
            return True
        def stop(self):
            return self.output_path

    with tempfile.TemporaryDirectory() as tmp:
        session = ScreenClipSession(
            Config(output_folder=tmp, clip_duration=120),
            output_folder=tmp,
            chunk_seconds=60.0,
            recorder_factory=lambda **kw: _FakeRec(**kw),
        )
        assert not session.promote_to_recording(), "promote before start must fail"
        assert session.start()
        temp_dir = session._temp_dir
        assert session.promote_to_recording(), "promote while running must succeed"
        assert not session.promote_to_recording(), "double promote must refuse"
        with patch.object(clip, "_concat_chunks_ffmpeg", side_effect=lambda c, t, o, **k: (o.write_bytes(b"ok"), str(o))[1]):
            out = session.stop_and_save()
            assert out is not None and Path(out).exists()
        assert not session.is_running
        assert not temp_dir.exists()


if __name__ == "__main__":
    try:
        check_clip_duration_invariant()
        check_ring_bound_invariant()
        check_promote_and_cleanup()
    except AssertionError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
    print("ALL_PROPERTIES_HOLD")
