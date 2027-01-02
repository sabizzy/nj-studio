import struct
import wave
from unittest.mock import patch

import pytest

from engine.audio.motion_sfx import render


def test_tick_starts_at_its_frame_and_pans_right(tmp_path):
    path = tmp_path / "tick.wav"
    cues = [(1, "tick", -6, 1)]
    render(path, cues, frames=2, fps=60, seed=7)
    with wave.open(str(path), "rb") as stream:
        assert (stream.getnchannels(), stream.getsampwidth()) == (2, 2)
        assert (stream.getframerate(), stream.getnframes()) == (48000, 1600)
        assert stream.readframes(800) == bytes(800 * 4)
        left, right = zip(*struct.iter_unpack("<hh", stream.readframes(800)))
        assert not any(left)
        assert any(right)

    repeat = tmp_path / "repeat.wav"
    render(repeat, cues, frames=2, fps=60, seed=7)
    assert repeat.read_bytes() == path.read_bytes()


def test_no_cues_produces_silence(tmp_path):
    path = tmp_path / "empty.wav"
    render(path, [], frames=1, fps=24)
    with wave.open(str(path), "rb") as stream:
        assert stream.getnframes() == 2000
        assert stream.readframes(2000) == bytes(2000 * 4)


@pytest.mark.parametrize("frames, fps", [(0, 60), (1, 0)])
def test_invalid_timeline(tmp_path, frames, fps):
    with pytest.raises(ValueError, match="Invalid timeline"):
        render(tmp_path / "bad.wav", [], frames, fps)


@pytest.mark.parametrize("frame, pan", [(-1, 0), (2, 0), (0, -1.1), (0, 1.1)])
def test_invalid_cue(tmp_path, frame, pan):
    path = tmp_path / "bad.wav"
    with pytest.raises(ValueError, match="Invalid frame or pan"):
        render(path, [(frame, "tick", -6, pan)], frames=2)
    assert not path.exists()


def test_missing_output_directory(tmp_path):
    path = tmp_path / "missing" / "out.wav"
    with patch.object(wave, "open", side_effect=FileNotFoundError) as writer:
        with pytest.raises(FileNotFoundError):
            render(path, [], frames=1)
    writer.assert_called_once_with(str(path), "wb")
