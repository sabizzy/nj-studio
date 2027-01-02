"""Unit coverage for the 3-tier audio mixer / sidechain ducker.

The module is stdlib-only, so it is loaded by path (matching
tests/test_caption_aligner.py). Every ffmpeg/ffprobe call is mocked via
``run_cmd`` (or the module helpers that wrap it), so no audio files,
ffmpeg install, or network access is required. Importing the module
creates its cache directory relative to the cwd, so the import runs
inside a temporary directory to keep the checkout clean.
"""

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "engine" / "audio" / "mix_and_duck.py"
)
spec = importlib.util.spec_from_file_location("mix_and_duck", MODULE_PATH)
assert spec is not None and spec.loader is not None
mix = importlib.util.module_from_spec(spec)
_cwd = os.getcwd()
with tempfile.TemporaryDirectory() as _tmp:
    os.chdir(_tmp)
    try:
        spec.loader.exec_module(mix)
    finally:
        os.chdir(_cwd)


def result(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    monkeypatch.setattr(mix, "CACHE_DIR", cache)
    return cache


@pytest.fixture
def vo_file(tmp_path):
    vo = tmp_path / "master_vo.wav"
    vo.write_bytes(b"fake wav")
    return vo


def stub_mix(monkeypatch, duration=12.5, manifest=None):
    """Stub the probe/manifest lookups and record every ffmpeg call."""
    monkeypatch.setattr(mix, "get_audio_duration", Mock(return_value=duration))
    monkeypatch.setattr(mix, "load_sfx_manifest", Mock(return_value=manifest))
    run = Mock(return_value=result())
    monkeypatch.setattr(mix, "run_cmd", run)
    return run


def final_cmd(run):
    return run.call_args_list[-1].args[0]


def filter_of(cmd):
    return cmd[cmd.index("-filter_complex") + 1]


# ---------------------------------------------------------------------------
# run_cmd / get_audio_duration
# ---------------------------------------------------------------------------


def test_run_cmd_delegates_with_utf8_decoding(monkeypatch):
    fake_run = Mock(return_value=result(stdout="ok"))
    monkeypatch.setattr(mix.subprocess, "run", fake_run)

    assert mix.run_cmd(["ffmpeg", "-version"]).stdout == "ok"
    fake_run.assert_called_once_with(
        ["ffmpeg", "-version"],
        stdout=mix.subprocess.PIPE,
        stderr=mix.subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [
        ("12.5\n", 12.5),
        ("  3.25  ", 3.25),
        ("0", 0.0),
        ("", 0.0),  # empty probe output
        ("not-a-number", 0.0),  # invalid probe output
        ("-2.5", -2.5),  # parsed as-is; the caller guards <= 0
    ],
)
def test_get_audio_duration_parses_ffprobe_output(monkeypatch, stdout, expected):
    run = Mock(return_value=result(stdout=stdout))
    monkeypatch.setattr(mix, "run_cmd", run)

    assert mix.get_audio_duration("vo.wav") == expected
    cmd = run.call_args.args[0]
    assert cmd[0] == "ffprobe"
    assert "format=duration" in cmd
    assert cmd[-1] == "vo.wav"


# ---------------------------------------------------------------------------
# load_sfx_manifest
# ---------------------------------------------------------------------------


def test_load_sfx_manifest_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(mix, "MANIFEST_PATH", tmp_path / "nope.json")
    assert mix.load_sfx_manifest() is None


def test_load_sfx_manifest_valid_json(tmp_path, monkeypatch):
    path = tmp_path / "sfx_manifest.json"
    payload = {"categories": {"sub_boom": {"files": [{"path": "boom.wav"}]}}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(mix, "MANIFEST_PATH", path)

    assert mix.load_sfx_manifest() == payload


@pytest.mark.parametrize("contents", ["", "{not json", "[1, 2"])
def test_load_sfx_manifest_invalid_json_returns_none(
    tmp_path, monkeypatch, contents
):
    path = tmp_path / "sfx_manifest.json"
    path.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(mix, "MANIFEST_PATH", path)

    assert mix.load_sfx_manifest() is None


# ---------------------------------------------------------------------------
# resolve_sfx_cue_file
# ---------------------------------------------------------------------------


def test_resolve_direct_absolute_file(tmp_path):
    sfx = tmp_path / "boom.wav"
    sfx.touch()
    assert mix.resolve_sfx_cue_file({"file": str(sfx)}, None) == str(sfx)


def test_resolve_direct_relative_file(tmp_path, monkeypatch):
    (tmp_path / "whoosh.wav").touch()
    monkeypatch.chdir(tmp_path)
    resolved = mix.resolve_sfx_cue_file({"file": "whoosh.wav"}, None)
    assert resolved is not None
    assert Path(resolved).name == "whoosh.wav"


def test_resolve_missing_direct_file_falls_through_to_manifest(tmp_path):
    manifest = {"categories": {"tick": {"files": [{"path": "tick.wav"}]}}}
    cue = {"file": str(tmp_path / "missing.wav"), "trigger": "tick", "frame": 0}
    assert mix.resolve_sfx_cue_file(cue, manifest) == "tick.wav"


@pytest.mark.parametrize(
    ("frame", "expected"),
    [(0, "a.wav"), (1, "b.wav"), (2, "a.wav"), (7, "b.wav"), (-1, "b.wav")],
)
def test_resolve_manifest_selection_is_frame_deterministic(frame, expected):
    manifest = {
        "categories": {"tick": {"files": [{"path": "a.wav"}, {"path": "b.wav"}]}}
    }
    cue = {"trigger": "tick", "frame": frame}
    assert mix.resolve_sfx_cue_file(cue, manifest) == expected


def test_resolve_manifest_default_frame_is_zero():
    manifest = {
        "categories": {"tick": {"files": [{"path": "a.wav"}, {"path": "b.wav"}]}}
    }
    assert mix.resolve_sfx_cue_file({"trigger": "tick"}, manifest) == "a.wav"


@pytest.mark.parametrize(
    ("cue", "manifest"),
    [
        ({}, None),  # empty cue, no manifest
        ({"trigger": "unknown_trigger"}, None),
        ({"file": "", "trigger": "unknown_trigger"}, None),  # empty file value
        ({"trigger": "tick"}, {}),  # manifest without categories
        ({"trigger": "tick"}, {"categories": {}}),
        ({"trigger": "tick"}, {"categories": {"tick": {"files": []}}}),
        ({"trigger": "tick"}, {"categories": {"tick": {}}}),
    ],
)
def test_resolve_unresolvable_cues_return_none(cue, manifest):
    assert mix.resolve_sfx_cue_file(cue, manifest) is None


def test_resolve_fallback_synth_file_when_present(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # The fallback paths are Windows-style literals; on POSIX that is a
    # single filename containing backslashes.
    fallback = tmp_path / r".\assets\vault\sfx\sub_drop_synth.wav"
    fallback.touch()
    assert (
        mix.resolve_sfx_cue_file({"trigger": "sub_boom"}, None)
        == r".\assets\vault\sfx\sub_drop_synth.wav"
    )


# ---------------------------------------------------------------------------
# make_seamless_music_loop
# ---------------------------------------------------------------------------


def test_make_seamless_music_loop_success(cache_dir, monkeypatch):
    run = Mock(return_value=result())
    monkeypatch.setattr(mix, "run_cmd", run)

    out = mix.make_seamless_music_loop("music.wav", 10.0)

    assert Path(out).parent == cache_dir
    assert Path(out).name.startswith("music_seamless_loop_")
    cmd = run.call_args.args[0]
    assert cmd[:4] == ["ffmpeg", "-y", "-stream_loop", "-1"]
    assert cmd[cmd.index("-t") + 1] == "10.400"  # duration + 0.4s crossfade
    af = cmd[cmd.index("-af") + 1]
    assert "afade=t=in:ss=0:d=0.4" in af
    assert "afade=t=out:st=10.0:d=0.4" in af
    assert cmd[-1] == out


def test_make_seamless_music_loop_custom_crossfade(cache_dir, monkeypatch):
    run = Mock(return_value=result())
    monkeypatch.setattr(mix, "run_cmd", run)

    mix.make_seamless_music_loop("music.wav", 4.0, loop_crossfade_sec=1.25)

    cmd = run.call_args.args[0]
    assert cmd[cmd.index("-t") + 1] == "5.250"
    assert "d=1.25" in cmd[cmd.index("-af") + 1]


def test_make_seamless_music_loop_failure_returns_original(cache_dir, monkeypatch):
    monkeypatch.setattr(mix, "run_cmd", Mock(return_value=result(returncode=1)))
    assert mix.make_seamless_music_loop("music.wav", 10.0) == "music.wav"


# ---------------------------------------------------------------------------
# mix_3tier_audio: happy path and output handling
# ---------------------------------------------------------------------------


def test_mix_vo_only_happy_path(vo_file, tmp_path, monkeypatch):
    run = stub_mix(monkeypatch)
    output = tmp_path / "nested" / "dir" / "master.aac"

    res = mix.mix_3tier_audio(
        vo_file, output_path=output, add_room_tone=False
    )

    assert res == {
        "output_path": str(output.resolve()),
        "duration": 12.5,
        "sample_rate": 48000,
        "channels": 2,
        "format": ".aac",
    }
    assert output.parent.is_dir()  # parent created for the export
    cmd = final_cmd(run)
    assert cmd[cmd.index("-t") + 1] == "12.500"
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert cmd[cmd.index("-b:a") + 1] == "192k"
    assert cmd[-1] == str(output.resolve())
    chain = filter_of(cmd)
    assert "[0:a]aresample=48000" in chain
    assert "amix=inputs=1:duration=first:normalize=0" in chain
    assert "loudnorm=I=-14.0:TP=-1.0:LRA=7" in chain
    assert "sidechaincompress" not in chain


def test_mix_default_output_beside_vo(vo_file, monkeypatch):
    stub_mix(monkeypatch)
    res = mix.mix_3tier_audio(vo_file, add_room_tone=False)
    assert res["output_path"] == str(vo_file.parent / "master_audio.aac")


def test_mix_custom_loudness_targets(vo_file, monkeypatch):
    run = stub_mix(monkeypatch)
    mix.mix_3tier_audio(
        vo_file, add_room_tone=False, target_lufs=-16.5, true_peak_ceiling=-2.0
    )
    assert "loudnorm=I=-16.5:TP=-2.0:LRA=7" in filter_of(final_cmd(run))


def test_mix_missing_vo_raises_before_ffmpeg(tmp_path, monkeypatch):
    run = stub_mix(monkeypatch)
    with pytest.raises(FileNotFoundError, match="Master VO file not found"):
        mix.mix_3tier_audio(tmp_path / "missing.wav")
    run.assert_not_called()


@pytest.mark.parametrize("duration", [0.0, -3.0])
def test_mix_nonpositive_duration_falls_back_to_five_seconds(
    vo_file, monkeypatch, duration
):
    run = stub_mix(monkeypatch, duration=duration)
    res = mix.mix_3tier_audio(vo_file, add_room_tone=False)
    assert res["duration"] == 5.0
    assert final_cmd(run)[final_cmd(run).index("-t") + 1] == "5.000"


def test_mix_ffmpeg_failure_raises_runtime_error(vo_file, monkeypatch):
    run = stub_mix(monkeypatch)
    run.return_value = result(returncode=1, stderr="encoder exploded")
    with pytest.raises(RuntimeError, match="FFmpeg mixing failed: encoder exploded"):
        mix.mix_3tier_audio(vo_file, add_room_tone=False)


# ---------------------------------------------------------------------------
# mix_3tier_audio: music bed + ducking
# ---------------------------------------------------------------------------


def test_mix_with_music_ducks_under_vo(vo_file, tmp_path, monkeypatch):
    run = stub_mix(monkeypatch)
    music = tmp_path / "music.wav"
    music.touch()
    loop = tmp_path / "loop.wav"
    loop.touch()
    make_loop = Mock(return_value=str(loop))
    monkeypatch.setattr(mix, "make_seamless_music_loop", make_loop)

    mix.mix_3tier_audio(
        vo_file, music_path=music, add_room_tone=False, music_base_gain_db=-20.0
    )

    make_loop.assert_called_once_with(music, 12.5, loop_crossfade_sec=0.4)
    cmd = final_cmd(run)
    assert str(loop) in cmd
    chain = filter_of(cmd)
    assert "[1:a]volume=-20.0dB,equalizer=f=2200:t=q:w=1.2:g=-3.5" in chain
    assert "[music_pocket][vo_ready]sidechaincompress=" in chain
    assert "amix=inputs=2:duration=first:normalize=0" in chain
    assert "[vo_ready][music_ducked]amix" in chain


def test_mix_missing_music_is_ignored(vo_file, tmp_path, monkeypatch):
    run = stub_mix(monkeypatch)
    make_loop = Mock()
    monkeypatch.setattr(mix, "make_seamless_music_loop", make_loop)

    mix.mix_3tier_audio(
        vo_file, music_path=tmp_path / "missing.wav", add_room_tone=False
    )

    make_loop.assert_not_called()
    assert "sidechaincompress" not in filter_of(final_cmd(run))


# ---------------------------------------------------------------------------
# mix_3tier_audio: room tone
# ---------------------------------------------------------------------------


def test_mix_room_tone_generated_and_mixed(vo_file, cache_dir, monkeypatch):
    run = stub_mix(monkeypatch)

    def fake_run(cmd):
        if any("anoisesrc" in part for part in cmd):
            Path(cmd[-1]).touch()  # ffmpeg would write the room-tone stem
        return result()

    run.side_effect = fake_run
    mix.mix_3tier_audio(vo_file, room_tone_db=-38.0)

    room_cmd = run.call_args_list[0].args[0]
    assert "anoisesrc=d=12.500:c=pink:r=48000" in room_cmd
    assert "lowpass=f=800,volume=-38.0dB" in room_cmd
    chain = filter_of(final_cmd(run))
    assert "amix=inputs=2:duration=first:normalize=0" in chain
    assert "[vo_ready][1:a]amix" in chain


def test_mix_room_tone_failure_is_excluded(vo_file, cache_dir, monkeypatch):
    # run_cmd "succeeds" but writes nothing, so the stem is dropped.
    run = stub_mix(monkeypatch)
    mix.mix_3tier_audio(vo_file)
    assert "amix=inputs=1:" in filter_of(final_cmd(run))


def test_mix_room_tone_disabled_skips_generation(vo_file, cache_dir, monkeypatch):
    run = stub_mix(monkeypatch)
    mix.mix_3tier_audio(vo_file, add_room_tone=False)
    assert run.call_count == 1  # final mix only


# ---------------------------------------------------------------------------
# mix_3tier_audio: SFX timeline
# ---------------------------------------------------------------------------


def write_timeline(tmp_path, cues):
    path = tmp_path / "sfx_timeline.json"
    path.write_text(json.dumps(cues), encoding="utf-8")
    return path


def sfx_run(run):
    """Make the mocked ffmpeg write the SFX stem it is asked for."""

    def fake_run(cmd):
        if any("sfx_mixed" in part for part in cmd):
            Path(cmd[-1]).touch()
        return result()

    run.side_effect = fake_run
    return run


def test_mix_sfx_cues_build_stem_and_join_mix(
    vo_file, tmp_path, cache_dir, monkeypatch
):
    boom = tmp_path / "boom.wav"
    boom.touch()
    tick = tmp_path / "tick.wav"
    tick.touch()
    timeline = write_timeline(
        tmp_path,
        [
            {"file": str(boom), "trigger": "sub_boom", "frame": 60},
            {
                "file": str(tick),
                "trigger": "tick",
                "time_sec": 0.25,
                "gain_db": -22.0,
                "pan": 0.25,
            },
        ],
    )
    run = sfx_run(stub_mix(monkeypatch))

    mix.mix_3tier_audio(
        vo_file, sfx_timeline_path=timeline, add_room_tone=False, fps=30
    )

    sfx_cmd = run.call_args_list[0].args[0]
    assert str(boom) in sfx_cmd and str(tick) in sfx_cmd
    chain = filter_of(sfx_cmd)
    # Frame 60 at 30fps -> 2.0s delay; default gain without a manifest.
    assert "[0:a]volume=-15.0dB,adelay=2000|2000" in chain
    # Explicit time/gain/pan are honoured.
    assert "[1:a]volume=-22.0dB,pan=stereo|c0=0.25*c0|c1=0.75*c0" in chain
    assert "adelay=250|250" in chain
    assert "amix=inputs=2:duration=first:normalize=0[sfx_mixed]" in chain
    # The finished stem joins the master mix as input 1.
    assert "amix=inputs=2:" in filter_of(final_cmd(run))
    assert "[vo_ready][1:a]amix" in filter_of(final_cmd(run))


def test_mix_sfx_manifest_gain_and_resolution(
    vo_file, tmp_path, cache_dir, monkeypatch
):
    boom = tmp_path / "boom.wav"
    boom.touch()
    manifest = {
        "categories": {
            "sub_boom": {
                "target_gain_db": -11.0,
                "files": [{"path": str(boom)}],
            }
        }
    }
    timeline = write_timeline(tmp_path, [{"trigger": "sub_boom", "frame": 0}])
    run = sfx_run(stub_mix(monkeypatch, manifest=manifest))

    mix.mix_3tier_audio(vo_file, sfx_timeline_path=timeline, add_room_tone=False)

    assert "volume=-11.0dB" in filter_of(run.call_args_list[0].args[0])


def test_mix_sfx_keystroke_pitch_jitter(vo_file, tmp_path, cache_dir, monkeypatch):
    key = tmp_path / "key.wav"
    key.touch()
    timeline = write_timeline(
        tmp_path,
        [
            {"file": str(key), "trigger": "keystroke_thock", "frame": 0},
            {
                "file": str(key),
                "trigger": "custom",
                "frame": 30,
                "pitch_jitter": 0.05,
            },
        ],
    )
    monkeypatch.setattr(mix.random, "uniform", Mock(return_value=0.02))
    run = sfx_run(stub_mix(monkeypatch))

    mix.mix_3tier_audio(vo_file, sfx_timeline_path=timeline, add_room_tone=False)

    chain = filter_of(run.call_args_list[0].args[0])
    assert "asetrate=48000*1.0200,aresample=48000" in chain  # random jitter
    assert "asetrate=48000*1.0500,aresample=48000" in chain  # explicit jitter


@pytest.mark.parametrize(
    ("cue", "expected"),
    [
        ({"time_sec": -1.5}, "adelay=0|0"),  # negative delay clamped to 0
        ({"time_sec": 0.0004}, "adelay=0|0"),  # sub-millisecond rounds down
        ({"time_sec": 1.2346}, "adelay=1235|1235"),
    ],
)
def test_mix_sfx_delay_clamping(
    vo_file, tmp_path, cache_dir, monkeypatch, cue, expected
):
    sfx = tmp_path / "sfx.wav"
    sfx.touch()
    timeline = write_timeline(tmp_path, [{"file": str(sfx), **cue}])
    run = sfx_run(stub_mix(monkeypatch))

    mix.mix_3tier_audio(vo_file, sfx_timeline_path=timeline, add_room_tone=False)

    assert expected in filter_of(run.call_args_list[0].args[0])


@pytest.mark.parametrize(
    ("pan", "expected"),
    [
        (-0.25, "pan=stereo|c0=0.75*c0|c1=0.25*c0"),
        (2.0, "pan=stereo|c0=0.00*c0|c1=1.00*c0"),  # clamped to [0, 1]
        (-2.0, "pan=stereo|c0=1.00*c0|c1=0.00*c0"),
    ],
)
def test_mix_sfx_pan_clamping(vo_file, tmp_path, cache_dir, monkeypatch, pan, expected):
    sfx = tmp_path / "sfx.wav"
    sfx.touch()
    timeline = write_timeline(
        tmp_path, [{"file": str(sfx), "frame": 0, "pan": pan}]
    )
    run = sfx_run(stub_mix(monkeypatch))

    mix.mix_3tier_audio(vo_file, sfx_timeline_path=timeline, add_room_tone=False)

    assert expected in filter_of(run.call_args_list[0].args[0])


def test_mix_empty_sfx_timeline(vo_file, tmp_path, cache_dir, monkeypatch):
    timeline = write_timeline(tmp_path, [])
    run = stub_mix(monkeypatch)
    mix.mix_3tier_audio(vo_file, sfx_timeline_path=timeline, add_room_tone=False)
    assert run.call_count == 1  # final mix only, no SFX stem


def test_mix_missing_sfx_timeline_ignored(vo_file, tmp_path, monkeypatch):
    run = stub_mix(monkeypatch)
    mix.mix_3tier_audio(
        vo_file,
        sfx_timeline_path=tmp_path / "missing.json",
        add_room_tone=False,
    )
    assert run.call_count == 1


def test_mix_invalid_sfx_timeline_warns_and_continues(
    vo_file, tmp_path, monkeypatch, capsys
):
    timeline = tmp_path / "sfx_timeline.json"
    timeline.write_text("{not json", encoding="utf-8")
    run = stub_mix(monkeypatch)

    res = mix.mix_3tier_audio(
        vo_file, sfx_timeline_path=timeline, add_room_tone=False
    )

    assert res["duration"] == 12.5
    assert "[WARN] Failed to parse SFX timeline:" in capsys.readouterr().out
    assert run.call_count == 1


def test_mix_unresolvable_sfx_cues_are_skipped(
    vo_file, tmp_path, cache_dir, monkeypatch
):
    timeline = write_timeline(
        tmp_path,
        [
            {"trigger": "no_such_trigger", "frame": 0},
            {"file": str(tmp_path / "missing.wav"), "frame": 30},
        ],
    )
    run = stub_mix(monkeypatch)
    mix.mix_3tier_audio(vo_file, sfx_timeline_path=timeline, add_room_tone=False)
    assert run.call_count == 1  # no stem built from zero valid cues


def test_mix_sfx_zero_fps_raises(vo_file, tmp_path, cache_dir, monkeypatch):
    sfx = tmp_path / "sfx.wav"
    sfx.touch()
    timeline = write_timeline(tmp_path, [{"file": str(sfx), "frame": 30}])
    stub_mix(monkeypatch)
    with pytest.raises(ZeroDivisionError):
        mix.mix_3tier_audio(
            vo_file, sfx_timeline_path=timeline, add_room_tone=False, fps=0
        )


def test_mix_sfx_zero_fps_raises_even_with_explicit_time(
    vo_file, tmp_path, cache_dir, monkeypatch
):
    # cue.get("time_sec", frame / fps) evaluates the default eagerly, so
    # an explicit time_sec does not rescue an invalid fps.
    sfx = tmp_path / "sfx.wav"
    sfx.touch()
    timeline = write_timeline(
        tmp_path, [{"file": str(sfx), "frame": 30, "time_sec": 1.0}]
    )
    stub_mix(monkeypatch)
    with pytest.raises(ZeroDivisionError):
        mix.mix_3tier_audio(
            vo_file, sfx_timeline_path=timeline, add_room_tone=False, fps=0
        )


def test_mix_non_list_sfx_timeline_raises(vo_file, tmp_path, monkeypatch):
    timeline = tmp_path / "sfx_timeline.json"
    timeline.write_text(json.dumps({"trigger": "tick"}), encoding="utf-8")
    stub_mix(monkeypatch)
    # Iterating a dict yields its keys (strings), which have no .get().
    with pytest.raises(AttributeError):
        mix.mix_3tier_audio(
            vo_file, sfx_timeline_path=timeline, add_room_tone=False
        )


# ---------------------------------------------------------------------------
# CLI main()
# ---------------------------------------------------------------------------


def test_main_success(vo_file, monkeypatch, capsys):
    fake_mix = Mock(
        return_value={"output_path": "out.aac", "duration": 12.5}
    )
    monkeypatch.setattr(mix, "mix_3tier_audio", fake_mix)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mix_and_duck",
            "--vo",
            str(vo_file),
            "--music",
            "music.wav",
            "--sfx-timeline",
            "cues.json",
            "-o",
            "out.aac",
            "--fps",
            "24",
            "--target-lufs",
            "-16",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        mix.main()

    assert exc.value.code == 0
    fake_mix.assert_called_once_with(
        vo_path=str(vo_file),
        music_path="music.wav",
        sfx_timeline_path="cues.json",
        output_path="out.aac",
        fps=24,
        target_lufs=-16.0,
    )
    out = capsys.readouterr().out
    assert "Audio Mastering Succeeded" in out
    assert "12.500s @ 48kHz 192k AAC" in out


def test_main_defaults(vo_file, monkeypatch):
    fake_mix = Mock(return_value={"output_path": "master_audio.aac", "duration": 5.0})
    monkeypatch.setattr(mix, "mix_3tier_audio", fake_mix)
    monkeypatch.setattr(sys, "argv", ["mix_and_duck", "--vo", str(vo_file)])

    with pytest.raises(SystemExit) as exc:
        mix.main()

    assert exc.value.code == 0
    fake_mix.assert_called_once_with(
        vo_path=str(vo_file),
        music_path=None,
        sfx_timeline_path=None,
        output_path=None,
        fps=30,
        target_lufs=-14.0,
    )


def test_main_failure_exits_one(vo_file, monkeypatch, capsys):
    monkeypatch.setattr(
        mix,
        "mix_3tier_audio",
        Mock(side_effect=FileNotFoundError("Master VO file not found: x")),
    )
    monkeypatch.setattr(sys, "argv", ["mix_and_duck", "--vo", "x.wav"])

    with pytest.raises(SystemExit) as exc:
        mix.main()

    assert exc.value.code == 1
    assert "[ERROR] Audio mixing failed:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["mix_and_duck"],  # --vo is required
        ["mix_and_duck", "--vo", "x.wav", "--fps", "fast"],  # invalid int
        ["mix_and_duck", "--vo", "x.wav", "--target-lufs", "loud"],  # invalid float
    ],
)
def test_main_invalid_args_exit_two(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        mix.main()
    assert exc.value.code == 2
