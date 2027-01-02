import json
import subprocess

import pytest
from engine.audio import index_ui_sfx_vault as vault


def isolate(tmp_path, monkeypatch, durations=None):
    source = tmp_path / "New Assets"
    source.mkdir()
    monkeypatch.setattr(vault, "SOURCE_DIR", source)
    monkeypatch.setattr(vault, "OUTPUT_PATH", tmp_path / "ui_sfx_vault_index.json")
    durations = durations or {}
    monkeypatch.setattr(
        vault, "probe_duration_seconds", lambda path: durations.get(path.name)
    )
    return source


@pytest.mark.parametrize(
    ("name", "pool"),
    [
        ("App Click 1.wav", "ui_clicks"),
        ("keyboard-click.mp3", "ui_clicks"),
        ("bubble_pop_1.wav", "ui_pops"),
        ("creatorshome-plop-1.mp3", "ui_pops"),
        ("bright-notification-1.mp3", "ui_notifications"),
        ("message-ping.wav", "ui_notifications"),
        ("flipcard-1.mp3", "ui_flips"),
        ("SWIPE.WAV", "ui_flips"),
        ("benkirb-shine-1.mp3", "ui_shines"),
        ("sparkle-success.wav", "ui_shines"),
    ],
)
def test_classify_maps_stems_to_pools_case_insensitively(name, pool):
    assert vault.classify(name) == pool


@pytest.mark.parametrize("name", ["", "mystery.wav", "lollipop.wav", "song.mp3"])
def test_classify_returns_none_for_empty_and_uncategorized_names(name):
    assert vault.classify(name) is None


def test_classify_first_matching_rule_wins():
    # "click" (ui_clicks) is checked before "pop"/"notification".
    assert vault.classify("notification-click-pop.wav") == "ui_clicks"


def test_probe_duration_rounds_ffprobe_output(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="1.23456\n", stderr="")

    monkeypatch.setattr(vault.subprocess, "run", fake_run)
    path = tmp_path / "click.wav"
    assert vault.probe_duration_seconds(path) == 1.235
    (cmd, kwargs), = calls
    assert cmd[0] == "ffprobe"
    assert cmd[-1] == str(path)
    assert kwargs["check"] is True
    assert kwargs["timeout"] == 30


@pytest.mark.parametrize("stdout", ["", "  \n", "N/A\n", "not-a-number\n"])
def test_probe_duration_returns_none_for_invalid_output(monkeypatch, stdout):
    monkeypatch.setattr(
        vault.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(
            cmd, 0, stdout=stdout, stderr=""
        ),
    )
    assert vault.probe_duration_seconds(vault.Path("click.wav")) is None


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("ffprobe missing"),
        subprocess.CalledProcessError(1, "ffprobe"),
        subprocess.TimeoutExpired("ffprobe", 30),
    ],
)
def test_probe_duration_returns_none_when_ffprobe_fails(monkeypatch, error):
    def fake_run(cmd, **kwargs):
        raise error

    monkeypatch.setattr(vault.subprocess, "run", fake_run)
    assert vault.probe_duration_seconds(vault.Path("missing.wav")) is None


def test_main_fails_when_source_directory_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(vault, "SOURCE_DIR", tmp_path / "missing")
    monkeypatch.setattr(vault, "OUTPUT_PATH", tmp_path / "index.json")

    assert vault.main() == 1
    assert "[FAIL] Source directory not found" in capsys.readouterr().out
    assert not vault.OUTPUT_PATH.exists()


def test_main_writes_empty_index_for_empty_source(tmp_path, monkeypatch):
    isolate(tmp_path, monkeypatch)

    assert vault.main() == 0
    payload = json.loads(vault.OUTPUT_PATH.read_text(encoding="utf-8"))
    assert payload["total_scanned"] == 0
    assert payload["total_measured"] == 0
    assert payload["total_indexed"] == 0
    assert payload["total_excluded"] == 0
    assert payload["pool_summary"] == {rule["pool"]: 0 for rule in vault.POOL_RULES}
    assert payload["excluded"] == []
    assert payload["unmeasured"] == []
    assert payload["all_files"] == []
    assert all(
        stem["resolved"] is False and stem["path"] is None
        for stem in payload["pinned_stems"].values()
    )
    assert set(payload["pinned_stems"]) == set(vault.PINNED_STEMS)


def test_main_indexes_pools_and_excludes_ineligible_stems(
    tmp_path, monkeypatch, capsys
):
    durations = {
        "App Click 1.wav": 0.5,  # pinned hook_click, pooled
        "tap.wav": 3.0,  # exactly at the pool limit, pooled
        "bubble_pop_1-476367.mp3": 0.4,  # pinned bubble_pop, pooled
        "SWIPE.WAV": 0.9,  # uppercase extension, pooled
        "benkirb-shine-1-268902.mp3": 3.4,  # pinned: over pool limit, kept
        "clash-royale-click.wav": 0.5,  # banned meme stem
        "long-notification.mp3": 4.0,  # full song over 3.5s
        "slow-click.wav": 3.2,  # categorized but over the 3.0s pool limit
        "mystery.wav": 1.0,  # uncategorized
        "broken-click.wav": None,  # unmeasurable
    }
    source = isolate(tmp_path, monkeypatch, durations)
    for name in durations:
        (source / name).write_bytes(b"fake audio")
    (source / "notes.txt").write_text("not audio")
    (source / "click-folder.wav").mkdir()

    assert vault.main() == 0
    payload = json.loads(vault.OUTPUT_PATH.read_text(encoding="utf-8"))

    assert payload["total_scanned"] == len(durations)
    assert payload["total_measured"] == len(durations) - 1
    assert payload["total_indexed"] == 4
    assert payload["pool_summary"] == {
        "ui_clicks": 2,
        "ui_pops": 1,
        "ui_notifications": 0,
        "ui_flips": 1,
        "ui_shines": 0,
    }
    assert [e["name"] for e in payload["pools"]["ui_clicks"]] == [
        "App Click 1.wav",
        "tap.wav",
    ]
    assert payload["unmeasured"] == ["broken-click.wav"]

    reasons = {e["name"]: e["reason"] for e in payload["excluded"]}
    assert reasons == {
        "clash-royale-click.wav": "meme",
        "long-notification.mp3": "full_song_over_3.5s",
        "slow-click.wav": "uncategorized_or_over_3.0s",
        "mystery.wav": "uncategorized_or_over_3.0s",
    }
    assert payload["total_excluded"] == len(reasons)

    by_name = {e["name"]: e for e in payload["all_files"]}
    assert by_name["clash-royale-click.wav"]["is_meme"] is True
    assert by_name["long-notification.mp3"]["is_full_song"] is True
    shine = by_name["benkirb-shine-1-268902.mp3"]
    assert shine["is_pinned"] is True
    assert shine["is_full_song"] is False

    pinned = payload["pinned_stems"]
    assert pinned["hook_click"]["resolved"] is True
    assert pinned["hook_click"]["duration_s"] == 0.5
    assert pinned["hook_click"]["pool"] == "ui_clicks"
    assert pinned["shine"]["resolved"] is True
    assert pinned["shine"]["duration_s"] == 3.4
    assert pinned["chat_click"] == {
        "name": "App Click 11.wav",
        "path": None,
        "duration_s": None,
        "resolved": False,
    }

    out = capsys.readouterr().out
    assert "[PASS] Indexed 4 clean UI SFX" in out
    assert "[WARN] Could not measure 1 files" in out
