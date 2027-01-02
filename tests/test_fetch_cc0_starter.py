"""Unit coverage for the CC0 starter fetcher / local vault indexer.

The module is stdlib-only, so it is loaded by path (matching
tests/test_ugc_brief_builder.py). All network access is mocked and every
filesystem test runs under ``tmp_path`` by rebinding the module's path
globals, so the suite stays fast and fully offline.
"""

import importlib.util
import json
import sys
import urllib.error
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "engine"
    / "assets"
    / "fetch_cc0_starter.py"
)
spec = importlib.util.spec_from_file_location("fetch_cc0_starter", MODULE_PATH)
assert spec is not None and spec.loader is not None
fetcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetcher)

FALLBACK_KEYS = ["studio_small_08", "dark_chamber_01", "abandoned_hall_01"]


@pytest.fixture()
def vault(tmp_path, monkeypatch):
    """Point every module path global at an isolated tmp vault."""
    assets = tmp_path / "assets"
    monkeypatch.setattr(fetcher, "BASE_DIR", tmp_path)
    monkeypatch.setattr(fetcher, "ASSETS_DIR", assets)
    monkeypatch.setattr(fetcher, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(
        fetcher,
        "DEST_DIRS",
        {
            "hdri": assets / "3d" / "polyhaven",
            "pbr": assets / "3d" / "ambientcg",
            "characters": assets / "characters",
            "lottie": assets / "lottie",
        },
    )
    return tmp_path


def write_file(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class FakeResponse:
    def __init__(self, payload, status=200):
        self._body = (
            payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        )
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self._body


def mock_urlopen(monkeypatch, response=None, error=None):
    """Replace urlopen; returns the list of (request, timeout) calls."""
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append((request, timeout))
        if error is not None:
            raise error
        return response

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return calls


# ---------------------------------------------------------------------------
# ensure_directories
# ---------------------------------------------------------------------------


def test_ensure_directories_creates_every_destination_and_cache(vault):
    fetcher.ensure_directories()

    for dest in fetcher.DEST_DIRS.values():
        assert dest.is_dir()
    assert fetcher.CACHE_DIR.is_dir()


def test_ensure_directories_is_idempotent_and_keeps_files(vault):
    fetcher.ensure_directories()
    keep = write_file(fetcher.DEST_DIRS["hdri"] / "keep.hdr", b"hdr")

    fetcher.ensure_directories()  # second run must not raise or wipe

    assert keep.read_bytes() == b"hdr"


# ---------------------------------------------------------------------------
# fetch_polyhaven_starter: mocked network only
# ---------------------------------------------------------------------------


def test_fetch_returns_first_three_hdri_keys(monkeypatch, capsys):
    payload = {f"hdri_{i}": {"name": f"HDRI {i}"} for i in range(5)}
    calls = mock_urlopen(monkeypatch, FakeResponse(payload))

    result = fetcher.fetch_polyhaven_starter()

    assert result == ["hdri_0", "hdri_1", "hdri_2"]
    assert "Found 5 CC0 HDRIs" in capsys.readouterr().out
    request, timeout = calls[0]
    assert request.full_url == "https://api.polyhaven.com/assets?t=hdris"
    assert request.get_header("User-agent") == "NJStudio-AssetFetcher/6.2"
    assert timeout == 8


@pytest.mark.parametrize("payload", [{}, {"only_one": {}}])
def test_fetch_with_few_or_no_assets_returns_what_exists(monkeypatch, payload):
    mock_urlopen(monkeypatch, FakeResponse(payload))

    assert fetcher.fetch_polyhaven_starter() == list(payload)


@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("offline"),
        urllib.error.HTTPError("url", 503, "unavailable", None, None),
        TimeoutError("timed out"),
    ],
)
def test_fetch_network_failure_falls_back_to_local_metadata(
    monkeypatch, capsys, error
):
    mock_urlopen(monkeypatch, error=error)

    assert fetcher.fetch_polyhaven_starter() == FALLBACK_KEYS
    assert "Network/offline fallback" in capsys.readouterr().out


@pytest.mark.parametrize(
    "body",
    [b"{not json", b"", b'["a", "list"]', b'"just a string"', b"42"],
)
def test_fetch_invalid_payload_falls_back(monkeypatch, body):
    # Malformed JSON and non-object JSON (no .keys()) both land in the
    # broad except and return the verified local starter set.
    mock_urlopen(monkeypatch, FakeResponse(body))

    assert fetcher.fetch_polyhaven_starter() == FALLBACK_KEYS


def test_fetch_non_200_status_returns_none(monkeypatch):
    # Current behaviour: a non-200 response is neither returned nor
    # treated as an error, so the function falls through to None.
    mock_urlopen(monkeypatch, FakeResponse({"a": {}}, status=404))

    assert fetcher.fetch_polyhaven_starter() is None


def test_fetch_dry_run_still_queries_api(monkeypatch):
    # Current behaviour: dry_run is accepted but not consulted, so the
    # (mocked) request still happens. Noted, not changed here.
    calls = mock_urlopen(monkeypatch, FakeResponse({"a": {}}))

    assert fetcher.fetch_polyhaven_starter(dry_run=True) == ["a"]
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# index_all_assets: happy path
# ---------------------------------------------------------------------------


def test_index_empty_vault_writes_zeroed_manifest(vault):
    fetcher.ensure_directories()

    manifest = fetcher.index_all_assets()

    assert manifest["version"] == "6.2"
    assert manifest["counts"] == {
        "3d_models": 0,
        "hdri_environments": 0,
        "lottie_animations": 0,
        "characters": 0,
    }
    assert manifest["assets"]["pbr_materials"] == []
    on_disk = json.loads(
        (fetcher.ASSETS_DIR / "asset_manifest.json").read_text("utf-8")
    )
    assert on_disk == manifest


def test_index_catalogues_each_asset_kind(vault):
    assets = fetcher.ASSETS_DIR
    write_file(assets / "3d" / "chair.glb", b"12345")
    write_file(assets / "3d" / "nested" / "table.gltf", b"123")
    write_file(assets / "3d" / "lamp.obj", b"1")
    write_file(assets / "3d" / "polyhaven" / "studio.hdr", b"1234567")
    write_file(assets / "3d" / "polyhaven" / "sky.exr", b"12")
    write_file(assets / "lottie" / "bounce.json", b"{}")
    write_file(assets / "characters" / "hero.png", b"png")
    write_file(assets / "characters" / "sidekick.svg", b"<svg/>")

    manifest = fetcher.index_all_assets()

    assert manifest["counts"] == {
        "3d_models": 3,
        "hdri_environments": 2,
        "lottie_animations": 1,
        "characters": 2,
    }
    models = {m["name"]: m for m in manifest["assets"]["3d_models"]}
    assert models["chair"] == {
        "name": "chair",
        "path": "assets/3d/chair.glb",
        "size_bytes": 5,
        "format": "glb",
    }
    assert models["table"]["path"] == "assets/3d/nested/table.gltf"
    assert models["lamp"]["format"] == "obj"
    hdris = {h["name"]: h for h in manifest["assets"]["hdri_environments"]}
    assert hdris["studio"]["size_bytes"] == 7
    assert hdris["sky"]["path"] == "assets/3d/polyhaven/sky.exr"
    assert manifest["assets"]["lottie_animations"] == [
        {
            "name": "bounce",
            "path": "assets/lottie/bounce.json",
            "size_bytes": 2,
        }
    ]
    characters = {c["name"]: c for c in manifest["assets"]["characters"]}
    assert characters["hero"]["format"] == "png"
    assert characters["sidekick"]["path"] == "assets/characters/sidekick.svg"


def test_index_character_model_counts_as_model_and_character(vault):
    # A .glb under assets/characters matches both the recursive 3D-model
    # scan and the character scan.
    write_file(fetcher.ASSETS_DIR / "characters" / "hero.glb", b"glb")

    manifest = fetcher.index_all_assets()

    assert manifest["counts"]["3d_models"] == 1
    assert manifest["counts"]["characters"] == 1
    assert manifest["assets"]["characters"][0]["format"] == "glb"


def test_index_ignores_unsupported_and_misplaced_files(vault):
    assets = fetcher.ASSETS_DIR
    write_file(assets / "3d" / "notes.txt")
    write_file(assets / "3d" / "texture.png")  # png only counts as character
    write_file(assets / "config.json")  # json only counts under lottie/
    write_file(assets / "characters" / "readme.txt")
    write_file(assets / "characters" / "anim.json")

    manifest = fetcher.index_all_assets()

    assert manifest["counts"] == {
        "3d_models": 0,
        "hdri_environments": 0,
        "lottie_animations": 0,
        "characters": 0,
    }


def test_index_overwrites_stale_manifest(vault):
    fetcher.ASSETS_DIR.mkdir(parents=True)
    stale = fetcher.ASSETS_DIR / "asset_manifest.json"
    stale.write_text('{"stale": true}', encoding="utf-8")
    write_file(fetcher.ASSETS_DIR / "3d" / "chair.glb")

    manifest = fetcher.index_all_assets()

    assert manifest["counts"]["3d_models"] == 1
    assert json.loads(stale.read_text("utf-8")) == manifest


# ---------------------------------------------------------------------------
# index_all_assets: missing directories / files
# ---------------------------------------------------------------------------


def test_index_missing_assets_dir_raises(vault):
    # Without ensure_directories() first there is nowhere to write the
    # manifest, so indexing a missing vault raises instead of creating it.
    assert not fetcher.ASSETS_DIR.exists()

    with pytest.raises(FileNotFoundError):
        fetcher.index_all_assets()


def test_index_tolerates_missing_lottie_and_character_dirs(vault):
    fetcher.ASSETS_DIR.mkdir(parents=True)
    write_file(fetcher.ASSETS_DIR / "3d" / "chair.glb")

    manifest = fetcher.index_all_assets()

    assert manifest["counts"]["3d_models"] == 1
    assert manifest["counts"]["lottie_animations"] == 0
    assert manifest["counts"]["characters"] == 0


# ---------------------------------------------------------------------------
# main: wiring, with the network mocked out
# ---------------------------------------------------------------------------


def test_main_creates_dirs_fetches_and_indexes(vault, monkeypatch, capsys):
    mock_urlopen(monkeypatch, FakeResponse({"studio_small_08": {}}))
    monkeypatch.setattr(sys, "argv", ["fetch_cc0_starter"])

    fetcher.main()

    for dest in fetcher.DEST_DIRS.values():
        assert dest.is_dir()
    manifest = json.loads(
        (fetcher.ASSETS_DIR / "asset_manifest.json").read_text("utf-8")
    )
    assert manifest["counts"]["3d_models"] == 0
    assert "Successfully generated" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "expected_dry_run"),
    [(["fetch_cc0_starter"], False), (["fetch_cc0_starter", "--dry-run"], True)],
)
def test_main_passes_dry_run_flag_through(
    vault, monkeypatch, argv, expected_dry_run
):
    seen = {}
    monkeypatch.setattr(
        fetcher,
        "fetch_polyhaven_starter",
        lambda dry_run=False: seen.setdefault("dry_run", dry_run),
    )
    monkeypatch.setattr(sys, "argv", argv)

    fetcher.main()

    assert seen["dry_run"] is expected_dry_run
    assert (fetcher.ASSETS_DIR / "asset_manifest.json").is_file()


def test_main_survives_offline_fallback(vault, monkeypatch):
    mock_urlopen(monkeypatch, error=urllib.error.URLError("offline"))
    monkeypatch.setattr(sys, "argv", ["fetch_cc0_starter", "--dry-run"])

    fetcher.main()  # fallback keys are returned; indexing still runs

    assert (fetcher.ASSETS_DIR / "asset_manifest.json").is_file()
