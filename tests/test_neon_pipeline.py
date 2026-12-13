import json
from pathlib import Path
import sys

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import pytest

try:
    import neon_album_pipeline as nap
except ImportError:
    # Local scratch tooling (browser-driven album pipeline) is not part of
    # the release tree; the helpers are covered where that tooling lives.
    pytest.skip("neon_album_pipeline is local scratch tooling", allow_module_level=True)


def test_find_array_colour_catches_4_element_arrays_only():
    obj = {
        "ok": {"r": 1.0, "g": 0.0, "b": 0.5, "a": 1.0},
        "bad": [0.9, 0.2, 0.4, 1.0],
        "nested": {"list": [{"arr": [1, 2, 3, 4]}]},
        "tri": [1, 2, 3],
    }
    assert nap._find_array_colour(obj) == ["$.bad", "$.nested.list[0].arr"]


def test_build_fingerprint_text_contains_grounded_stats():
    stats = {
        "title": "mzlff - slow dance",
        "env": "BillieEnvironment",
        "bpm": 78.0,
        "njs": 18.5,
        "offset": 0.0,
        "dur_s": 180.5,
        "notes": 490,
        "obstacles": 4,
        "sliders": 18,
        "bursts": 12,
        "basic_events": 380,
        "env_items": 22,
        "custom_events": 36,
        "nps_whole": 2.715,
        "nps_active": 3.12,
        "first_beat": 8.0,
        "last_beat": 224.0,
        "tail_s": 8.19,
        "collisions": 0,
        "boosts": [(0.0, False), (160.0, True)],
        "materials": ["ballroomGlass"],
        "prop_ids": ["chandelier(lightID=101)"],
        "design_doc": "Slow waltz under hanging bulbs. Carry to Track 06: re-cast chandeliers into sky-drop beacons.",
        "info": {
            "_colorSchemes": [{
                "colorScheme": {
                    "saberAColor": {"r": 0.94, "g": 0.22, "b": 0.42, "a": 1.0},
                    "saberBColor": {"r": 0.14, "g": 0.86, "b": 0.96, "a": 1.0},
                    "environmentColor0": {"r": 0.12, "g": 0.45, "b": 0.78, "a": 1.0},
                    "environmentColor1": {"r": 0.85, "g": 0.25, "b": 0.55, "a": 1.0},
                    "environmentColor0Boost": {"r": 0.72, "g": 0.96, "b": 1.0, "a": 1.0},
                    "environmentColor1Boost": {"r": 1.0, "g": 0.74, "b": 0.25, "a": 1.0},
                    "obstaclesColor": {"r": 0.55, "g": 0.09, "b": 0.24, "a": 1.0},
                }
            }]
        },
    }
    txt = nap.build_fingerprint_text("05", stats, "mzlff - free fall")
    assert "BillieEnvironment" in txt
    assert "490 notes" in txt
    assert "chandelier(lightID=101)" in txt
    assert "re-cast chandeliers into sky-drop beacons" in txt


def test_extract_module5_release_parses_fenced_json(tmp_path: Path):
    payload = {
        "info": {"_version": "2.1.0", "_songName": "slow dance"},
        "design_doc": "Test design doc.",
        "difficulty_ExpertPlus": {"version": "3.2.0", "colorNotes": []},
    }
    (tmp_path / "OUTPUT.md").write_text(
        "## module: 5\n\n# CoT\nthinking\n\n# Output\n```json\n"
        + json.dumps(payload)
        + "\n```\n",
        encoding="utf-8",
    )
    info, dd, dat = nap.extract_module5_release(tmp_path)
    assert info["_songName"] == "slow dance"
    assert dd == "Test design doc."
    assert dat["version"] == "3.2.0"


def test_wait_for_turn_completion_does_not_timeout_while_dom_growing(monkeypatch):
    polls = iter([
        # Actively streaming while growing across elapsed > timeout_s (0.04s)
        {"turnCount": 2, "runText": "Stop", "hasStopText": True, "hasRunText": False, "stopIcon": True,
         "lastIsModelAnswer": True, "hasGoodBad": False, "hasRerun": False, "lastTextLen": 100,
         "activeThinking": False, "arRetryEnabled": True, "errorText": "", "lastTurnHasError": False},
        {"turnCount": 2, "runText": "Stop", "hasStopText": True, "hasRunText": False, "stopIcon": True,
         "lastIsModelAnswer": True, "hasGoodBad": False, "hasRerun": False, "lastTextLen": 500,
         "activeThinking": False, "arRetryEnabled": True, "errorText": "", "lastTurnHasError": False},
        {"turnCount": 2, "runText": "Stop", "hasStopText": True, "hasRunText": False, "stopIcon": True,
         "lastIsModelAnswer": True, "hasGoodBad": False, "hasRerun": False, "lastTextLen": 1200,
         "activeThinking": False, "arRetryEnabled": True, "errorText": "", "lastTurnHasError": False},
        # Finished cleanly (2 stable polls)
        {"turnCount": 2, "runText": "Run", "hasStopText": False, "hasRunText": True, "stopIcon": False,
         "lastIsModelAnswer": True, "hasGoodBad": True, "hasRerun": True, "lastTextLen": 1500,
         "activeThinking": False, "arRetryEnabled": True, "errorText": "", "lastTurnHasError": False},
        {"turnCount": 2, "runText": "Run", "hasStopText": False, "hasRunText": True, "stopIcon": False,
         "lastIsModelAnswer": True, "hasGoodBad": True, "hasRerun": True, "lastTextLen": 1500,
         "activeThinking": False, "arRetryEnabled": True, "errorText": "", "lastTurnHasError": False},
    ])
    fake_t = [0.0]

    def fake_monotonic():
        return fake_t[0]

    def fake_sleep(dt):
        fake_t[0] += 0.02

    def fake_browse(args, timeout=60, retries=2):
        return next(polls)

    monkeypatch.setattr(nap.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(nap.time, "sleep", fake_sleep)
    monkeypatch.setattr(nap, "browse_cmd", fake_browse)

    status, st = nap.wait_for_turn_completion(1, prev_turns=1, poll_s=0.02, timeout_s=0.04, stable_polls=2, max_timeout_s=0.5)
    assert status == "done"
    assert st["lastTextLen"] == 1500


def test_wait_for_turn_completion_times_out_when_stream_stalled(monkeypatch):
    stalled = {
        "turnCount": 2, "runText": "Stop", "hasStopText": True, "hasRunText": False, "stopIcon": True,
        "lastIsModelAnswer": True, "hasGoodBad": False, "hasRerun": False, "lastTextLen": 100,
        "activeThinking": False, "arRetryEnabled": True, "errorText": "", "lastTurnHasError": False,
    }
    fake_t = [0.0]
    monkeypatch.setattr(nap.time, "monotonic", lambda: fake_t[0])
    monkeypatch.setattr(nap.time, "sleep", lambda dt: fake_t.__setitem__(0, fake_t[0] + 0.02))
    monkeypatch.setattr(nap, "browse_cmd", lambda args, timeout=60, retries=2: dict(stalled))

    status, st = nap.wait_for_turn_completion(1, prev_turns=1, poll_s=0.02, timeout_s=0.05, stable_polls=2, idle_timeout_s=0.04, max_timeout_s=0.5)
    assert status == "timeout"
    assert st["reason"] == "stalled_while_generating"


def test_click_rerun_last_turn_stops_active_generation_first(monkeypatch):
    calls = []

    def fake_browse(args, timeout=60, retries=2):
        expr = args[2] if len(args) > 2 else ""
        calls.append(expr)
        if "runBtn" in expr:
            return {"hasStopText": True, "stopIcon": True, "activeThinking": False, "hasRunText": False}
        if "btn.click()" in expr and "stoppable" in expr:
            return True
        if "Rerun this turn" in expr and "length > 0" in expr:
            return True
        if "querySelectorAll('ms-chat-turn').length" in expr:
            return 5
        if "last.click()" in expr:
            return True
        return False

    monkeypatch.setattr(nap, "browse_cmd", fake_browse)
    monkeypatch.setattr(nap.time, "sleep", lambda dt: None)

    prev = nap.click_rerun_last_turn(123)
    assert prev == 4
    assert any("stoppable" in c for c in calls)
    assert any("last.click()" in c for c in calls)


def test_extract_module5_release_supports_7_module_output(tmp_path: Path):
    payload = {
        "info": {"_version": "2.1.0", "_songName": "seven pass"},
        "design_doc": "7-module test.",
        "difficulty_ExpertPlus": {"version": "3.3.0", "colorNotes": []},
    }
    (tmp_path / "OUTPUT.md").write_text(
        "## module: 6\n\n# Output\n```json\n{}\n```\n\n"
        "## module: 7\n\n# CoT\nthinking\n\n# Output\n```json\n"
        + json.dumps(payload)
        + "\n```\n",
        encoding="utf-8",
    )
    info, dd, dat = nap.extract_module5_release(tmp_path)
    assert info["_songName"] == "seven pass"
    assert dd == "7-module test."
    assert dat["version"] == "3.3.0"


def test_collect_module1_attachments_includes_4s_spectrograms(tmp_path: Path):
    (tmp_path / "song.mp3").write_bytes(b"mp3")
    (tmp_path / "cover.jpg").write_bytes(b"jpg")
    sdir = tmp_path / "spectrograms"
    sdir.mkdir()
    (sdir / "overview.png").write_bytes(b"png")
    (sdir / "segment_000.png").write_bytes(b"png")
    (sdir / "segment_001.png").write_bytes(b"png")
    run_meta = {
        "audio_file": "song.mp3",
        "cover_file": "cover.jpg",
        "spectrogram_files": [
            "spectrograms/overview.png",
            "spectrograms/segment_000.png",
            "spectrograms/segment_001.png",
        ],
    }
    atts = nap.collect_module1_attachments(tmp_path, run_meta)
    assert [p.name for p in atts] == ["song.mp3", "cover.jpg", "overview.png", "segment_000.png", "segment_001.png"]


def test_build_spectrograms_strict_4s_for_long_audio(tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from beatbench.runner.representations import build_spectrograms

    audio = tmp_path / "long90.wav"
    sf.write(audio, np.zeros(44100 * 90, dtype="float32"), 44100, format="WAV")
    _, manifest = build_spectrograms(audio, tmp_path / "spec", segment_seconds=4.0, max_segments=0)
    # overview + ceil(90 / 4) = 23 segments -> 24 images total, every full segment strictly 4.0s
    assert len(manifest["images"]) == 24
    assert manifest["images"][1]["start_seconds"] == 0.0
    assert manifest["images"][1]["end_seconds"] == 4.0
    assert manifest["images"][22]["start_seconds"] == 84.0
    assert manifest["images"][22]["end_seconds"] == 88.0
