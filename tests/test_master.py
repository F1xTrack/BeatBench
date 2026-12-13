"""Neon xHigh Master mode: 5-turn module prompts, finalization, CLI fold."""
from __future__ import annotations

import json
from pathlib import Path

from beatbench.runner import prompts as p
from beatbench.runner.prompts import (
    NEON_MASTER_VERSION,
    MASTER_MODULES,
    master_turn_texts,
    master_final_json,
)
from beatbench.runner.replay import prepare_master_folder
from beatbench.types import TrackMeta


def test_master_has_seven_modules():
    assert len(MASTER_MODULES) == 7
    assert "NEON" in NEON_MASTER_VERSION.upper()
    assert "7PASS" in NEON_MASTER_VERSION.upper()


def test_master_turns_have_two_gameplay_two_visual_wall_safety_and_4s_spec():
    meta = TrackMeta(title="T", author="A", bpm=120.0, nps=3.5, difficulties=["ExpertPlus"])
    turns = master_turn_texts(meta, None, None, "ExpertPlus", 3.5)
    assert len(turns) == 7
    text = "\n".join(turns)
    assert "CHROMA" in text
    assert "NOODLE" in text
    assert "PURE GAMEPLAY PASS 1" in turns[2]
    assert "PURE GAMEPLAY PASS 2" in turns[3]
    assert "Anti-Static Spatial & Movement Audit" in turns[3]
    assert "Zero cubes inside walls" in turns[6] or "NEVER place cubes" in p._MASTER_PROFILE
    assert "4-second" in turns[0]
    from beatbench.album import Album
    turns2 = master_turn_texts(meta, Album(name="X"), None, "ExpertPlus", 3.5)
    assert "No prior album tracks yet" in turns2[0]


def test_master_turns_with_album_brief():
    from beatbench.album import Album
    meta = TrackMeta(title="T", author="A", difficulties=["ExpertPlus"])
    album = Album(name="Neon", brief="SHARED PALETTE: magenta/cyan")
    turns = master_turn_texts(meta, album, None, "ExpertPlus", 3.5)
    assert "SHARED PALETTE: magenta/cyan" in turns[-1]


def test_master_final_json_normalizes():
    out = master_final_json({"info": {"a": 1}, "difficulty_ExpertPlus": {"b": 2}})
    assert out == {"info": {"a": 1}, "difficulty_ExpertPlus": {"b": 2}}
    out2 = master_final_json({"difficulty": {"b": 2}})
    assert out2["difficulty_ExpertPlus"] == {"b": 2}


def test_prepare_master_folder(tmp_path):
    import numpy as np
    import soundfile as sf
    audio = tmp_path / "track.wav"
    # 9.0s audio -> strict 4s spectrograms: overview + 3 segments (0..4, 4..8, 8..9)
    sf.write(audio, np.zeros(44100 * 9, dtype="float32"), 44100, format="WAV")
    meta = TrackMeta(title="T", author="A", nps=3.5, difficulties=["ExpertPlus"])
    folder = prepare_master_folder(audio, meta, "gemini-4-neon", tmp_path / "root")
    files = {f.name for f in folder.iterdir()}
    assert {"MODULE_SYSTEM.txt", "module_1.txt", "module_4.txt", "module_7.txt", "OUTPUT.md", "run.json", "spectrograms"} <= files
    spec_files = {f.name for f in (folder / "spectrograms").iterdir()}
    assert {"overview.png", "segment_000.png", "segment_001.png", "segment_002.png", "manifest.json"} <= spec_files
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert run["mode"] == "neon-xhigh-master"
    assert run["module_count"] == 7
    assert run["spectrogram_seconds"] == 4.0
    assert len(run["spectrogram_files"]) == 4
    md = (folder / "OUTPUT.md").read_text(encoding="utf-8")
    assert all(f"## module: {i}" in md for i in range(1, 8))
