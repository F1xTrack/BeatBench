import json
from pathlib import Path

import pytest

from beatbench.runner import pipeline
from beatbench.types import TrackMeta


@pytest.fixture
def map_dir(tmp_path):
    """A minimal but valid packaged map folder (Info + ExpertPlus + real wav)."""
    # small valid wav (silence)
    import struct
    sample_rate = 8000
    n = sample_rate  # 1 second
    data = b"\x00\x00" * n
    hdr = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + \
        struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16) + \
        b"data" + struct.pack("<I", len(data)) + data
    (tmp_path / "song.ogg").write_bytes(hdr)
    (tmp_path / "cover.png").write_bytes(b"cover")
    expert = {
        "version": "3.3.0",
        "colorNotes": [{"b": 0, "x": 1, "y": 0, "c": 0, "d": 1}],
        "bombNotes": [], "obstacles": [], "sliders": [], "burstSliders": [],
        "basicBeatmapEvents": [{"b": 0, "et": 0, "i": 1, "f": 1}],
    }
    (tmp_path / "ExpertPlus.dat").write_text(json.dumps(expert), encoding="utf-8")
    info = {
        "version": "2.2.0", "songName": "T", "songSubName": "",
        "songAuthorName": "A", "levelAuthorName": "src",
        "beatsPerMinute": 120, "songFilename": "song.ogg",
        "coverImageFilename": "cover.png",
        "environmentName": "DefaultEnvironment",
        "difficultyBeatmapSets": [{
            "_beatmapCharacteristicName": "Standard",
            "_difficultyBeatmaps": [{
                "_difficulty": "ExpertPlus", "_difficultyRank": 9,
                "_beatmapFilename": "ExpertPlus.dat",
                "_noteJumpMovementSpeed": 16, "_noteJumpStartBeatOffset": 0,
            }],
        }],
    }
    (tmp_path / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    return tmp_path


def test_evaluate_extend_adds_difficulty_keeps_original(monkeypatch, tmp_path, map_dir):
    monkeypatch.chdir(tmp_path)
    # pretend the model returns a valid Hard difficulty
    new_hard = {
        "version": "3.3.0",
        "colorNotes": [{"b": 2, "x": 2, "y": 1, "c": 1, "d": 0}],
        "bombNotes": [], "obstacles": [], "sliders": [], "burstSliders": [],
        "basicBeatmapEvents": [{"b": 0, "et": 0, "i": 1, "f": 1}],
    }
    captured = {}

    def fake_call(client, log, kind, messages, response_format=None,
                  reasoning_effort=None):
        captured["messages"] = messages
        return new_hard

    monkeypatch.setattr(pipeline, "_call_with_retry", fake_call)

    meta = TrackMeta(title="T", author="A", bpm=120, nps=3.5,
                     difficulties=["Hard"])
    out = pipeline.evaluate_extend(
        map_dir, "ExpertPlus", "Hard",
        "ep", "key", "m", meta, {},
        input_mode="audio", v2=False)

    # results written
    assert (out / "results.json").exists()

    # the model should have received the source difficulty in-context
    msgs = captured["messages"]
    user_text = "".join(
        p["text"] for p in msgs[1]["content"] if p.get("type") == "text")
    assert "Existing source difficulty (ExpertPlus)" in user_text
    assert "Target difficulty to ADD: Hard" in user_text

    # packaged zip should contain BOTH difficulties in Info + files
    zip_path = out / "song.zip"
    assert zip_path.exists()
    import zipfile
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        inner = [n.split("/", 1)[1] for n in names]
        assert "Hard.dat" in inner
        assert "ExpertPlus.dat" in inner
        info_entry = next(n for n in names if n.endswith("Info.dat"))
        info = json.loads(z.read(info_entry))
        beats = next(g["_difficultyBeatmaps"] for g in info["difficultyBeatmapSets"]
                     if g.get("_beatmapCharacteristicName", "Standard") == "Standard")
        ranks = {b["_difficulty"] for b in beats}
        assert "ExpertPlus" in ranks and "Hard" in ranks
        # original difficulty file byte-for-byte preserved
        orig = json.loads((map_dir / "ExpertPlus.dat").read_text(encoding="utf-8"))
        zipped_exp = next(n for n in names if n.endswith("ExpertPlus.dat"))
        assert json.loads(z.read(zipped_exp)) == orig
        assert json.loads(z.read(next(n for n in names if n.endswith("Hard.dat")))) == new_hard


def test_evaluate_extend_rejects_duplicate_difficulty(map_dir):
    meta = TrackMeta(title="T", author="A", bpm=120, nps=3.5,
                     difficulties=["ExpertPlus"])
    with pytest.raises(ValueError, match="already contains ExpertPlus"):
        pipeline.evaluate_extend(
            map_dir, "ExpertPlus", "ExpertPlus", "ep", "key", "m", meta, {},
            input_mode="audio")
