"""Manual web-UI replay workflow: prepare an inputs folder, then score the pasted
replies as if they came from the live API (gate, scoring, packaging, CoT capture)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from beatbench.config import DEFAULT_WEIGHTS
from beatbench.runner import replay as replay_mod
from beatbench.runner.replay import evaluate_folder, prepare_folder, _split_stages, _json_span
from beatbench.types import TrackMeta
from tests.fixtures_helpers import FIXTURES

INFO = json.loads((FIXTURES / "maps" / "valid" / "info.json").read_text(encoding="utf-8"))
DIFF = (FIXTURES / "maps" / "valid" / "ExpertPlus.dat").read_text(encoding="utf-8")


@pytest.fixture()
def audio_plus_cover(tmp_path):
    wav = tmp_path / "track.wav"
    sf.write(wav, np.zeros(2 * 44100, dtype="float32"), 44100, format="WAV")
    cover = tmp_path / "cover.jpg"
    cover.write_bytes(b"\xff\xd8fakejpeg")
    return wav, cover


def _meta():
    return TrackMeta(title="Test", author="Artist", bpm=120.0,
                     nps=2.5, difficulties=["ExpertPlus"])


def _fill_output(folder: Path, coq_info="thinking about colors", coq_diff="thinking about notes"):
    blocks = [
        "# Manual run",
        "",
        "## stage: info",
        coq_info,
        json.dumps({"info": INFO}, ensure_ascii=False),
        "",
        "## stage: difficulty ExpertPlus",
        coq_diff,
        DIFF,
        "",
    ]
    (folder / "OUTPUT.md").write_text("\n".join(blocks), encoding="utf-8")


def test_prepare_creates_inputs_folder(tmp_path, audio_plus_cover):
    wav, cover = audio_plus_cover
    root = tmp_path / "runs"
    folder = prepare_folder(wav, _meta(), "manual-gemini", root, cover=cover)

    assert folder.parent == root / "manual-gemini" / "track"
    for name in ("run.json", "OUTPUT.md", "stage.info.prompt.txt",
                 "stage.ExpertPlus.prompt.txt", "track.wav", "cover.jpg"):
        assert (folder / name).exists(), name
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert run["model"] == "manual-gemini"
    assert run["difficulties"] == ["ExpertPlus"]
    assert "## stage: info" in (folder / "OUTPUT.md").read_text(encoding="utf-8")
    assert "## stage: difficulty ExpertPlus" in (folder / "OUTPUT.md").read_text(encoding="utf-8")


def test_split_stages_and_json_span():
    text = ("# x\n## stage: info\nthinking…\n{\"info\": {}}\n## stage: difficulty ExpertPlus\n"
            "more thinking\n{\"version\": \"3.3.0\"}\n")
    stages = dict(_split_stages(text))
    assert set(stages) == {"info", "difficulty ExpertPlus"}
    reasoning, obj = _json_span(stages["info"])
    assert reasoning == "thinking…"
    assert obj == {"info": {}}


def test_evaluate_scores_manual_reply_and_captures_cot(tmp_path, audio_plus_cover):
    wav, cover = audio_plus_cover
    folder = prepare_folder(wav, _meta(), "manual-gemini", tmp_path / "runs", cover=cover)
    _fill_output(folder)

    out = evaluate_folder(folder, {"weights": DEFAULT_WEIGHTS})

    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["status"] == "ok"
    assert results["final"] is not None
    assert (out / "track.zip").exists()

    assert (out / "raw" / "call_1.json").exists()
    assert (out / "raw" / "call_2.json").exists()
    assert (out / "raw" / "call_1.reasoning.md").read_text(encoding="utf-8") == "thinking about colors"
    assert (out / "raw" / "call_2.reasoning.md").read_text(encoding="utf-8") == "thinking about notes"


def test_evaluate_requires_all_stages(tmp_path, audio_plus_cover):
    wav, cover = audio_plus_cover
    folder = prepare_folder(wav, _meta(), "manual-gemini", tmp_path / "runs", cover=cover)
    _fill_output(folder)
    (folder / "OUTPUT.md").write_text(
        "## stage: info\n{\"info\": {}}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="difficulty ExpertPlus"):
        evaluate_folder(folder, {"weights": DEFAULT_WEIGHTS})


def test_evaluate_rejects_non_json_stage(tmp_path, audio_plus_cover):
    wav, cover = audio_plus_cover
    folder = prepare_folder(wav, _meta(), "manual-gemini", tmp_path / "runs", cover=cover)
    (folder / "OUTPUT.md").write_text(
        "## stage: info\nno braces here\n## stage: difficulty ExpertPlus\n{\"b\": 0}\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="no valid JSON object"):
        evaluate_folder(folder, {"weights": DEFAULT_WEIGHTS})
