import json
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from beatbench.judges.human import SCORE_KEYS, collect_ratings


def _answers(**overrides):
    base = {"musicality": 80, "phrase_response": 75, "density_and_rest": 70,
            "playability": 72, "presentation": 78}
    base.update(overrides)
    return base


def _read(out_path: Path) -> dict:
    return json.loads(out_path.read_text(encoding="utf-8"))


def _weighted(answers: dict) -> float:
    from beatbench.judges.human import SCORE_WEIGHTS
    return sum(int(answers[key]) * SCORE_WEIGHTS[key] for key in SCORE_KEYS)


def test_collect_ratings_writes_timestamped_rating(tmp_path: Path):
    out = collect_ratings(tmp_path, _answers())

    assert "human-ratings" in str(out)
    assert out.parent.parent == tmp_path / "human-ratings"
    assert out.name == "rating.json"

    data = _read(out)
    assert data["overall_score_100"] == pytest.approx(_weighted(_answers()), abs=0.01)
    assert data["comment"] == ""
    assert data["source_binding_status"] == "unbound_no_unique_primary_zip"


def test_collect_ratings_comment_persisted(tmp_path: Path):
    answers = _answers()
    answers["comment"] = "great read"
    out = collect_ratings(tmp_path, answers)
    assert _read(out)["comment"] == "great read"


def test_collect_ratings_comment_defaults_to_empty(tmp_path: Path):
    out = collect_ratings(tmp_path, _answers())
    assert _read(out)["comment"] == ""


def test_collect_ratings_out_of_range_raises(tmp_path: Path):
    with pytest.raises(ValueError):
        collect_ratings(tmp_path, _answers(playability=101))
    with pytest.raises(ValueError):
        collect_ratings(tmp_path, _answers(playability=-1))
    with pytest.raises(ValueError):
        collect_ratings(tmp_path, _answers(musicality=999))


def test_collect_ratings_requires_all_axes(tmp_path: Path):
    with pytest.raises(KeyError):
        collect_ratings(tmp_path, {"playability": 50})


def test_collect_ratings_timestamp_is_iso8601_utc(tmp_path: Path):
    out = collect_ratings(tmp_path, _answers())
    parsed = datetime.fromisoformat(_read(out)["timestamp"])
    assert parsed.tzinfo is not None


def test_collect_ratings_binds_to_unique_primary_zip_sha256(tmp_path: Path):
    payload = {"songName": "T"}
    with zipfile.ZipFile(tmp_path / "primary.zip", "w") as z:
        z.writestr("Info.dat", json.dumps(payload))
    # A second, non-primary (v2) zip must not break unique binding.
    with zipfile.ZipFile(tmp_path / "primary-v2.zip", "w") as z:
        z.writestr("Info.dat", json.dumps(payload))

    out = collect_ratings(tmp_path, _answers())
    data = _read(out)
    assert data["source_binding_status"] == "bound_to_primary_zip"
    assert data["source_map"].endswith("primary.zip")
    assert len(data["source_map_sha256"]) == 64


def test_collect_ratings_unbound_when_no_unique_primary_zip(tmp_path: Path):
    out = collect_ratings(tmp_path, _answers())
    assert _read(out)["source_map"] is None
    assert _read(out)["source_map_sha256"] is None
