import json

from typer.testing import CliRunner

from beatbench.cli import app


def test_summary_separates_conditions_and_retains_failures(tmp_path):
    base = dict(protocol="three-tracks-v1", track="native-cli", client="codex", model="m",
                prompt_style="minimal", vivify="none", timeout_s=900, signal="original-ogg",
                input_sha256={"song.ogg": "s", "cover.png": "c", "prompt.txt": "p"},
                brief_sha256="b", difficulty="Hard", bundle_sha256=None, private="do not export",
                scene={"status": "not_requested"}, scorer="experimental-v8.0", status="ok", score=70)
    for i, patch in enumerate([{}, {"score": 50}, {"status": "preview"}, {"status": "invalid"},
                               {"status": "failed"}, {"status": "unrated"}, {"vivify": "high",
                                "scene": {"status": "missing"}}, {"prompt_style": "legacy"},
                               {"track": "opencode-variation", "client": "opencode"}]):
        folder = tmp_path / "runs" / patch.get("track", "native-cli") / str(i)
        folder.mkdir(parents=True)
        (folder / "trial.json").write_text(json.dumps({**base, "id": str(i), **patch}))
    output = tmp_path / "summary.json"
    result = CliRunner().invoke(app, ["trial-report", str(tmp_path / "runs"), "--out", str(output)])
    assert result.exit_code == 0, result.output
    raw = output.read_text()
    assert "do not export" not in raw
    rows = json.loads(raw)["groups"]
    assert len(rows) == 4
    row, = [r for r in rows if r["attempts"] == 5]
    assert row["rated"] == 2 and row["median_score"] == 60
    assert row["statuses"] == {"ok": 2, "failed": 1, "invalid": 1, "unrated": 1}
    high, = [r for r in rows if r["vivify"] == "high"]
    assert high["scene_statuses"] == {"missing": 1}


def test_offline_score_existing_directory(tmp_path):
    import numpy as np
    import soundfile as sf
    from tests.fixtures_helpers import valid_pkg
    pkg = valid_pkg()
    (tmp_path / "Info.dat").write_text(json.dumps(pkg.info))
    (tmp_path / "ExpertPlus.dat").write_text(json.dumps(pkg.difficulties["ExpertPlus.dat"]))
    sf.write(tmp_path / "song.ogg", np.zeros(44100), 22050)
    result = CliRunner().invoke(app, ["score-v8", str(tmp_path)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["version"] == "experimental-v8.0"
    assert data["experimental_score"] is None


def test_static_leaderboard_uses_only_matching_conditions_and_escapes_labels(tmp_path):
    base = dict(protocol="three-tracks-v1", track="native-cli", client="codex", model="<script>1</script>",
                prompt_style="minimal", vivify="none", timeout_s=900, signal="original-ogg",
                input_sha256={"song.ogg": "s", "cover.png": "c", "prompt.txt": "p"},
                brief_sha256="b", difficulty="Hard", bundle_sha256=None, private="secret",
                scorer="experimental-v8.0", status="ok", score=70)
    for i, patch in enumerate([{}, {"client": "agy", "score": 90}, {"status": "invalid"},
                               {"vivify": "lite", "status": "unrated"}, {"timeout_s": 1800}]):
        folder = tmp_path / "native-cli" / str(i)
        folder.mkdir(parents=True)
        (folder / "trial.json").write_text(json.dumps({**base, "id": str(i), **patch}))
    site = tmp_path / "index.html"
    result = CliRunner().invoke(app, ["trial-report", str(tmp_path), "--out", str(tmp_path / "agg.json"),
                                     "--html", str(site)])
    assert result.exit_code == 0, result.output
    html = site.read_text("utf-8")
    assert "<script>" not in html and "secret" not in html and "&lt;script&gt;" in html
    assert html.count("<table>") == 3
    assert html.index("90.00") < html.index("70.00")
    assert "1 / 2" in html and "invalid: 1" in html and "Unrated" in html


def test_empty_leaderboard_has_no_ranks(tmp_path):
    from beatbench.runner.trial_report import render_board, summarize
    html = render_board(summarize(tmp_path))
    assert "No attempts published" in html and "<table>" not in html
