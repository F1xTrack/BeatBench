import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from beatbench.cli import app
from tests.fixtures_helpers import valid_pkg


@pytest.fixture
def answer():
    pkg = valid_pkg()
    pkg.info["coverImageFilename"] = "cover.png"
    return {"info": pkg.info, "difficulty": pkg.difficulties["ExpertPlus.dat"]}


@pytest.fixture
def assets(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sf.write("track.ogg", np.zeros(8000 * 25), 8000)
    (tmp_path / "cover.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "track.yaml").write_text("title: Test\nauthor: Artist\nbpm: 120\n")
    return tmp_path


def invoke(track, *args):
    return CliRunner().invoke(app, ["trial", "track.ogg", "--track", track,
                                    "--model", "test/model", *args], catch_exceptions=False)


def test_preview_stages_matching_prompts_without_clients(assets):
    prompts = []
    for track, client in [("native-cli", "codex"), ("opencode-variation", "opencode")]:
        run = invoke(track, "--client", client, "--dry-run")
        assert run.exit_code == 0, run.output
        trial = next((assets / "results/trials" / track).iterdir())
        prompts.append((trial / "input/prompt.txt").read_text())
        assert json.loads((trial / "trial.json").read_text())["status"] == "preview"
        assert {file.name for file in (trial / "input").iterdir()} == {
            "prompt.txt", "song.ogg", "cover.png"}
    assert prompts[0] == prompts[1]
    assert "answer.json" in prompts[0] and len(prompts[0]) < 1600


@pytest.mark.parametrize("track,client", [
    ("native-cli", "opencode"), ("opencode-variation", "claude"),
    ("one-shot-api", "codex"), ("yolo", "agy"),
])
def test_wrong_client_rejected(assets, track, client):
    assert invoke(track, "--client", client, "--dry-run").exit_code == 2
    assert not (assets / "results").exists()


@pytest.mark.parametrize("mode", ["invalid", "error", "redirect", "ok"])
def test_single_post_even_on_failure(assets, answer, mode, monkeypatch):
    from beatbench.runner import trials
    monkeypatch.setattr(trials, "score", lambda pkg, nps: {"version": "test", "experimental_score": 51})
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response({"error": 503, "redirect": 307}.get(mode, 200))
            self.send_header("Location", "/elsewhere")
            self.end_headers()
            reply = "not json" if mode == "invalid" else json.dumps(answer)
            self.wfile.write(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

    monkeypatch.setenv("BEATBENCH_KEY", "TEST_SECRET_NOT_FOR_DISK")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = invoke("one-shot-api", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1")
        finally:
            server.shutdown()
            thread.join()
    assert len(received) == 1
    assert "tools" not in received[0]
    assert result.exit_code == (0 if mode == "ok" else 1), result.output
    path, = assets.glob("results/trials/*/*/trial.json")
    assert "TEST_SECRET_NOT_FOR_DISK" not in path.read_text()
    record = json.loads(path.read_text())
    assert record["status"] == {"ok": "ok", "invalid": "invalid"}.get(mode, "failed")
    assert (path.parent / "map.zip").exists() == (mode == "ok")
    if mode == "ok":
        with zipfile.ZipFile(path.parent / "map.zip") as bundle:
            assert {name.split("/")[-1] for name in bundle.namelist()} == {
                "Info.dat", "song.ogg", "cover.png", "ExpertPlus.dat"}


@pytest.mark.parametrize("attack", ["path", "rank", "version", "bpm", "duplicate", "chain"])
def test_contract_rejects_bad_answers(assets, answer, attack):
    from beatbench.runner.trials import parse_answer
    from beatbench.meta import load_meta
    inputs = assets / "track.ogg"
    profile = answer["info"]["difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]
    if attack == "path":
        answer["info"]["songFilename"] = "../song.ogg"
    if attack == "rank":
        profile["_difficultyRank"] = 1
    if attack == "version":
        answer["difficulty"]["version"] = "2.0.0"
    if attack == "bpm":
        answer["info"]["beatsPerMinute"] = 140
    if attack == "chain":
        answer["difficulty"]["burstSliders"] = [
            dict(b=2, x=1, y=0, c=0, d=1, tb=3, tx=1, ty=1, sc=10**9, s=1)]
    raw = json.dumps(answer)
    if attack == "duplicate":
        raw = '{"info": {},' + raw[1:]
    with pytest.raises(ValueError):
        parse_answer(raw, load_meta(inputs, {}), assets)


@pytest.mark.parametrize("track,client", [("native-cli", "codex"), ("opencode-variation", "opencode")])
def test_agent_to_game_archive(assets, answer, monkeypatch, track, client):
    from hashlib import sha256
    from beatbench.runner import agent_docker
    from beatbench.scoring.review_io import _load, _map_source

    bundle = assets / "bundleWindows2021.vivify"
    bundle.write_bytes(b"test bytes only")
    manifest = assets / "manifest.json"
    manifest.write_text(json.dumps({
        "bundle_file": bundle.name, "bundle_crc": 42,
        "bundle_sha256": sha256(bundle.read_bytes()).hexdigest(),
        "assets": [{"vivify_asset_path": "assets/arch.prefab"}],
    }))
    profile = answer["info"]["difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]
    profile["_customData"] = {"_requirements": ["Vivify"]}
    answer["difficulty"]["customData"] = {"customEvents": [
        {"b": 1, "t": "InstantiatePrefab", "d": {"asset": "assets/arch.prefab"}}]}

    def submit(actual, model, inputs, outputs, timeout, *, public_web):
        assert not public_web
        assert actual == client and "assets/arch.prefab" in (inputs / "prompt.txt").read_text("utf-8")
        (outputs / "answer.json").write_text(json.dumps(answer))
        return {"client": client}

    monkeypatch.setattr(agent_docker, "run_agent", submit)
    invoke(track, "--client", client, "--vivify", "high", "--scene-pack", str(manifest))
    path, = assets.glob("results/trials/*/*/trial.json")
    record = json.loads(path.read_text())
    assert record["status"] == "unrated"  # Silent test input, real v8 scorer.
    assert record["scene"]["status"] == "needs_playtest"
    archive = path.parent / "map.zip"
    with zipfile.ZipFile(archive) as z:
        info = json.loads(z.read("Artist - Test/Info.dat"))
        assert info["_version"] == "2.2.0" and info["_songFilename"] == "song.ogg"
        assert info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]["_customData"] == profile["_customData"]
        assert info["_customData"]["_assetBundle"] == {"_windows2021": 42}
        assert z.read("Artist - Test/" + bundle.name) == bundle.read_bytes()
    with _map_source(archive) as (info_path, *_):
        pkg, *_ = _load(info_path)
        assert pkg.difficulties["ExpertPlus.dat"] == answer["difficulty"]


def test_disallow_conflicting_info_aliases(assets, answer):
    from beatbench.runner.trials import parse_answer
    from beatbench.meta import load_meta
    answer["info"]["_songFilename"] = "../other.ogg"
    with pytest.raises(ValueError):
        parse_answer(json.dumps(answer), load_meta(assets / "track.ogg", {}), assets)


def test_agent_network_is_an_explicit_condition(assets):
    assert invoke("one-shot-api", "--public-web", "--dry-run").exit_code == 2
    result = invoke("opencode-variation", "--public-web", "--dry-run")
    assert result.exit_code == 0, result.output
    path, = assets.glob("results/trials/*/*/trial.json")
    assert json.loads(path.read_text())["egress"] == "public-web"
