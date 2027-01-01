import json

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from beatbench.cli import app
from tests.fixtures_helpers import valid_pkg


@pytest.mark.parametrize("track,client", [("native-cli", "agy"), ("opencode-variation", "opencode")])
def test_four_distinct_briefs(tmp_path, monkeypatch, track, client):
    monkeypatch.chdir(tmp_path)
    sf.write("a.ogg", np.zeros(8000), 8000)
    (tmp_path / "cover.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    prompts = {}
    for mode in ("none", "lite", "medium", "high"):
        result = CliRunner().invoke(app, ["trial", "a.ogg", "--track", track, "--client", client,
                                         "--model", "example", "--dry-run", "--vivify", mode])
        assert result.exit_code == 0, result.output
    for file in tmp_path.glob("results/trials/*/*/trial.json"):
        record = json.loads(file.read_text())
        prompts[record["vivify"]] = (file.parent / "input/prompt.txt").read_text()
    assert "vivify" not in prompts["none"].lower()
    assert "accents" in prompts["lite"]
    assert "Replace" in prompts["medium"]
    assert "world" in prompts["high"]
    assert len(set(prompts.values())) == 4


def test_one_shot_cannot_request_vivify():
    result = CliRunner().invoke(app, ["trial", "a.ogg", "--track", "one-shot-api",
                                     "--model", "example", "--dry-run", "--vivify", "high"])
    assert result.exit_code == 2 and "agent" in result.output.lower()


def test_unverified_scene_never_proves_world_quality():
    from beatbench.runner.vivify import scene_evidence
    pkg = valid_pkg()
    assert scene_evidence(pkg, "high", None)["status"] == "missing"
    profile = pkg.info["difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]
    profile["_customData"] = {"_requirements": ["Vivify"]}
    events = [{"b": 1, "t": "SetRenderingSettings", "d": {"renderSettings": {"fog": 1}}}]
    pkg.difficulties["ExpertPlus.dat"]["customData"] = {"customEvents": events}
    assert scene_evidence(pkg, "high", None)["status"] == "needs_playtest"
    assert scene_evidence(pkg, "none", None)["status"] == "unprompted"
    events.append({"b": 4, "t": "InstantiatePrefab", "d": {"asset": "missing.prefab"}})
    with pytest.raises(ValueError, match="asset"):
        scene_evidence(pkg, "medium", None)


def test_bundle_integrity_and_prefab_references(tmp_path):
    from hashlib import sha256
    from beatbench.runner.vivify import load_pack, scene_evidence
    bundle = tmp_path / "bundleWindows2021.vivify"
    bundle.write_bytes(b"fixture")
    manifest = tmp_path / "vivify-bundle-manifest.json"
    manifest.write_text(json.dumps({"bundle_file": bundle.name, "bundle_crc": 12,
        "bundle_sha256": sha256(bundle.read_bytes()).hexdigest(),
        "assets": [{"vivify_asset_path": "assets/arch.prefab"}]}))
    pack = load_pack(manifest)
    pkg = valid_pkg()
    profile = pkg.info["difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]
    profile["_customData"] = {"_requirements": ["Vivify"]}
    pkg.difficulties["ExpertPlus.dat"]["customData"] = {"customEvents": [
        {"b": 0, "t": "InstantiatePrefab", "d": {"asset": "assets/arch.prefab"}}]}
    evidence = scene_evidence(pkg, "lite", pack)
    assert evidence["prefab_instances"] == 1
    assert pkg.info["_customData"]["_assetBundle"]["_windows2021"] == 12
    bundle.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA"):
        load_pack(manifest)


def test_original_scenery_source_archives(tmp_path):
    import zipfile
    from tools.scene_kit import write_models
    models = write_models(tmp_path)
    assert len(models) >= 4
    for model in models:
        with zipfile.ZipFile(model) as source:
            obj, = source.namelist()
            lines = source.read(obj).decode().splitlines()
            vertices = [row for row in lines if row.startswith("v ")]
            faces = [row.split()[1:] for row in lines if row.startswith("f ")]
            assert faces and all(0 < int(i) <= len(vertices) for face in faces for i in face)
