"""Paired interventions on synthetic impulses. No chart or player labels."""
from copy import deepcopy
from pathlib import Path
import json
import runpy

import numpy as np
import pytest
import soundfile as sf

from beatbench.scoring import scoring_v7_1 as baseline
from beatbench.types import GeneratedPackage


@pytest.fixture(scope="module")
def controls():
    path = Path(__file__).parents[1] / "tools" / "calibrate_v8.py"
    assert path.is_file(), "missing reproducible v8 controls"
    return runpy.run_path(str(path))["make_controls"]()


@pytest.fixture(scope="module")
def results(controls):
    from beatbench.scoring.scoring_v8 import assess_package_v8

    features, packages = controls
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(baseline, "_extract_audio_features", lambda *_: features)
        return {key: assess_package_v8(pkg) for key, pkg in packages.items()}


def axis(results, case, name):
    return results[case]["difficulty_assessments"]["Expert.dat"]["axes"][name]


def test_version_and_evidence(results):
    result = results["responsive"]
    assert baseline.VERSION == "experimental-v7.1"
    assert result["version"] == "experimental-v8.0"
    assert result["quality_score"] is None
    assert result["explanation"]
    assert 0 < result["experimental_score"] <= result["gameplay_score"] <= 100
    json.dumps(results, allow_nan=False)


@pytest.mark.parametrize("case", ["shift", "drift", "partial", "metronome", "local_burst"])
def test_damage_reduces_both_scores(results, case):
    for metric in ("experimental_score", "gameplay_score"):
        assert results["responsive"][metric] > results[case][metric]


def test_shift_and_drift_have_timing_evidence(results):
    ref = axis(results, "responsive", "musicality")
    for case in ("drift", "shift"):
        bad = axis(results, case, "musicality")
        assert bad["score"] < ref["score"]
        assert bad["evidence"]["within_25ms"] < ref["evidence"]["within_25ms"]
        assert bad["evidence"]["tempo_and_phase"]["best_phase_offset_ms"] is not None


def test_precision_cannot_replace_coverage(results):
    ref = axis(results, "responsive", "musicality")
    for case in ("partial", "reuse"):
        bad = axis(results, case, "musicality")
        assert bad["evidence"]["within_50ms"] == ref["evidence"]["within_50ms"]
        assert bad["score"] < ref["score"]
    partial = axis(results, "partial", "musicality")["evidence"]
    assert partial["attack_coverage"] < ref["evidence"]["attack_coverage"]
    assert partial["phrase_coverage"] < ref["evidence"]["phrase_coverage"]
    assert axis(results, "reuse", "musicality")["evidence"]["distinct_precision"] < 1


def test_local_damage_and_distant_bomb(results, controls):
    bad = axis(results, "local_burst", "choreography_flow")
    clean = axis(results, "responsive", "choreography_flow")
    assert bad["score"] < clean["score"]
    assert bad["evidence"]["worst_local_burden"] > clean["evidence"]["worst_local_burden"]
    assert bad == axis(results, "distant_bombs", "choreography_flow")
    assert results["local_burst"]["gameplay_score"] == results["distant_bombs"]["gameplay_score"]
    _, packages = controls
    data = packages["distant_bombs"].difficulties["Expert.dat"]
    legacy = baseline._score_choreography_flow(data, baseline.discrete_hits(data), baseline.BeatClock(120))
    assert legacy["evidence"]["fast_parity_breaks"] < bad["evidence"]["fast_parity_breaks"]


def test_motif_gamma_and_rigid_loop(results):
    ref = axis(results, "responsive", "motif_development")
    loop = axis(results, "metronome", "motif_development")
    assert ref["score"] > loop["score"]
    assert ref["raw_proxy_0_1"] == pytest.approx(
        ref["evidence"]["before_gamma"] ** baseline.PARAMETERS["gamma_motif"], abs=2e-6
    )
    assert 0 < ref["evidence"]["before_gamma"] < 1


def test_scrambled_spatial_phrases_at_identical_timings(results):
    for name in ("musicality", "structure_dynamics"):
        assert axis(results, "scrambled", name) == axis(results, "responsive", name)
    assert axis(results, "scrambled", "motif_development")["score"] < axis(
        results, "responsive", "motif_development"
    )["score"]


def test_motif_does_not_multiply_the_same_weak_evidence_twice(controls, monkeypatch):
    from beatbench.scoring.scoring_v8 import _motif
    features, packages = controls
    data = packages["responsive"].difficulties["Expert.dat"]
    # A varied map with weak section similarity already has a low v7 raw proxy.
    # The second term must contribute independently, without vetoing the first.
    evidence = dict(ssm_support=.05, bigram_jaccard_similar_audio=.06,
                    bigram_jaccard_different_audio=.08, loop_guard=1.0)
    monkeypatch.setattr(baseline, "_score_motif_development",
                        lambda *_: baseline._axis_result(.24, evidence))
    result = _motif(data, baseline.BeatClock(120), features)
    assert .05 < result["evidence"]["before_gamma"] < .24


def test_last_partial_section_is_not_counted_as_silence(controls):
    from beatbench.scoring.scoring_v8 import _structure
    features, packages = controls
    hits = packages["responsive"].difficulties["Expert.dat"]["colorNotes"]
    extra = [dict(hits[-1], b=96.5)]
    result = _structure(hits + extra, baseline.BeatClock(120), dict(features, duration=49))
    assert result["evidence"]["audible_note_fraction"] == 1


def test_presentation_requires_real_changes(results):
    for case in ("custom_spam", "static_spam", "dark"):
        assert axis(results, case, "presentation_staging")["score"] == 0
        assert results[case]["experimental_score"] < results["responsive"]["experimental_score"]
        assert results[case]["gameplay_score"] == results["responsive"]["gameplay_score"]
    assert results["duplicates"]["experimental_score"] == results["responsive"]["experimental_score"]
    assert results["shifted_lights"]["experimental_score"] < results["responsive"]["experimental_score"]
    assert results["toggle_spam"]["experimental_score"] < results["responsive"]["experimental_score"]


def test_v3_color_boxes_and_unmapped_light_events(controls, monkeypatch):
    from beatbench.scoring.scoring_v8 import assess_package_v8

    features, packages = controls
    monkeypatch.setattr(baseline, "_extract_audio_features", lambda *_: features)
    pkg = deepcopy(packages["dark"])
    data = pkg.difficulties["Expert.dat"]
    data["lightColorEventBoxGroups"] = [
        {"b": e["b"], "g": e["et"], "e": [{"e": [{"c": int(e["i"] == 1), "s": e["f"]}]}]}
        for e in packages["responsive"].difficulties["Expert.dat"]["basicBeatmapEvents"]
    ]
    lights = axis({"v3": assess_package_v8(pkg)}, "v3", "presentation_staging")
    assert lights["score"] > 0
    data["lightColorEventBoxGroups"] = [{"b": -1, "g": 0, "e": [{"e": [{"c": 1, "s": 1}]}]}] * 100
    assert axis({"v3": assess_package_v8(pkg)}, "v3", "presentation_staging")["score"] == 0


def test_flat_audio_abstains(controls, monkeypatch):
    from beatbench.scoring.scoring_v8 import assess_package_v8

    features, packages = controls
    n = features["n_win"]
    flat = dict(features, levels=np.full(n, -10.0), sec_attacks=np.full(n, 8),
                audio_novelty=np.zeros(n - 1), audio_ssm=np.ones((n, n)))
    monkeypatch.setattr(baseline, "_extract_audio_features", lambda *_: flat)
    result = assess_package_v8(packages["metronome"])
    for name in ("structure_dynamics", "motif_development"):
        assert axis({"flat": result}, "flat", name)["score"] is None
    assert result["experimental_score"] is result["gameplay_score"] is None


def test_real_impulses_package_policy_and_immutability(tmp_path, controls):
    from beatbench.scoring.scoring_v8 import assess_package_v8

    features, packages = controls
    pkg = deepcopy(packages["responsive"])
    pkg.audio_path = tmp_path / "impulses.wav"
    sr = 22050
    samples = np.zeros(int(features["duration"] * sr))
    for t, strength in zip(features["atk_times"], features["atk_strengths"]):
        samples[round(t * sr)] = strength / features["atk_strengths"].max()
    sf.write(pkg.audio_path, samples, sr)
    original = deepcopy(pkg)
    result = assess_package_v8(pkg, target_nps=100)
    assert original == pkg
    assert result["experimental_score"] is not None, result
    pkg.info["levelAuthorName"] = "anonymous"
    assert assess_package_v8(pkg)["experimental_score"] == result["experimental_score"]
    pkg.difficulties["empty.dat"] = {"colorNotes": []}
    missing = assess_package_v8(pkg)
    assert missing["experimental_score"] is missing["gameplay_score"] is None
    assert missing["difficulty_assessments"]["Expert.dat"]["gameplay_score"] == result["gameplay_score"]


def test_missing_audio_and_invalid_timebase(tmp_path):
    from beatbench.scoring.scoring_v8 import assess_package_v8

    pkg = GeneratedPackage({"beatsPerMinute": 120}, {"x": {"colorNotes": []}},
                           tmp_path / "missing.wav", None)
    result = assess_package_v8(pkg)
    assert result["audio_error"]
    assert result["experimental_score"] is result["gameplay_score"] is None
    pkg.info["beatsPerMinute"] = 0
    assert assess_package_v8(pkg)["difficulty_assessments"]["x"]["reason"]
