"""Reproduce synthetic stress tests; no human ratings or fitted parameters."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np

from beatbench.scoring import scoring_v7_1 as v7
from beatbench.types import GeneratedPackage


def make_controls():
    # Three repeating section types. Every type includes the same metronome
    # pulse; extra attacks and the spatial vocabulary depend on the section.
    kinds = np.array([0, 1, 2, 1, 0, 2, 2, 0, 1, 0, 2, 1])
    edges = np.arange(len(kinds) + 1) * 4.0
    duration = float(edges[-1])
    notes, events, strengths = [], [], []
    for w, kind in enumerate(kinds.tolist()):
        slots = sorted(set(range(0, 16, 2)) | set(range(1, kind * 8, 2)))
        for j, slot in enumerate(slots):
            beat = 8 * w + 0.25 + slot / 2
            hand, up = j % 2, (j // 2) % 2
            lane = int((j // 4 + kind) % 2)
            direction = ((1, 0), (6, 4), (7, 5))[kind][up]
            notes.append(dict(b=beat, c=hand, x=3 - lane if hand else lane, y=2 * up, d=direction))
            strengths.append((kind + 1) * (1.5 if slot % 4 == 0 else 1))
            events.append(dict(b=beat, et=j % 2, i=1 if up else 5, f=0.3 * (kind + 1)))

    attacks = np.array([n["b"] / 2 for n in notes])
    env = np.zeros(int(duration * 200))
    env[np.rint(attacks * 200).astype(int)] = strengths
    ssm = 1 - np.abs(kinds[:, None] - kinds[None, :]) * 0.9
    features = dict(duration=duration, truncated=False, n_win=len(kinds), sec_len=4,
                    edges=edges, levels=-24.0 + 6 * kinds, audible=np.ones(len(kinds), bool),
                    sec_attacks=np.histogram(attacks, edges)[0], atk_times=attacks,
                    atk_strengths=np.array(strengths), env_comb=env, sr_proc=200, hop=1,
                    audio_ssm=ssm, audio_novelty=1 - np.diag(ssm, 1))
    profile = {"_beatmapFilename": "Expert.dat", "_noteJumpMovementSpeed": 16}
    info = {"beatsPerMinute": 120, "difficultyBeatmapSets": [{"_difficultyBeatmaps": [profile]}]}
    reference = dict(version="3.3.0", colorNotes=notes, basicBeatmapEvents=events)
    cases = {"responsive": reference}

    def variant(name, source=reference):
        cases[name] = deepcopy(source)
        return cases[name]

    for n in variant("shift")["colorNotes"]:
        n["b"] += 0.2
    for n in variant("drift")["colorNotes"]:
        n["b"] *= 1 + 0.2 / (duration * 2)
    variant("partial")["colorNotes"] = [n for n in notes if n["b"] < duration]
    variant("reuse")["colorNotes"] = notes + [dict(n, b=n["b"] + 0.04) for n in notes]
    variant("metronome")["colorNotes"] = [
        dict(notes[j % 4], b=j + 0.25) for j in range(int(duration * 2))
    ]
    permutation = np.random.default_rng(2027).permutation(kinds)
    for j, n in enumerate(variant("scrambled")["colorNotes"]):
        kind = permutation[int(n["b"] // 8)]
        n["d"] = ((1, 0), (6, 4), (7, 5))[kind][(j // 2) % 2]
    burst = variant("local_burst")
    for n in burst["colorNotes"]:
        if 16 <= n["b"] < 24 and n["c"] == 0:
            n.update(x=0, y=0, d=1)
    variant("distant_bombs", burst)["bombNotes"] = [
        dict(b=n["b"] + 0.25, x=3, y=2) for n in notes if 16 <= n["b"] < 24 and n["c"] == 0
    ]
    dark = variant("dark")
    dark["basicBeatmapEvents"] = []
    variant("custom_spam", dark)["customData"] = {
        "customEvents": [dict(b=n["b"], t="AnimateTrack", d={}) for n in notes] * 10
    }
    variant("static_spam")["basicBeatmapEvents"] = [dict(b=n["b"], et=0, i=1) for n in notes]
    variant("toggle_spam")["basicBeatmapEvents"] = [
        dict(b=n["b"], et=0, i=1 if j % 2 else 5) for j, n in enumerate(notes)
    ]
    variant("duplicates")["basicBeatmapEvents"] *= 10
    for e in variant("shifted_lights")["basicBeatmapEvents"]:
        e["b"] += 0.2
    # Existing path for stat(); both scorers receive the same in-memory features.
    return features, {
        name: GeneratedPackage(info, {"Expert.dat": data}, Path(__file__), None)
        for name, data in cases.items()
    }


def main():
    from beatbench.scoring.scoring_v8 import assess_package_v8

    features, cases = make_controls()
    print("Synthetic probes only. Full scores use different aggregation rules.")
    print(f"{'case':16} {'v7.1':>7} {'v8':>7} {'play':>7} {'music':>7} {'flow':>7} {'motif':>7} {'lights':>7}")
    with patch.object(v7, "_extract_audio_features", return_value=features):
        for name, pkg in cases.items():
            old = v7.assess_package_v7(pkg)
            new = assess_package_v8(pkg)
            axes = new["difficulty_assessments"]["Expert.dat"]["axes"]
            values = [old["experimental_score"], new["experimental_score"], new["gameplay_score"]]
            values.extend(axes[k]["score"] for k in (
                "musicality", "choreography_flow", "motif_development", "presentation_staging"
            ))
            print(f"{name:16}", *(f"{v!s:>7}" for v in values))


if __name__ == "__main__":
    main()
