"""Uncalibrated, offline BeatBench proxies. See docs/scoring-v8.md."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import scoring_v7_1 as v7

VERSION = "experimental-v8.0"
CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PARAMETERS = {
    **v7.PARAMETERS,
    "local_transitions": 8,
    "local_penalty": 0.50,
    "minimum_light_changes": 4,
    "minimum_level_spread_db": 1.0,
}


def _musicality(data, hits, clock, features):
    base = v7._score_musicality(data, hits, clock, features)
    if base["score"] is None:
        return base
    ev = base["evidence"]
    attacks = features["atk_times"]
    times = np.unique([clock.seconds(n["b"]) for n in hits])
    times = times[(times >= 0) & (times < features["duration"])]
    right = np.searchsorted(attacks, times)
    left = np.maximum(0, right - 1)
    right = np.minimum(right, len(attacks) - 1)
    nearest = np.where(abs(times - attacks[left]) <= abs(times - attacks[right]), left, right)
    errors = times - attacks[nearest]
    matched = np.unique(nearest[abs(errors) <= PARAMETERS["attack_tolerance_seconds"]])
    distinct = len(matched) / len(times)
    coverage = len(matched) / len(attacks)
    # Treat a repeated chord as one timestamp. Several nearby hits cannot
    # claim several matches against one detected attack.
    edges = features["edges"]
    eligible = features["audible"] & (features["sec_attacks"] > 0)
    counts = np.histogram(attacks[matched], edges)[0]
    if not eligible.any():
        return v7._axis_result(None, ev, ["No audible windows with attacks."])
    phrases = float(np.mean(counts[eligible] > 0))
    precision = 0.45 * ev["within_50ms"] + 0.55 * ev["within_25ms"]
    lift = max(ev["onset_env_lift"], (ev["excess_25ms"] + ev["excess_50ms"]) / 2)
    ratio = ev["accent_emphasis_ratio"]
    accent = v7._clip((ratio - 1) / 0.6) if ratio is not None else 0.0
    timing = (0.4 * precision + 0.5 * lift + 0.1 * accent * lift)
    unique_fraction = len(matched) / max(1, int(np.sum(abs(errors) <= PARAMETERS["attack_tolerance_seconds"])))
    raw = timing * unique_fraction * (0.5 + 0.25 * math.sqrt(coverage) + 0.25 * phrases)
    score = v7._clip(raw) ** PARAMETERS["gamma_musicality"]
    if ev["off_beat_guarded"]:
        score = min(score, PARAMETERS["off_beat_musicality_ceiling"])
    ev.update(distinct_precision=round(distinct, 4), attack_coverage=round(coverage, 4),
              phrase_coverage=round(phrases, 4), matched_attacks=len(matched),
              accent_coupling_score=round(accent, 4))
    return v7._axis_result(score, ev, [
        "Nearest attack attribution is conservative. Four-second windows approximate phrases.",
        "Phase search is diagnostic; scoring uses the original timestamps.",
    ])


def _local_burden(hits, clock):
    """Worst rolling same-hand mean; unknown geometry interrupts a run."""
    width = PARAMETERS["local_transitions"]
    worst = 0.0
    for hand, swings in enumerate(v7._group_hand_swings(hits, clock)):
        costs = []
        for prev, cur in zip(swings, swings[1:]):
            tail, head = prev[-1], cur[0]
            start = tail if v7._note_angle_deg(tail) is not None else prev[0]
            if any(v7._geometry_is_unknown(n) or v7._note_angle_deg(n) is None for n in (start, head)):
                costs.clear()
                continue
            gap = clock.seconds(head["b"]) - clock.seconds(tail["b"])
            same = (v7._parity_family(hand, start["d"], start.get("a") or 0)
                    == v7._parity_family(hand, head["d"], head.get("a") or 0))
            parity = v7._clip(1 - gap / PARAMETERS["fast_parity_seconds"]) if same else 0.0
            distance = math.hypot(head["x"] - tail["x"], head["y"] - tail["y"])
            # Subtract a cell for the two half-strokes before measuring excess travel.
            speed = max(0, distance - 1) / max(gap, 1e-4)
            travel = v7._clip(speed / PARAMETERS["comfortable_hand_speed_cells_s"] - 1)
            costs.append(1.0 if gap <= 1e-4 else max(parity, travel))
            if len(costs) >= width:
                worst = max(worst, sum(costs[-width:]) / width)
    return worst


def _flow(data, hits, clock):
    # A timestamp between two notes does not establish a hand reset. Keep
    # original bombs for readability and never mutate the user's chart.
    base = v7._score_choreography_flow(dict(data, bombNotes=[]), hits, clock)
    if base["score"] is None:
        return base
    burden = _local_burden(hits, clock)
    ev = base["evidence"]
    ev.update(worst_local_burden=round(burden, 4), bomb_reset_credit=False)
    score = base["raw_proxy_0_1"] * (1 - PARAMETERS["local_penalty"] * burden)
    return v7._axis_result(score, ev, [
        "Planar travel and parity heuristics; intentional bomb resets may be over-penalized.",
    ])


def _motif(data, clock, features):
    notes = data.get("colorNotes") or []
    windows = [int(clock.seconds(n["b"]) // features["sec_len"])
               for n in notes if n["d"] in v7._ANGLES]
    counts = np.histogram(windows, np.arange(features["n_win"] + 1) - 0.5)[0]
    active = np.flatnonzero(counts >= 3)
    if len(active) >= 6:
        sub = features["audio_ssm"][np.ix_(active, active)]
        if np.std(sub[np.triu_indices(len(active), k=2)]) < 1e-6:
            return v7._axis_result(None, {"active_sections": len(active)},
                                   ["No measurable audio contrast across mapped sections."])
    # Some v7 shuffled pattern matrices have constant off-diagonal entries.
    # Suppress the undefined division only here and abstain if it propagates.
    with np.errstate(invalid="ignore", divide="ignore"):
        base = v7._score_motif_development(data, clock, features)
    ev = base["evidence"]
    if any(isinstance(v, float) and not math.isfinite(v) for v in ev.values()):
        return v7._axis_result(None, {"active_sections": len(active)},
                               ["Degenerate motif permutation comparison."])
    if base["score"] is None:
        return base
    # The original proxy already includes both coherence signals. Multiplying
    # it by the same weak correlation again would erase varied choreography.
    contrast = ev["bigram_jaccard_similar_audio"] - ev["bigram_jaccard_different_audio"]
    support = max(ev["ssm_support"], v7._clip(contrast / 0.22))
    # Loop prevalence is already in the first term. Applying it to both
    # makes an isolated broken phrase look like a beneficial new pattern.
    before = (base["raw_proxy_0_1"] + support) / 2
    ev.update(before_gamma=round(before, 6), audio_support=round(support, 4))
    return v7._axis_result(before ** PARAMETERS["gamma_motif"], ev, base["limitations"])


def _correlation(signal, response):
    if np.std(signal) < 1e-6:
        return None
    if np.std(response) < 1e-6:
        return 0.0
    return float(np.corrcoef(signal, response)[0, 1])


def _structure(hits, clock, features):
    times = np.array([clock.seconds(n["b"]) for n in hits])
    valid = times[(times >= 0) & (times < features["duration"])]
    edges = features["edges"]
    counts = np.histogram(valid[valid < edges[-1]], edges)[0]
    audible = features["audible"]
    ev = dict(actual_nps=round(len(valid) / features["duration"], 3),
              notes_outside_audio=len(times) - len(valid), audible_windows=int(audible.sum()),
              empty_audible_windows=int(np.sum(audible & (counts == 0))))
    if len(counts) < 4 or not len(valid) or not audible.any():
        return v7._axis_result(None, ev, ["Insufficient mapped or audible sections."])
    levels = features["levels"]
    corr = {
        "level_dbfs": _correlation(levels, counts)
        if np.ptp(levels) >= PARAMETERS["minimum_level_spread_db"] else None,
        "onset_count": _correlation(features["sec_attacks"], counts),
        "boundary": _correlation(features["audio_novelty"], abs(np.diff(counts))),
    }
    ev["correlations"] = corr
    supported = [max(0, c) for c in corr.values() if c is not None]
    if not supported:
        return v7._axis_result(None, ev, ["No varying audio predictor for density response."])
    coverage = float(np.mean(counts[audible] > 0))
    outside = len(times) - len(valid)
    audible_share = float(counts[audible].sum()) / max(1, int(counts.sum()) + outside)
    ev.update(audible_coverage_fraction=round(coverage, 4),
              audible_note_fraction=round(audible_share, 4))
    raw = (0.8 * float(np.mean(supported)) + 0.2 * coverage) * audible_share
    return v7._axis_result(raw ** PARAMETERS["gamma_structure"], ev, [
        "Positive correlations are descriptive. A short final partial window is excluded.",
    ])


def _light_changes(data, clock, duration):
    # Coalesce simultaneous writes by channel, then count observable state
    # changes once per timestamp, even if several channels change together.
    writes = {}

    def record(beat, channel, value, brightness):
        if not v7._finite(beat) or not v7._finite(brightness):
            return
        t = clock.seconds(beat)
        if 0 <= t < duration:
            intensity = round(v7._clip(brightness), 2)
            writes[round(t, 3), channel] = (value, intensity) if intensity else None

    for e in data.get("basicBeatmapEvents") or []:
        channel, value = e.get("et"), e.get("i")
        if channel in range(5) and value in range(13):
            record(e.get("b"), ("basic", channel), value, e.get("f", 1) if value else 0)
    for group in data.get("lightColorEventBoxGroups") or []:
        if not v7._finite(group.get("b")) or not isinstance(group.get("g"), int):
            continue
        for box in group.get("e") or []:
            for e in box.get("e", box.get("l")) or []:
                if e.get("c") in (0, 1, 2) and v7._finite(e.get("b", 0)):
                    record(group["b"] + e.get("b", 0), ("box", group["g"]), e["c"], e.get("s"))
    states, changes = {}, {}
    for (t, channel), state in sorted(writes.items()):
        if states.get(channel) != state:
            changes[t] = max(changes.get(t, 0), state[1] if state else 0)
            states[channel] = state
    return np.asarray(list(changes)), np.asarray(list(changes.values()))


def _presentation(data, clock, features):
    times, intensity = _light_changes(data, clock, features["duration"])
    ev = {"distinct_light_changes": len(times)}
    limits = ["Basic channels and explicit V3 color states only. No rendering or custom event credit."]
    attacks = features["atk_times"]
    if len(attacks) < 8:
        return v7._axis_result(None, ev, ["Insufficient attacks for lighting alignment."])
    if len(times) < PARAMETERS["minimum_light_changes"]:
        return v7._axis_result(0, ev, limits)
    # Reuse the same seeded circular-shift null as note timing.
    dur = features["duration"]
    rng = np.random.default_rng(PARAMETERS["seed_timing"] + 7)
    shifts = rng.uniform(0.25, dur - 0.25, PARAMETERS["null_shifts"])
    tol = PARAMETERS["light_tolerance_seconds"]
    alignment = float(np.mean(v7._distances(times, attacks) <= tol))
    null = float(np.mean([np.mean(v7._distances((times + s) % dur, attacks) <= tol) for s in shifts]))
    excess = v7._clip((alignment - null) / max(1e-6, 1 - null))
    audible = features["audible"]
    counts = np.histogram(times, features["edges"])[0]
    coverage = float(np.mean(counts[audible] > 0)) if audible.any() else 0.0
    # Toggling colors on every attack mechanically tracks attack density.
    # Require independent intensity variation for the dynamic component.
    active = audible & (counts > 0)
    levels = features["levels"][active]
    rate = brightness = None
    spread = 0.0
    if len(levels) >= 4 and np.ptp(levels) >= PARAMETERS["minimum_level_spread_db"]:
        rate = _correlation(levels, counts[active])
        sums = np.histogram(times, features["edges"], weights=intensity)[0]
        means = sums[active] / counts[active]
        brightness = _correlation(levels, means)
        spread = float(np.quantile(means, 0.90) - np.quantile(means, 0.10))
    ev.update(light_attack_alignment_50ms=round(alignment, 4), shifted_null_50ms=round(null, 4),
              light_attack_excess_50ms=round(excess, 4), change_coverage=round(coverage, 4),
              change_energy_correlation=rate, intensity_energy_correlation=brightness,
              intensity_spread=round(spread, 4))
    dynamics = max(0, brightness or 0) * v7._clip(spread / 0.5)
    raw = excess * coverage * (0.45 + 0.15 * max(0, rate or 0) + 0.40 * dynamics)
    return v7._axis_result(raw ** PARAMETERS["gamma_presentation"], ev, limits)


def _assess(data, info, profile, features, target_nps):
    data = v7.normalize_beatmap(data)
    if (info.get("songTimeOffset") or data.get("_BPMChanges")
            or (data.get("customData") or {}).get("_BPMChanges")
            or any(e.get("et") == 100 for e in data.get("basicBeatmapEvents") or [])):
        raise ValueError("Unsupported song offset or legacy BPM changes")
    clock = v7.BeatClock(info.get("beatsPerMinute"), data.get("bpmEvents"))
    # The legacy flow helper expects a tail color; native V3 arcs use one color.
    data = dict(data, sliders=[dict(a, tc=a["c"]) for a in data.get("sliders") or []])
    if sum(max(1, int(c["sc"])) for c in data.get("burstSliders") or []) > 100_000:
        raise ValueError("Excessive chain projection")
    hits = v7.discrete_hits(data)
    if any(not v7._finite(n["b"]) or not v7._finite(n.get("a", 0)) for n in hits):
        raise ValueError("Non-finite note time or angle")
    axes = {"choreography_flow": _flow(data, hits, clock)}
    if features is None or features["truncated"]:
        for key in v7.WEIGHTS:
            if key not in axes:
                axes[key] = v7._axis_result(None, {}, ["Complete decoded audio required."])
    else:
        axes.update(
            musicality=_musicality(data, hits, clock, features),
            motif_development=_motif(data, clock, features),
            structure_dynamics=_structure(hits, clock, features),
            readability=v7._score_readability(data, hits, clock, profile, features),
            presentation_staging=_presentation(data, clock, features),
        )
    caps = v7._compute_caps(axes)
    raw_play = v7.geometric_score(axes, v7.GAMEPLAY_WEIGHTS)
    play = v7._apply_caps(raw_play, caps)
    light = axes["presentation_staging"]["raw_proxy_0_1"]
    full = None
    if play is not None and light is not None:
        full = round(play * (1 - v7.WEIGHTS["presentation_staging"] * (1 - light)), 2)
    actual = axes["structure_dynamics"]["evidence"].get("actual_nps")
    within = None if actual is None or target_nps is None else (
        abs(actual - target_nps) <= target_nps * PARAMETERS["density_tolerance"]
    )
    return dict(axes=axes, caps=caps, experimental_score=full, experimental_score_100=full,
                gameplay_score=round(play, 2) if play is not None else None,
                unrated_axes=[k for k, v in axes.items() if v["score"] is None],
                requirements=dict(target_nps=target_nps, actual_nps=actual, within_density_tolerance=within))


def assess_package_v8(pkg: Any, diagnostics=None, target_nps=None) -> dict:
    """Evaluate every difficulty independently. Diagnostics and labels do not determine scores."""
    del diagnostics
    features = audio_error = None
    try:
        path = Path(pkg.audio_path).resolve()
        stat = path.stat()
        features = v7._extract_audio_features(str(path), stat.st_size, stat.st_mtime_ns)
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
        audio_error = f"{type(exc).__name__}: {exc}"
    info = {k.removeprefix("_"): v for k, v in pkg.info.items()}
    reviews = {}
    for name, data in pkg.difficulties.items():
        try:
            reviews[name] = _assess(data, info, v7._find_profile(info, name), features, target_nps)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
            reviews[name] = dict(experimental_score=None, gameplay_score=None, axes={},
                                 reason=f"{type(exc).__name__}: {exc}")

    def minimum(key):
        values = [review[key] for review in reviews.values()]
        return min(values) if values and None not in values else None

    return {
        "version": VERSION, "baseline_version": v7.VERSION,
        "score_kind": "uncalibrated_machine_proxy_0_100",
        "calibration_status": "awaiting_blind_player_ratings", "quality_score": None,
        "experimental_score": minimum("experimental_score"), "gameplay_score": minimum("gameplay_score"),
        "difficulty_assessments": reviews, "difficulty_policy": "minimum; all difficulties required",
        "audio_error": audio_error, "audio_decoded_seconds": features["duration"] if features else None,
        "audio_truncated": bool(features["truncated"]) if features else None,
        "weights": dict(v7.WEIGHTS), "gameplay_weights": dict(v7.GAMEPLAY_WEIGHTS),
        "parameters": dict(PARAMETERS), "code_sha256": CODE_SHA256, "baseline_sha256": v7.CODE_SHA256,
        "explanation": (
            "Uncalibrated proxies. Capped geometric gameplay × (0.70 + 0.30 × verified lighting proxy). "
            "Missing required axes propagate null. See each difficulty's axes, evidence and caps."
        ),
    }
