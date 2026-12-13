"""Behavioral metrics for BeatBench maps.

Pure functions only — no imports from ``src.beatbench``. Mirrors the spirit of
the scoring modules (windowed energy envelopes, quiet-zone ratios, librosa
onset alignment) without depending on them.
"""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import librosa
import numpy as np
from scipy import signal, stats

__all__ = [
    "AUDIO_SR",
    "density_series",
    "energy_density_corr",
    "energy_envelope",
    "light_stats",
    "load_audio",
    "load_map",
    "njs_stats",
    "nps_stats",
    "onset_alignment",
    "quiet_violation_rate",
    "vocal_alignment",
]

AUDIO_SR = 22050


# --------------------------------------------------------------------------
# Map loading
# --------------------------------------------------------------------------

def _read_json_bytes(raw: bytes) -> dict:
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except Exception as exc:
        raise ValueError(f"invalid JSON in beatmap file: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("beatmap JSON root must be an object")
    return data


def _pick_difficulty_name(names: list[str]) -> str:
    diff_names = [
        n for n in names
        if n.lower().endswith(".dat") and Path(n).name.lower() != "info.dat"
    ]
    if not diff_names:
        raise ValueError("no difficulty .dat file found")

    def preference(name: str) -> int:
        low = name.lower()
        score = 0
        for token, penalty in (
            ("expertplus", 4), ("expert", 3), ("hard", 2), ("normal", 1),
        ):
            if token in low:
                score -= penalty
                break
        if "standard" in low:
            score -= 1
        return score

    return sorted(diff_names, key=preference)[0]


def _load_pair(get_bytes, names: list[str]) -> tuple[dict, dict, str]:
    """Return (info_dict, difficulty_dict, chosen_difficulty_name)."""
    info_name = next(
        (n for n in names if Path(n).name.lower() == "info.dat"), None)
    chosen = _pick_difficulty_name(names)
    info = _read_json_bytes(get_bytes(info_name)) if info_name else {}
    diff = _read_json_bytes(get_bytes(chosen))
    return info, diff, chosen


def _norm_event(raw: dict) -> dict:
    return {
        "b": float(raw.get("b", 0.0)),
        "etype": int(raw.get("etype", raw.get("_type", raw.get("e", 0)))),
        "value": raw.get("value", raw.get("_value", raw.get("f", raw.get("i", 0)))),
    }


def _element_key(item: dict) -> tuple[float, int, int, int]:
    return (float(item.get("b", 0.0)), int(item.get("x", 0)),
            int(item.get("y", 0)), int(item.get("c", 0)))


def _project_v3_elements(diff: dict, existing: set[tuple] | None = None) -> tuple[list[dict], dict]:
    """Project V3 arcs/chains into discrete timing hits for analytics.

    V3 stores arc heads and chain slices outside ``colorNotes``.  A head is
    one playable hit; a chain contributes its authored ``sc`` slices.  Tails
    extend map coverage but are not counted as extra cuts.  The source JSON is
    never mutated and malformed elements are reported in the returned stats.
    """
    seen = set(existing or ())
    projected: list[dict] = []
    invalid = 0
    arcs = diff.get("sliders", []) or []
    chains = diff.get("burstSliders", []) or []

    for arc in arcs:
        try:
            hit = {"b": float(arc["b"]), "x": int(arc["x"]),
                   "y": int(arc["y"]), "c": int(arc["c"]),
                   "d": int(arc.get("d", 8)), "kind": "arc_head"}
            key = _element_key(hit)
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        if key not in seen:
            seen.add(key)
            projected.append(hit)

    chain_slices = 0
    for chain in chains:
        try:
            count = int(chain["sc"])
            if count < 1:
                raise ValueError("non-positive slice count")
            start, end = float(chain["b"]), float(chain["tb"])
            sx, sy = float(chain["x"]), float(chain["y"])
            tx, ty = float(chain["tx"]), float(chain["ty"])
            color, direction = int(chain["c"]), int(chain.get("d", 8))
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        chain_slices += count
        for index in range(count):
            ratio = index / max(1, count - 1)
            hit = {"b": start + (end - start) * ratio,
                   "x": round(sx + (tx - sx) * ratio),
                   "y": round(sy + (ty - sy) * ratio),
                   "c": color, "d": direction if index == 0 else 8,
                   "kind": "chain_slice"}
            key = _element_key(hit)
            if key not in seen:
                seen.add(key)
                projected.append(hit)

    stats = {
        "arcs": len(arcs),
        "chains": len(chains),
        "chain_slices": chain_slices,
        "arc_duration_beats": sum(
            max(0.0, float(a.get("tb", a.get("b", 0))) - float(a.get("b", 0)))
            for a in arcs if isinstance(a, dict)
            and isinstance(a.get("b"), (int, float))
            and isinstance(a.get("tb"), (int, float))),
        "chain_duration_beats": sum(
            max(0.0, float(c.get("tb", c.get("b", 0))) - float(c.get("b", 0)))
            for c in chains if isinstance(c, dict)
            and isinstance(c.get("b"), (int, float))
            and isinstance(c.get("tb"), (int, float))),
        "invalid_elements": invalid,
    }
    return projected, stats


def _normalize_notes(diff: dict) -> list[dict]:
    notes: list[dict] = []
    if "colorNotes" in diff:  # V3
        for n in diff.get("colorNotes", []):
            notes.append({
                "b": float(n.get("b", 0.0)),
                "x": int(n.get("x", 0)),
                "y": int(n.get("y", 0)),
                "c": int(n.get("c", 0)),
                "d": int(n.get("d", 0)),
            })
        projected, _ = _project_v3_elements(
            diff, {_element_key(note) for note in notes})
        notes.extend(projected)
    elif "_notes" in diff:  # V2
        for n in diff.get("_notes", []):
            if "_type" in n:
                ntype = int(n.get("_type", 0))
                if ntype == 3:  # bomb note
                    continue
                color = 0 if ntype == 0 else 1
                notes.append({
                    "b": float(n.get("_time", 0.0)),
                    "x": int(n.get("_lineIndex", 0)),
                    "y": int(n.get("_lineLayer", 0)),
                    "c": color,
                    "d": int(n.get("_cutDirection", 0)),
                })
            else:  # already-short keys
                notes.append({
                    "b": float(n.get("b", 0.0)),
                    "x": int(n.get("x", 0)),
                    "y": int(n.get("y", 0)),
                    "c": int(n.get("c", 0)),
                    "d": int(n.get("d", 0)),
                })
    else:
        raise ValueError("unrecognized beatmap format (no colorNotes/_notes)")
    notes.sort(key=lambda n: n["b"])
    return notes


def _normalize_events(diff: dict) -> list[dict]:
    if "basicBeatmapEvents" in diff:  # V3
        events = [
            {"b": float(e.get("b", 0.0)), "etype": int(e.get("e", 0)),
             "value": e.get("f", e.get("i", 0))}
            for e in diff.get("basicBeatmapEvents", [])]
    else:  # V2 or pre-normalized
        events = []
        for e in diff.get("_events", diff.get("events", [])):
            if "_time" in e or "_type" in e:
                events.append({
                    "b": float(e.get("_time", 0.0)),
                    "etype": int(e.get("_type", 0)),
                    "value": e.get("_value", 0),
                })
            else:
                events.append(_norm_event(e))
    events.sort(key=lambda e: e["b"])
    return events


def load_map(path: str | Path) -> dict:
    """Load a map from a V3 zip, V2 zip, or extracted folder.

    Returns a normalized dict with keys ``notes``, ``events``, ``njs``,
    ``njs_offset``, ``bpm`` and ``format`` ("v3" | "v2").
    Raises ValueError when the path is unreadable.
    """
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("*.dat"))
        if not files:
            raise ValueError(f"no .dat files found in folder: {path}")
        blobs = {f.name: f.read_bytes() for f in files}
        info, diff, chosen = _load_pair(blobs.__getitem__, list(blobs))
    elif p.is_file():
        if p.suffix.lower() != ".zip":
            raise ValueError(f"unsupported file type (expected .zip): {path}")
        try:
            with zipfile.ZipFile(p) as zf:
                info, diff, chosen = _load_pair(zf.read, zf.namelist())
        except (zipfile.BadZipFile, KeyError) as exc:
            raise ValueError(f"unreadable zip archive: {path}") from exc
    else:
        raise ValueError(f"path does not exist: {path}")

    fmt = "v3" if "colorNotes" in diff else "v2"
    notes = _normalize_notes(diff)
    element_stats = {"arcs": 0, "chains": 0, "chain_slices": 0,
                     "arc_duration_beats": 0.0, "chain_duration_beats": 0.0,
                     "invalid_elements": 0}
    if fmt == "v3":
        _, element_stats = _project_v3_elements(diff)
    events = _normalize_events(diff)

    bpm = info.get("beatsPerMinute", info.get("_beatsPerMinute"))

    njs = offset = None
    if fmt == "v2":
        njs = diff.get("_noteJumpMovementSpeed")
        offset = diff.get("_noteJumpStartBeatOffset")
    else:
        stem = Path(chosen).name
        for bm in info.get("difficultyBeatmaps", []):
            if bm.get("beatmapFilename") == stem:
                njs = bm.get("noteJumpMovementSpeed")
                offset = bm.get("noteJumpStartBeatOffset")
                break

    return {
        "notes": notes,
        "events": events,
        "njs": float(njs) if njs is not None else None,
        "njs_offset": float(offset) if offset is not None else None,
        "bpm": float(bpm) if bpm is not None else None,
        "format": fmt,
        "arcs": element_stats["arcs"],
        "chains": element_stats["chains"],
        "chain_slices": element_stats["chain_slices"],
        "arc_duration_beats": element_stats["arc_duration_beats"],
        "chain_duration_beats": element_stats["chain_duration_beats"],
        "invalid_elements": element_stats["invalid_elements"],
    }


# --------------------------------------------------------------------------
# Audio + series metrics
# --------------------------------------------------------------------------

def load_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Load audio as mono float ndarray resampled to AUDIO_SR."""
    y, sr = librosa.load(str(path), sr=AUDIO_SR, mono=True)
    return y, sr


def energy_envelope(audio: np.ndarray, sr: int, win_s: float = 2.0) -> np.ndarray:
    """Windowed RMS envelope; windows tile the full duration."""
    audio = np.asarray(audio, dtype=float)
    win = max(1, int(round(win_s * sr)))
    if len(audio) == 0:
        return np.zeros(0)
    n_win = math.ceil(len(audio) / win)
    padded = np.zeros(n_win * win)
    padded[: len(audio)] = audio
    frames = padded.reshape(n_win, win)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def density_series(
    notes: list[dict], duration_s: float, win_s: float = 2.0,
    bpm: float | None = None,
) -> np.ndarray:
    """Note count per window.

    Note time = ``b`` converted beats->seconds via ``bpm``; when ``bpm`` is
    None the beat value is treated as seconds directly.
    """
    n_win = max(1, math.ceil(duration_s / win_s)) if duration_s > 0 else 0
    out = np.zeros(n_win)
    spb = 60.0 / bpm if bpm and bpm > 0 else None
    for n in notes:
        t = float(n["b"]) * spb if spb else float(n["b"])
        if t < 0 or t >= duration_s:
            continue
        out[min(int(t / win_s), n_win - 1)] += 1
    return out


def energy_density_corr(env: np.ndarray, dens: np.ndarray) -> dict:
    """Pearson and Spearman correlation between energy and density.

    Returns None values when either series is constant or too short.
    """
    env = np.asarray(env, dtype=float)
    dens = np.asarray(dens, dtype=float)
    n = min(len(env), len(dens))
    if n < 2 or np.std(env[:n]) == 0 or np.std(dens[:n]) == 0:
        return {"pearson": None, "spearman": None}
    try:
        pr = float(stats.pearsonr(env[:n], dens[:n])[0])
        sp = float(stats.spearmanr(env[:n], dens[:n])[0])
    except Exception:
        return {"pearson": None, "spearman": None}
    return {
        "pearson": pr if np.isfinite(pr) else None,
        "spearman": sp if np.isfinite(sp) else None,
    }


def quiet_violation_rate(
    note_times, env: np.ndarray, q: float = 0.25, win_s: float = 2.0,
) -> float:
    """Share of notes landing in windows whose energy is in the bottom quartile."""
    env = np.asarray(env, dtype=float)
    times = np.asarray(list(note_times), dtype=float)
    if len(times) == 0 or len(env) == 0:
        return 0.0
    threshold = float(np.quantile(env, q))
    idx = np.clip((times // win_s).astype(int), 0, len(env) - 1)
    return float(np.mean(env[idx] <= threshold))


def nps_stats(notes: list[dict], duration_s: float, target: float | None = None) -> dict:
    """Notes-per-second plus optional relative deviation from a target NPS."""
    nps = len(notes) / duration_s if duration_s > 0 else 0.0
    err = abs(nps - target) / target if target else None
    return {"nps": nps, "target": target, "error": err, "error_rel": err}


def onset_alignment(note_times, audio: np.ndarray, sr: int) -> dict:
    """Nearest librosa onset per note: median distance and share within 50 ms."""
    times = np.sort(np.asarray(list(note_times), dtype=float))
    if len(times) == 0:
        return {"median_abs_dt": 0.0, "share_within_50ms": 0.0}
    onsets = librosa.onset.onset_detect(y=np.asarray(audio), sr=sr, units="time")
    if len(onsets) == 0:
        return {"median_abs_dt": None, "share_within_50ms": 0.0}
    targets = np.asarray(onsets, dtype=float)
    idx = np.searchsorted(targets, times)
    left = np.clip(idx - 1, 0, len(targets) - 1)
    right = np.clip(idx, 0, len(targets) - 1)
    dists = np.minimum(
        np.abs(times - targets[left]), np.abs(times - targets[right]))
    return {
        "median_abs_dt": float(np.median(dists)),
        "share_within_50ms": float(np.mean(dists <= 0.05)),
    }


def light_stats(events: list[dict], duration_s: float, win_s: float = 2.0) -> dict:
    """Lighting-event usage stats over windowed temporal coverage."""
    n_win = max(1, math.ceil(duration_s / win_s)) if duration_s > 0 else 0
    covered: set[int] = set()
    pairs: set[tuple] = set()
    chroma = 0
    for e in events:
        etype = int(e["etype"])
        pairs.add((etype, e.get("value")))
        if etype >= 1000 or etype == 4096:
            chroma += 1
        b = float(e.get("b", 0.0))
        if 0 <= b < duration_s:
            covered.add(min(int(b / win_s), n_win - 1))
    return {
        "count": len(events),
        "temporal_coverage": len(covered) / n_win if n_win else 0.0,
        "unique_pairs": len(pairs),
        "chroma_custom": chroma,
    }


def njs_stats(m: dict) -> dict:
    """Extract normalized jump-speed fields from a loaded map dict."""
    return {"njs": m.get("njs"), "offset": m.get("njs_offset")}


def vocal_alignment(note_times, audio: np.ndarray, sr: int, win_s: float = 2.0) -> dict:
    """Correlate a 300-3400 Hz bandpassed vocal envelope with note density."""
    audio = np.asarray(audio, dtype=float)
    nyq = sr / 2.0
    lo, hi = 300.0 / nyq, min(3400.0 / nyq, 0.999)
    if len(audio) < 32 or not (0.0 < lo < hi):
        return {"pearson": None}
    b, a = signal.butter(4, [lo, hi], btype="band")
    filtered = signal.filtfilt(b, a, audio)
    env = energy_envelope(filtered, sr, win_s=win_s)
    dur = len(audio) / sr if sr else 0.0
    dens = density_series([{"b": t} for t in note_times], dur, win_s=win_s)
    corr = energy_density_corr(env, dens)
    return {"pearson": corr["pearson"]}
