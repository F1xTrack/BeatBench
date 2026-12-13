"""Batch runner: compute behavioral metrics for BeatBench map artifacts.

Usage::

    uv run python analytics/run.py

Writes ``analytics/data/metrics.json`` (list of per-artifact metric dicts)
and prints a summary table. Pure orchestration — all computation lives in
``analytics/metrics.py``.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import librosa  # noqa: E402

from analytics.metrics import (  # noqa: E402
    _pick_difficulty_name,
    density_series,
    energy_density_corr,
    energy_envelope,
    light_stats,
    load_audio,
    load_map,
    njs_stats,
    nps_stats,
    onset_alignment,
    quiet_violation_rate,
    vocal_alignment,
)

DATA_DIR = REPO_ROOT / "analytics" / "data"
OUT_JSON = DATA_DIR / "metrics.json"

# Local reference-map location (operator machine only; not in the repo).
BB_ORIGINAL = Path(
    os.environ.get(
        "BEATBENCH_BB_ORIGINAL",
        "SharedMaps/CustomLevels/4649c (Bassline Business - ElvenPyatochka)",
    )
)

TARGET_NPS = 2.5

# artifact, track, kind, model, target_nps, results_json
ARTIFACTS = [
    ("results/google/gemini-3.7-flash/song/song-v2.zip", "BB", "model",
     "gemini-3.7-flash", TARGET_NPS),
    ("results/meta/muse-spark-1.2/song/song-v2.zip", "BB", "model",
     "muse-spark-1.2", TARGET_NPS),
    ("results/google/gemini-3.1-pro-preview/song/song-v2.zip", "BB", "model",
     "gemini-3.1-pro-preview", TARGET_NPS),
    ("results/google/gemini-3.7-flash/ypm/ypm-v2.zip", "YPM", "model",
     "gemini-3.7-flash", TARGET_NPS),
    ("results/meta/muse-spark-1.2/ypm/ypm-v2.zip", "YPM", "model",
     "muse-spark-1.2", TARGET_NPS),
    ("results/google/gemini-3.1-pro-preview/ypm/ypm-v2.zip", "YPM", "model",
     "gemini-3.1-pro-preview", TARGET_NPS),
    ("datasets/your-precious-moon/", "YPM", "original", None, None),
    (str(BB_ORIGINAL), "BB", "original", None, None),
    # Full-rate A/B runs (44.1 kHz audio sent to the model, --audio-fullrate);
    # appended last so the first 8 metrics.json entries stay byte-stable.
    ("results/google/gemini-3.7-flash/song44/song44-v2.zip", "BB", "model",
     "gemini-3.7-flash", TARGET_NPS),
    ("results/meta/muse-spark-1.2/song44/song44-v2.zip", "BB", "model",
     "muse-spark-1.2", TARGET_NPS),
    ("results/google/gemini-3.1-pro-preview/song44/song44-v2.zip", "BB", "model",
     "gemini-3.1-pro-preview", TARGET_NPS),
    ("results/google/gemini-3.7-flash/ypm44/ypm44-v2.zip", "YPM", "model",
     "gemini-3.7-flash", TARGET_NPS),
    ("results/meta/muse-spark-1.2/ypm44/ypm44-v2.zip", "YPM", "model",
     "muse-spark-1.2", TARGET_NPS),
    ("results/google/gemini-3.1-pro-preview/ypm44/ypm44-v2.zip", "YPM", "model",
     "gemini-3.1-pro-preview", TARGET_NPS),
]

AUDIO_FALLBACK = {
    "datasets/your-precious-moon/":
        "datasets/your-precious-moon/Portal 2 Your precious moon_longer.egg",
}


def difficulty_file(path: Path) -> str:
    """Chosen difficulty .dat name using the same preference as load_map."""
    if path.is_dir():
        names = sorted(f.name for f in path.glob("*.dat"))
    else:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
    return _pick_difficulty_name(names)


def audio_for_zip(zip_path: Path) -> Path:
    """Extract the first .egg/.ogg member of a map zip to a temp file."""
    with zipfile.ZipFile(zip_path) as zf:
        member = next(
            n for n in zf.namelist()
            if n.lower().endswith((".egg", ".ogg")))
        tmp = Path(tempfile.mkdtemp(prefix="beatbench_audio_")) / Path(member).name
        tmp.write_bytes(zf.read(member))
        return tmp


def results_scores(results_json: Path | None) -> dict:
    """Pass-through final score and playability reset_rate from results.json."""
    if results_json is None or not results_json.is_file():
        return {"reset_rate": None, "final_score": None}
    data = json.loads(results_json.read_text(encoding="utf-8"))
    reset = None
    for sub in data.get("subscores", []):
        if sub.get("name") == "playability":
            reset = sub.get("details", {}).get("reset_rate")
            break
    return {"reset_rate": reset, "final_score": data.get("final")}


def note_times_seconds(notes: list[dict], bpm: float | None) -> list[float]:
    spb = 60.0 / bpm if bpm and bpm > 0 else None
    return [float(n["b"]) * spb if spb else float(n["b"]) for n in notes]


def compute(entry: tuple) -> dict:
    rel, track, kind, model, target = entry
    path = REPO_ROOT / rel if not Path(rel).is_absolute() else Path(rel)

    m = load_map(path)
    diff_file = difficulty_file(path)

    # Audio: inside model zips; sibling .egg for original folders.
    tmp_audio = None
    if path.is_dir():
        audio_path = next(
            (p for p in sorted(path.glob("*")) if p.suffix.lower() in (".egg", ".ogg")),
            None)
        if audio_path is None:
            audio_path = REPO_ROOT / AUDIO_FALLBACK[rel]
    else:
        audio_path = tmp_audio = audio_for_zip(path)

    y, sr = load_audio(audio_path)
    duration = float(librosa.get_duration(y=y, sr=sr))
    if tmp_audio is not None:
        tmp_audio.unlink(missing_ok=True)

    env = energy_envelope(y, sr)
    dens = density_series(m["notes"], duration, bpm=m["bpm"])
    corr = energy_density_corr(env, dens)
    times_s = note_times_seconds(m["notes"], m["bpm"])

    scores = results_scores(
        path.parent / "results.json" if kind == "model" else None)

    return {
        "artifact": f"{model}/{path.stem.replace('-v2', '')}" if model
                    else f"original/{track.lower()}",
        "track": track,
        "kind": kind,
        "model": model,
        "difficulty_file": diff_file,
        "format": m["format"],
        "bpm": m["bpm"],
        "duration_s": duration,
        "n_notes": len(m["notes"]),
        "n_playable_hits": len(m["notes"]),
        "n_arcs": m.get("arcs", 0),
        "n_chains": m.get("chains", 0),
        "n_chain_slices": m.get("chain_slices", 0),
        "n_events": len(m["events"]),
        "energy_density_corr": corr,
        "quiet_violation_rate": quiet_violation_rate(times_s, env),
        "nps_stats": nps_stats(m["notes"], duration, target=target),
        "onset_alignment": onset_alignment(times_s, y, sr),
        "light_stats": light_stats(m["events"], duration),
        "njs_stats": njs_stats(m),
        "vocal_alignment": vocal_alignment(times_s, y, sr),
        **scores,
    }


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = [compute(a) for a in ARTIFACTS]
    OUT_JSON.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    hdr = (f"{'artifact':<28} {'trk':<4} {'bpm':>6} {'dur':>6} "
           f"{'nps':>5} {'corr':>6} {'quiet':>6} {'onset50':>8} "
           f"{'reset':>6} {'final':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        corr = r["energy_density_corr"]["pearson"]
        fmt = lambda v, w, p: f"{v:.{p}f}".rjust(w) if v is not None else "—".rjust(w)
        print(f"{r['artifact']:<28} {r['track']:<4} "
              f"{fmt(r['bpm'], 6, 1)} {fmt(r['duration_s'], 6, 1)} "
              f"{fmt(r['nps_stats']['nps'], 5, 2)} {fmt(corr, 6, 3)} "
              f"{fmt(r['quiet_violation_rate'], 6, 3)} "
              f"{fmt(r['onset_alignment']['share_within_50ms'], 8, 3)} "
              f"{fmt(r['reset_rate'], 6, 3)} {fmt(r['final_score'], 6, 3)}")
    print(f"\nwrote {len(rows)} entries -> {OUT_JSON.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
