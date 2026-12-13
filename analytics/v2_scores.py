"""Recompute "scoring v2" final scores for artifacts in analytics/data/metrics.json.

Formulas and weights follow analytics/scoring-v2-proposal.md exactly:

  weights (sum = 1.00):
    playability .16 / sync .25 / density .05 / coverage .09 /
    energy_following .13 / quiet_discipline .09 / nps_accuracy .08 /
    light_quality .10 / spawn_sanity .05

Components:
  energy_following  = clip((pearson - baseline) / (1 - baseline), 0, 1)
                      Baseline is the empirical shuffle baseline (~0..0.05) from
                      the proposal; it is not computable from metrics.json (no
                      audio here), so we take the simplest reading baseline = 0
                      -> max(0, pearson).  [noted in output]
  quiet_discipline  = 1 - quiet_violation_rate
  nps_accuracy      = 1 - min(|nps - target| / target, 1); null target ->
                      component excluded, weight redistributed proportionally.
  light_quality     = 0.5*temporal_coverage + 0.3*min(unique_pairs/20, 1)
                      + 0.2*chroma_usage   (+ optional reference bonus = 0,
                      no reference available). chroma_usage = chroma_custom.
  spawn_sanity      = per proposal §2.5 from njs/hjd; njs is null in ALL 8
                      artifacts -> per proposal §5.3 risk note the metric must
                      return a neutral skip (excluded from aggregation), not 0.
                      [noted in output]
  playability/sync/density/coverage subscores come from the sibling
  results/<vendor>/<model>/<stem>/results.json ("subscores" array).

Original artifacts have no results.json -> partial=true; only behavioral
components are computed and v2_final is their UNWEIGHTED composite.

Output: analytics/data/v2_scores.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
METRICS_PATH = HERE / "data" / "metrics.json"
OUT_PATH = HERE / "data" / "v2_scores.json"

# Weights from scoring-v2-proposal.md §3.1 (verified sum = 1.00).
WEIGHTS: dict[str, float] = {
    "playability": 0.16,
    "sync": 0.25,
    "density": 0.05,
    "coverage": 0.09,
    "energy_following": 0.13,
    "quiet_discipline": 0.09,
    "nps_accuracy": 0.08,
    "light_quality": 0.10,
    "spawn_sanity": 0.05,
}

NOTES = [
    "energy_following: proposal baseline (shuffle mean ~0..0.05) not computable "
    "from metrics.json (no audio) -> simplest reading baseline=0, i.e. "
    "max(0, pearson).",
    "light_quality: reference bonus omitted (no reference available); "
    "chroma_usage taken as light_stats.chroma_custom (=0 for all artifacts).",
    "spawn_sanity: njs_stats.njs is null in all 8 artifacts; per proposal §5.3 "
    "the metric returns a neutral skip (excluded from aggregation with weight "
    "redistribution), not 0.",
    "Originals are partial (no results.json): only behavioral components "
    "(energy_following, quiet_discipline, light_quality, spawn_sanity) are "
    "computed; v2_final is their unweighted composite.",
]

BEHAVIORAL = ("energy_following", "quiet_discipline", "light_quality", "spawn_sanity")


def find_results_json(model: str, stem: str) -> Path | None:
    """Locate results/<vendor>/<model>/<stem>/results.json."""
    for candidate in sorted((ROOT / "results").glob(f"*/*/{stem}/results.json")):
        if candidate.parent.parent.name == model:
            return candidate
    return None


def load_v1_subscores(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {s["name"]: float(s["score"]) for s in data.get("subscores", [])}


def compute_components(entry: dict) -> tuple[dict[str, float], list[str]]:
    """Return (components, excluded_component_names)."""
    comps: dict[str, float] = {}
    excluded: list[str] = []

    # --- behavioral components (available for every artifact) ---
    pearson = entry["energy_density_corr"]["pearson"]
    comps["energy_following"] = max(0.0, min(1.0, pearson))  # baseline = 0

    comps["quiet_discipline"] = 1.0 - entry["quiet_violation_rate"]

    nps = entry["nps_stats"]
    if nps["target"]:
        rel_err = abs(nps["nps"] - nps["target"]) / nps["target"]
        comps["nps_accuracy"] = 1.0 - min(rel_err, 1.0)
    else:
        excluded.append("nps_accuracy")

    ls = entry["light_stats"]
    pair_diversity = min(ls["unique_pairs"] / 20.0, 1.0)
    comps["light_quality"] = (
        0.5 * ls["temporal_coverage"] + 0.3 * pair_diversity + 0.2 * ls["chroma_custom"]
    )

    if entry["njs_stats"]["njs"] is not None:
        # Proposal §2.5 formula (kept for completeness; unreachable today).
        njs = entry["njs_stats"]["njs"]
        score = 1.0
        if not (10.0 <= njs <= 22.0):
            score -= 0.5
        comps["spawn_sanity"] = max(score, 0.0)
    else:
        excluded.append("spawn_sanity")  # neutral skip per proposal §5.3

    # --- v1 subscores for model artifacts only ---
    if entry["kind"] == "model":
        stem = entry["artifact"].split("/", 1)[1]
        rj = find_results_json(entry["model"], stem)
        if rj is None:
            raise FileNotFoundError(
                f"results.json not found for {entry['artifact']} "
                f"(model={entry['model']}, stem={stem})"
            )
        v1 = load_v1_subscores(rj)
        for name in ("playability", "sync", "density", "coverage"):
            comps[name] = v1[name]

    return comps, excluded


def aggregate(comps: dict[str, float], excluded: list[str]) -> tuple[float | None, dict[str, float]]:
    """Weighted aggregate with proportional weight redistribution.

    For a full (non-partial) artifact set this is the proposal's weighted sum;
    when components are excluded their weight is redistributed proportionally
    over the included ones (as _weighted_final does in v1).
    """
    included = [c for c in comps if c not in excluded]
    w_total = sum(WEIGHTS[c] for c in included)
    weights_used = {c: WEIGHTS[c] / w_total for c in included}
    final = sum(weights_used[c] * comps[c] for c in included)
    return round(final, 6), {c: round(w, 6) for c, w in weights_used.items()}


def main() -> int:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "base weights must sum to 1.00"

    out_rows = []
    for entry in metrics:
        comps, excluded = compute_components(entry)
        partial = entry["kind"] == "original"
        if partial:
            avail = [c for c in BEHAVIORAL if c in comps]
            v2_final = round(sum(comps[c] for c in avail) / len(avail), 6)
            weights_used: dict[str, float] = {}  # unweighted composite
        else:
            v2_final, weights_used = aggregate(comps, excluded)

        out_rows.append(
            {
                "artifact": entry["artifact"],
                "track": entry["track"],
                "kind": entry["kind"],
                "model": entry["model"],
                "v1_final": entry["final_score"],  # null for originals
                "v2_final": v2_final,
                "components": {k: round(v, 6) for k, v in sorted(comps.items())},
                "weights_used": weights_used,
                "partial": partial,
                "excluded_components": excluded,
            }
        )

    OUT_PATH.write_text(json.dumps(out_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ---- report ----
    print(f"Weights (proposal §3.1): sum = {sum(WEIGHTS.values()):.2f}")
    print()
    hdr = f"{'artifact':<28} {'v1':>7} {'v2':>7} {'part':>4}  top components"
    print(hdr)
    print("-" * len(hdr))
    for r in out_rows:
        v1 = f"{r['v1_final']:.4f}" if r["v1_final"] is not None else "  n/a "
        v2 = f"{r['v2_final']:.4f}" if r["v2_final"] is not None else "  n/a "
        top = ", ".join(
            f"{k}={v:.3f}" for k, v in sorted(r["components"].items(), key=lambda kv: -kv[1])[:3]
        )
        print(f"{r['artifact']:<28} {v1:>7} {v2:>7} {'yes' if r['partial'] else 'no':>4}  {top}")

    models = [r for r in out_rows if r["kind"] == "model"]
    models.sort(key=lambda r: -(r["v2_final"] or 0))
    print("\nTop-3 by v2_final (models):")
    for r in models[:3]:
        print(f"  {r['artifact']}: {r['v2_final']:.4f}")

    print(f"\nWrote {OUT_PATH.relative_to(ROOT)} ({len(out_rows)} entries)")
    print("Notes:")
    for n in NOTES:
        print(f"  - {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
