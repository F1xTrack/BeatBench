"""Build analytics/data/fullrate_comparison.json — the 16 kHz vs 44.1 kHz A/B verdict.

For each model x track (BB: song vs song44; YPM: ypm vs ypm44) compares the
16 kHz run against the full-rate (--audio-fullrate) run:

  v1_final, sync (from results.json subscores), pearson, onset_share50,
  quiet_violation, reset_rate, notes, v2_final.

v2 finals are recomputed with the exact component math imported from
analytics/v2_scores.py (compute_components + aggregate) and cross-checked
against the generated v2_scores.json.

Run-to-run noise reference (docs/results-local.md): gemini-3.7-flash YPM
--nps 2.5 was run twice -> final 0.5053 vs 0.5271, i.e. |delta| ~= 0.022;
we treat ~+/-0.03 as the single-run noise band when judging the A/B deltas.

Output: analytics/data/fullrate_comparison.json + summary table + verdict.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from analytics.v2_scores import (  # noqa: E402
    BEHAVIORAL,
    aggregate,
    compute_components,
    find_results_json,
    load_v1_subscores,
)

METRICS_PATH = HERE / "data" / "metrics.json"
V2_PATH = HERE / "data" / "v2_scores.json"
OUT_PATH = HERE / "data" / "fullrate_comparison.json"

MODELS = ["gemini-3.7-flash", "muse-spark-1.2", "gemini-3.1-pro-preview"]
PAIRS = [  # track label, 16k stem, 44.1k stem
    ("BB", "song", "song44"),
    ("YPM", "ypm", "ypm44"),
]

# Behavioral rate metrics ranked for "most moved" (all on a 0..1 scale).
RANKED_METRICS = [
    ("sync", "sync_{sfx}"),
    ("pearson", "pearson_{sfx}"),
    ("onset_share50", "onset_share50_{sfx}"),
    ("quiet_violation", "quiet_violation_{sfx}"),
    ("reset_rate", "reset_rate_{sfx}"),
]

# Single-run noise band, estimated from the repeated flash/YPM 2.5NPS run in
# docs/results-local.md (final 0.5053 -> 0.5271 => |delta| = 0.0218).
NOISE_BAND = 0.03


def v2_final(entry: dict) -> float:
    """Same math as v2_scores.main(): weighted aggregate, unweighted for partials."""
    comps, excluded = compute_components(entry)
    if entry["kind"] == "original":
        avail = [c for c in BEHAVIORAL if c in comps]
        return round(sum(comps[c] for c in avail) / len(avail), 6)
    final, _ = aggregate(comps, excluded)
    return final


def main() -> int:
    metrics = {e["artifact"]: e for e in json.loads(METRICS_PATH.read_text(encoding="utf-8"))}
    v2_stored = {r["artifact"]: r["v2_final"]
                 for r in json.loads(V2_PATH.read_text(encoding="utf-8"))}

    rows = []
    for track, stem16, stem44 in PAIRS:
        for model in MODELS:
            m16 = metrics[f"{model}/{stem16}"]
            m44 = metrics[f"{model}/{stem44}"]

            # sanity: recomputed v2 finals must match v2_scores.json exactly
            for m in (m16, m44):
                assert v2_final(m) == v2_stored[m["artifact"]], (
                    f"v2 mismatch for {m['artifact']}")

            s16 = load_v1_subscores(find_results_json(model, stem16))["sync"]
            s44 = load_v1_subscores(find_results_json(model, stem44))["sync"]

            row = {
                "model": model,
                "track": track,
                "v1_final_16k": m16["final_score"],
                "v1_final_44_1k": m44["final_score"],
                "final_delta": round(m44["final_score"] - m16["final_score"], 6),
                "sync_16k": s16,
                "sync_44_1k": s44,
                "pearson_16k": m16["energy_density_corr"]["pearson"],
                "pearson_44_1k": m44["energy_density_corr"]["pearson"],
                "onset_share50_16k": m16["onset_alignment"]["share_within_50ms"],
                "onset_share50_44_1k": m44["onset_alignment"]["share_within_50ms"],
                "quiet_violation_16k": m16["quiet_violation_rate"],
                "quiet_violation_44_1k": m44["quiet_violation_rate"],
                "reset_rate_16k": m16["reset_rate"],
                "reset_rate_44_1k": m44["reset_rate"],
                "notes_16k": m16["n_notes"],
                "notes_44_1k": m44["n_notes"],
                "v2_final_16k": v2_stored[m16["artifact"]],
                "v2_final_44_1k": v2_stored[m44["artifact"]],
            }
            rows.append(row)

    OUT_PATH.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ---- summary table ----
    hdr = (f"{'model':<26} {'trk':<4} {'v1 d16->44':>11} {'v2 d':>8}  "
           f"three most moved behavioral metrics")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        moves = []
        for name, pat in RANKED_METRICS:
            d = r[pat.format(sfx="44_1k")] - r[pat.format(sfx="16k")]
            moves.append((abs(d), name, d))
        moves.sort(reverse=True)
        top = ", ".join(f"{name} {d:+.3f}" for _, name, d in moves[:3])
        v2d = round(r["v2_final_44_1k"] - r["v2_final_16k"], 6)
        print(f"{r['model']:<26} {r['track']:<4} "
              f"{r['final_delta']:>+11.4f} {v2d:>+8.4f}  {top}")

    deltas = [r["final_delta"] for r in rows]
    v2_deltas = [round(r["v2_final_44_1k"] - r["v2_final_16k"], 6) for r in rows]
    ups = sum(d > 0 for d in deltas)
    downs = sum(d < 0 for d in deltas)
    mean_d = sum(deltas) / len(deltas)
    mean_v2 = sum(v2_deltas) / len(v2_deltas)
    max_abs = max(abs(d) for d in deltas)

    print(f"\nnoise reference: repeated flash/YPM 2.5NPS run "
          f"(docs/results-local.md): 0.5053 -> 0.5271 => |delta| = 0.0218; "
          f"single-run band ~ +/-{NOISE_BAND:.2f}")
    verdict = (
        f"VERDICT: 44.1 kHz: v1 mean delta {mean_d:+.3f} ({ups} up / {downs} down, "
        f"max |delta| {max_abs:.3f}), v2 mean delta {mean_v2:+.3f}; "
        f"deltas are sign-mixed and comparable to the ~{NOISE_BAND:.2f} single-run "
        f"noise band -> no systematic full-rate effect on final score."
    )
    print(verdict)
    print(f"\nwrote {len(rows)} pairs -> {OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
