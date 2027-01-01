# Experimental v8.0

`beatbench.scoring.scoring_v8.assess_package_v8(pkg, diagnostics=None, target_nps=None)`
returns two offline proxies in [0, 100]. `quality_score` stays null pending
blind player validation. The thresholds and weights are engineering hypotheses.
Names, author identity, ratings and supplied diagnostics have no influence.
`target_nps` affects the requirements report only.

The historical baseline is `scoring_v7_1.assess_package_v7`. Its `VERSION`
is `experimental-v7.1`; some historical docstrings still say v7.0. V8 reuses
its decoding, feature cache, beat clock, V2 normalization, swing grouping,
timing diagnostics, pattern comparisons, readability and caps. The response
includes both source hashes. The scales differ across versions.

## Reading a result

Check `difficulty_assessments[filename].axes[axis].evidence`, `limitations`,
`caps` and `unrated_axes` (or `reason` for invalid input).
Gameplay is the weighted geometric mean of musicality, motif development,
flow, structure and readability, with relative weights 20:18:15:13:4.
The v7.1 ceilings still apply: pervasive fast parity breaks (32) and at
least half of audible windows empty (28). The full score is
`capped_gameplay × (0.70 + 0.30 × lighting)` with lighting in [0, 1].
This bounds presentation credit and preserves gameplay distinctions on
unlit maps. Each package score is the minimum over difficulties.

Missing required evidence propagates null, including absent or truncated
audio (>600 s), unsupported legacy tempo changes or song offsets, missing
NJS, insufficient directional transitions, or too few active sections.
A measured zero on any gameplay axis makes the geometric mean zero;
inspect individual axes to distinguish failure modes. Lack of demonstrable
lighting earns zero presentation credit when audio timing is available.

## What contributes

- **Timing:** unique in-bounds hit times, 25/50 ms precision and seeded
  circular-shift comparisons from v7.1. Accent credit requires lift above
  ordinary hits. Count each nearest attack at most once. Scale by distinct
  matches per aligned hit and by `0.5 + 0.25 × sqrt(attack coverage) +
  0.25 × phrase coverage`. Phrase coverage counts audible four-second
  windows with attacks and at least one match. Lag estimates are diagnostic;
  no automatic alignment is applied. Drift and shifts reduce measured matches.
- **Flow:** evaluate parity without inferring resets from bombs. Keep bomb
  overlaps in readability. Reduce the flow proxy by up to 50% using the
  worst rolling mean over eight same-hand transitions. Each cost takes the
  larger of fast repeated parity and excess center travel after a one-cell
  stroke allowance. Simultaneous incompatible swings cost one.
- **Motifs:** require six active windows and measurable non-adjacent audio
  contrast. Average the loop-guarded v7.1 pre-gamma value with a support
  term: the stronger of permutation support and positive similar-minus-
  different bigram overlap scaled by 0.22, clipped to [0, 1]. This avoids
  multiplying two related estimates of weak evidence. Apply `gamma_motif`
  (1.2) once.
- **Structure:** average positive parts of available correlations between
  density and level, density and attack count, and absolute density changes
  and audio novelty. Flat predictors are unavailable; flat responses to
  varying predictors earn zero correlation. Level range must reach 1 dB.
  Mix 80% response and 20% audible coverage, multiply by audible hit share,
  then apply the v7.1 structure exponent. No varying predictor means null.
- **Lighting:** count in-bounds state changes for basic channels 0–4 and
  explicit V3 color-box events. Collapse writes per channel per millisecond;
  require four distinct change times. Omit custom events, metadata, rotation
  and translation boxes. Multiply chance-corrected 50 ms alignment by
  audible-window coverage and a factor comprising 45% timing credit, 15%
  positive change-rate correlation with level and 40% positive mean event
  intensity correlation with level, scaled by intensity spread. Apply the
  presentation exponent. Static repeats and identical duplicates add no credit.

## Reproduction and limits

```sh
uv run --frozen pytest tests/test_scoring_v8.py -q
uv run --frozen python tools/calibrate_v8.py
```

The script injects deterministic synthetic features into both versions.
It prints paired interventions on one 48-second design, including a fixed
100 ms shift, gradual drift, omitted half, repeated nearby hits, spatial
permutation, local parity burst, distant bombs and event spam. Tests also
exercise the decoder on a temporary impulse WAV. These checks establish
relative behavior on designed cases only. They do not measure predictive
accuracy, statistical significance, enjoyment or resistance to every attack.

Sparse maps and sustained sounds can reduce coverage. Window boundaries
approximate phrases and omit the final partial window in section measures.
Autocorrelation and small sample sizes can inflate correlations. The
projection of chains, intentional resets, custom motion and visibility
requires in-game review. The light proxy ignores environment-specific
filters and fades; synchronized alternating colors can earn timing credit.
Validate against held-out songs, styles and blind player judgments before
using differences as evidence of human preference.
