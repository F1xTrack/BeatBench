# Three tracks implementation plan

**Goal:** Compare complete Standard map authoring under three declared conditions.

**Architecture:** Keep `evaluate` and `replay` as historical workflows. Isolate
new attempts in `results/trials`, share validation, and score on the host.

**Stack:** Python 3.12+, Docker, the existing schema gate and offline DSP.

## Decisions

- One JSON object (`info`, `difficulty`), one Standard difficulty. The model
  chooses its own environment and jump settings. A fixed Info file would
  remove part of the task.
- One-shot API has one HTTP request. Native CLI and OpenCode Variation have
  the same sandbox, time limit and permissions. Autonomy is a property of
  both agent tracks. Keep their results separate.
- Minimal brief by default. Keep the longer instructions as a paired control.
  Never pool prompt variants, scoring versions or input conditions.
- Agent scene briefs: No Vivify omits instructions, Lite adds accents,
  Medium replaces the venue, High asks for a world. Separate task level
  from visible results. Unity is optional for building shared scenery.
- Keep original runs and website data intact during validation. No public
  uploads of raw conversations, credentials or third-party assets.

## Implementation and verification

1. Add `tests/test_trials.py`; verify missing commands and handling of bad
   replies, path traversal, mismatched clients and network failures.
2. Implement `src/beatbench/runner/trials.py` and wire `trial` into
   `src/beatbench/cli.py`. Check one POST with a loopback server and check
   that a failed attempt still produces a manifest.
3. Test `src/beatbench/runner/agent_docker.py` and `sandbox/` against local
   stubs, including network policy and timeout cleanup. Record any gaps.
4. Test `src/beatbench/scoring/scoring_v8.py` against synthetic degradations
   and compare with archived v7.1 results. Do not select weights by model.
5. Run `uv run --frozen pytest -q`, inspect output files, verify the CLI
   and package, and document release gates before starting live trials.
