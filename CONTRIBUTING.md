# Contributing

Start with `uv sync --frozen`, then `uv run pytest -q`. Core tests should
work offline after setup. Run `uv run python tools/calibrate_v8.py` for
paired scoring controls. A game installation is optional.

For a scorer change, describe one failure you can reproduce. Add a
synthetic counterexample and a control that should remain unchanged.
Report both scores, missing evidence and any trade-offs. Keep model
identity out of scoring. Version changes to the protocol or weights.

For an agent adapter, include a stub run, timeout cleanup, permission
boundaries and network tests. Never require a reviewer to share a key
or spend subscription quota to reproduce a unit test.

Before sharing results, remove paths, account identifiers, model
transcripts and unlicensed media. Follow [SECURITY.md](SECURITY.md)
for private reports. Contributions are licensed under [AGPLv3](LICENSE).
