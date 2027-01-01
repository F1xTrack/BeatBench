# Provider summaries in historical experiments

The historical `evaluate` adapters can save provider-supplied summaries
and observable tool calls. The `trial` leaderboard does not use this data.
Keep all transcripts, thread IDs, usage details and tool output private.

Codex requests a summary using `--reasoning-summary` (default `detailed`).
The provider may return brief or empty summaries even when token counters
indicate reasoning. See [OpenAI reasoning summaries](https://developers.openai.com/api/docs/guides/reasoning).
The harness does not reconstruct missing content.

CLI evidence can include stdout JSONL, stderr and `.reasoning.json` records
with settings, availability, source hash and summary item IDs. Completed
revisions of the same item are deduplicated. Timeouts may leave partial
evidence. File-byte and normalized stdout hashes can differ on Windows.
The API adapter can preserve exposed fields, usage and provider metadata
in `raw/call_N.json`. Availability varies across endpoints.

```sh
uv run beatbench analyze-reasoning RUN_DIRECTORY
```

This offline command writes a fresh analysis. It records available
summaries, topic mentions, observable Python actions, errors and map
diagnostics. Topic counts cannot measure understanding. Analysis does
not affect scores or future prompts.

Record transport version, effort, input hashes, timeout and any reported
cache usage when comparing models. Provider-side cache hits depend on the
exact prefix and routing. Missing counters should stay unknown.
