# Mapping prompts

The [three-track protocol](trials.md) defaults to a short creative task
and a fixed output contract. `--prompt-style legacy` includes the shared
mapping instructions from `runner/prompts.py`. Both conditions request
one JSON object with `info` and `difficulty`. The agent prompt also names
the input paths and output file. Compare the saved `input/prompt.txt`
bytes and hashes, including optional scene instructions.

## Historical `evaluate` and `replay`

The multi-stage workflow asks first for Info metadata and then for each
difficulty. The system prompt covers the grid, timing in beats, cut
directions, independent hand motion, lighting, palette, jumps and density.
It also asks the model to vary choreography with the music and allow rests.
Model-specific instructions are excluded. Consult the saved version and
SHA-256 values when comparing archived prompt revisions.

The latest schemas and the historical prose can differ. In particular,
native V3 slider `tc` is the tail cut direction (0–8); the old prompt
incorrectly describes it as a color. Treat the long prompt as a historical
control. See the [BSMG beatmap format](https://bsmg.wiki/mapping/map-format/beatmap.html)
and [lightshow format](https://bsmg.wiki/mapping/map-format/lightshow.html).

## Comparing prompts

Use the same inputs, tool access, budgets and number of attempts.
Record malformed answers and missing assets. A change to both cover
discovery and the prompt cannot isolate the effect of wording.
Keep track-specific hints out of metadata. Declaring a palette does
not demonstrate visible lighting. Review the rendered result in-game.
