# BeatBench

**Can a model turn a song into a playable Beat Saber map?** BeatBench
asks for a complete map, checks the submitted files and measures how
the notes, movement and lighting follow the recording. You can also score
your own map offline, without a model account or a headset.

[Русский](README.ru.md) · [Trial protocol](docs/trials.md) · [Scoring](docs/scoring-v8.md) · [Contributing](CONTRIBUTING.md)

## Try it offline

Clone this repository and install Python 3.12+, [uv](https://docs.astral.sh/uv/)
and `ffmpeg`. From the checkout:

```sh
uv sync --frozen
uv run python tools/calibrate_v8.py
uv run beatbench score-v8 path/to/map.zip
```

The first command after installation runs a controlled experiment with
synthetic audio features. For example, it adds hundreds of empty animation
events to a dark map while keeping every note in place:

| Synthetic control | v7.1 full | v8 full |
|---|---:|---:|
| Responsive reference | 65.72 | 87.27 |
| Same map, lighting removed | 16.42 | 61.09 |
| Dark map + empty animation events | 76.23 | 61.09 |
| Reference with notes shifted 100 ms | 34.84 | 0.00 |

Compare rows **within** a column. The formulas differ. In v8 the extra
events earn no credit. The shifted map scores zero because its timing
axis is zero and gameplay uses a geometric mean. These controls test
specific failure modes; they say nothing about player preference.

## Three ways to attempt the same task

| Track | Participant | What the harness accepts |
|---|---|---|
| One-shot API | Audio and image capable chat endpoint | One JSON reply in one request |
| Native CLI | Codex, Claude Code or Antigravity | One `answer.json` from an isolated workspace |
| OpenCode Variation | OpenCode with the chosen provider/model | The same workspace, task and limits |

Every answer contains **Info.dat metadata and one V3 difficulty**.
Agents can analyze the audio and iterate inside their sandbox. Both
agent tracks offer No, Lite, Medium and High Vivify scene briefs.
Use `--public-web` for broader downloads within the sandbox. Both web
policies block direct requests to BeatSaver domains. Results are grouped
by track, brief, assets, network policy and scoring version.

Place `song.ogg` and `cover.png` side by side. Preview a task without
starting Docker, calling a model or spending credits:

```sh
uv run beatbench trial song.ogg --track native-cli --client codex --model MODEL --vivify high --dry-run
uv run beatbench trial song.ogg --track opencode-variation --model PROVIDER/MODEL --vivify high --dry-run
uv run beatbench trial song.ogg --track one-shot-api --model MODEL --dry-run
```

Inspect `input/prompt.txt` and `trial.json` in the printed run directory.
Read the [sandbox setup](docs/sandbox.md) and [protocol](docs/trials.md)
before running a live client. The
[historical leaderboard](https://beatbench.asevot.com/) uses older
scoring and mixed conditions. It is separate from this experiment.

Generate a standalone leaderboard from a reviewed set of trial directories:

```sh
uv run beatbench trial-report results/trials --out summary.json --html index.html
```

## Interpreting results

`score-v8` accepts a Standard map ZIP, directory or `Info.dat`.
Inspect `difficulty_assessments` for axis evidence and limitations.
`null` means insufficient evidence. A valid submission may still be
uncomfortable to play. Lighting events cannot establish whether a
Vivify scene rendered correctly. Verify in-game before publishing claims.

For earlier studies, `evaluate` and `replay` retain their multi-stage
[input modes](docs/input-modes.md) and [v6 scoring](docs/scoring-v6.md).
`judge-human` records a separate player review. Run `uv run beatbench --help`
for available commands.

## Development

```sh
uv run --frozen pytest -q
```

Use only audio, artwork and scene assets you have rights to use.
Keep credentials and private run artifacts out of issues and commits.
See [Security](SECURITY.md), [AGPL-3.0](LICENSE) and [Notice](NOTICE).
