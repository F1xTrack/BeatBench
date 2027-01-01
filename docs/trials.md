# Three-track trials

`trial` asks for one original map. `evaluate` remains available for earlier
multi-stage experiments. In particular, its restricted Codex transport
is a different condition from Native CLI.

## Inputs and privacy

Use an OGG up to 240 seconds, a sibling `cover.png` (or `--cover`), and
optionally a matching sidecar such as `song.yaml` for `song.ogg`:

```yaml
title: Example
author: Example artist
difficulties: [ExpertPlus]
bpm: 120
nps: 3
```

Omit BPM to let the participant infer it. Omit NPS for free density.
Do not include answer hints in filenames or metadata. Trial prompts
ignore sidecar notes. Preserve each exact input for reproduction.
At least six active four-second windows with directional notes and some
musical contrast are needed for motif analysis.

`--dry-run` stages local files only. Live clients may send the track,
artwork and prompt to a provider. Use rights-cleared material and a
dedicated account authorized for the chosen client. Check the provider's
terms and quotas; availability through one client does not grant access
through another. No subscription credential is converted to an API key.

## Generation

All participants return one JSON object with `info` and `difficulty`.
The prompt gives the Info 2.2.0 field convention, fixed audio/cover names
and difficulty filename. The participant chooses the environment and
jump parameters, writes V3.3.0 notes, lights and other map elements.
No repair requests are sent after submission. Both agent tracks can
iterate before submitting their final file.
The host serializes the Info fields with the leading underscores required
by the game, preserves difficulty-level `_customData` and leaves the V3
map contents intact. Keep the original answer for comparison.

| Track | How to select it | Input |
|---|---|---|
| One-shot API | `--track one-shot-api --model MODEL` | 44.1 kHz stereo MP3 and PNG in one chat request |
| Native CLI | `--track native-cli --client codex` (or `claude`, `agy`) `--model MODEL` | OGG, PNG and `prompt.txt` |
| OpenCode Variation | `--track opencode-variation --model PROVIDER/MODEL` | Same files as Native CLI |

One-shot requires `BEATBENCH_KEY` and an endpoint that accepts `input_audio`
and `image_url` in the same message. The default base URL is OpenRouter.
Set `--endpoint` to override it. The client sends a single POST without
tools, redirects or retries. Provider-internal routing is outside its control.
`--timeout` is a socket timeout for HTTP and a run budget for agents.
Do not compare the three tracks as if they gave the same tools to the model.
See [Docker setup](sandbox.md) for agent isolation and sign-in.
Both agent tracks accept `--public-web` to download from public HTTP(S)
hosts beyond the default package and provider list. Both policies block
direct BeatSaver domain requests. Account data is readable to agent tools.

## Agent briefs

| `--vivify` | Instruction | What a player checks |
|---|---|---|
| `none` (No Vivify) | No Vivify instruction | Record spontaneous use separately. |
| `lite` (Lite Vivify) | Add a couple of thematic accents. | Is the original venue intact? Do accents fit the music? |
| `medium` (Medium Vivify) | Replace the stage while retaining the familiar Beat Saber lane and scale. | Does the new stage load? Is the lane easy to follow? |
| `high` (High Vivify) | Build a world with depth, landmarks and musical transitions between places. | Do locations feel distinct and coherent? Are notes visible throughout? |

These are requests, never bonus points. Compare matched modes and asset
sets. `scene.status` distinguishes missing evidence, unsolicited use and
submissions awaiting playtest. Detection covers declared requirements,
render settings and prefab references. A settings event alone cannot
prove that scenery was replaced. Check the actual map in a compatible
game installation. Record a clip, game and mod versions, legibility
and any missing effects before claiming that a scene works.

The default needs no Unity installation. `--scene-pack` optionally accepts
a trusted `vivify-bundle-manifest.json` from [BeatForge](https://github.com/F1xTrack/BeatForge).
The host verifies the Windows2021 bundle against the manifest SHA-256,
supplies names and prefab paths to the agent, resolves submitted references
and includes the matching bundle with its declared Unity CRC. Trust the
builder separately: hashing does not validate Unity content. Without a
pack, use bundle-free effects. The host never imports agent-supplied scripts.

Optional original props: in an environment with the BeatForge Unity bridge,
run `python tools/scene_kit.py results/kit --unity PATH_TO_EDITOR --template PATH_TO_PINNED_TEMPLATE`.
This needs a licensed Unity 2021.3.16f1 editor and the template revision
expected by that bridge. Use a fresh directory. On success, the manifest
is under `results/kit/build/`. Labels derive from the source OBJ filenames.

## Reproducible comparisons

1. Freeze song, cover, metadata, model ID, client version, time budget,
   tool permissions, pack and scorer before the first run. Log the actual
   provider and model version independently when routing can change them.
2. Compare `--prompt-style minimal` against `--prompt-style legacy` in
   separate fresh runs. Legacy reuses the longer mapping instructions
   within the same two-key submission contract. Alternate order, keep all
   attempts and review anonymized maps before revealing author or score.
3. Use `uv run beatbench trial-report results/trials --out summary.json --html index.html`
   to write a new summary and standalone leaderboard. It excludes previews,
   groups matching conditions including network policy and Docker image IDs,
   counts errors and unrated submissions and reports the median of rated
   attempts only. Inspect the denominator and scene status before ranking.
   Never merge different input hashes, prompt styles, modes or scoring versions.
4. Inspect the private run directory (`trial.json`, input, output,
   `assessment.json` and `map.zip` where available). Do not publish the
   directory. Review model labels and aggregate metadata before sharing.
   Setup failures before image inspection appear separately with unknown
   image IDs. The page displays the stored medians without rescoring.

`ok` means a score was produced. `unrated` means evidence was insufficient.
`invalid` includes missing or malformed answers; `failed` covers generation
and scorer errors. An interrupted attempt may remain `running`. Machine
scores measure [specific proxies](scoring-v8.md). Keep human ratings and
scene verification separate.
