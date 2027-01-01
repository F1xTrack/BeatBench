# Historical input modes

These settings belong to `evaluate`. For the single-request API and the
two Docker agent tracks, see [Three-track trials](trials.md).

| `--input-mode` | Signal available to the participant |
|---|---|
| `audio` | Audio through the chat endpoint. Use `--audio-fullrate` for 44.1 kHz stereo MP3. |
| `spectrogram` | A PNG overview and consecutive four-second spectrograms. |
| `hybrid` | Both audio and spectrograms. |
| `python` | A `python(code)` tool with a 44.1 kHz PCM16 WAV, preserving channels. |

Use the API backend for `audio` or `hybrid`. `codex` and `local` accept
`spectrogram` and `python`. The historical Codex adapter restricts tools;
it is a separate condition from Native CLI. The local backend expects a
compatible loopback server. A live subscription run consumes quota.

```sh
uv run beatbench evaluate song.ogg --backend codex --model MODEL --input-mode spectrogram
uv run beatbench evaluate song.ogg --backend local --model MODEL --endpoint http://127.0.0.1:8080/v1 --input-mode python
```

## Python worker

Use Linux or WSL2 (`--sandbox-distro Ubuntu-24.04` by default) with
`bubblewrap`, `timeout` and a dedicated Python environment at
`/opt/beatbench-sandbox`. Install NumPy, SciPy, librosa, soundfile,
Matplotlib and Pillow in that environment. Keep it separate from model
credentials. The runner checks versions and probes isolation at startup.
If namespaces are unavailable, fix the installation before running Python mode.

Each tool call starts a separate worker with a read-only input directory,
temporary workspace and no network. Variables and files do not survive
between calls. The default limits include 12 calls, 30 wall seconds per
call and 180 seconds overall. Increasing the model timeout does not increase
those limits. See `src/beatbench/runner/sandbox.py` for the complete limits.

## Comparison rules

Keep the audio cut (up to 240 seconds), cover, difficulty, requested NPS,
prompts, model settings and scorer fixed. Omit BPM from all inputs when
testing tempo inference. Changing cover discovery, hints, signal format
or tool access introduces a separate condition. Preserve failed attempts.
Inspect the experiment manifest and input hashes before comparing runs.
Private artifacts may include [provider summaries](reasoning-capture.md).
