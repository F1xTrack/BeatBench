import json
import os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .album import DEFAULT_MAX_CONTEXT_TOKENS
from .config import load_config
from .judges.human import SCORE_KEYS, collect_ratings
from .meta import load_meta
from .runner.pipeline import evaluate_track
from .scoring.review_io import review_source

app = typer.Typer(help="BeatBench: benchmark multimodal LLMs on BeatSaber mapping.")
console = Console()


@app.command()
def trial(
    audio: Path,
    track: str = typer.Option(..., help="one-shot-api, native-cli, opencode-variation"),
    model: str = typer.Option(...),
    client: str = typer.Option(None, help="Native CLI: codex, claude or agy"),
    cover: Path = typer.Option(None, help="Defaults to cover.png next to the OGG"),
    prompt_style: str = typer.Option("minimal", help="minimal or legacy"),
    vivify: str = typer.Option("none", help="Agent scene brief: none, lite, medium or high"),
    scene_pack: Path = typer.Option(None, help="Trusted Vivify bundle manifest for the scene"),
    public_web: bool = typer.Option(False, "--public-web", help="Allow public web downloads except BeatSaver (agents only)"),
    timeout: int = typer.Option(900),
    endpoint: str = typer.Option("https://openrouter.ai/api/v1"),
    dry_run: bool = typer.Option(False, "--dry-run"),
):
    """Create one independent attempt with Info.dat and one V3 difficulty."""
    from .runner.trials import run_trial
    try:
        path, record = run_trial(audio, track, model, client, cover, prompt_style,
                                 timeout, endpoint, os.getenv("BEATBENCH_KEY"), dry_run,
                                 vivify=vivify, scene_pack=scene_pack, public_web=public_web)
    except (ValueError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"{record['status']}: {path / 'trial.json'}")
    if record["status"] not in ("ok", "preview"):
        raise typer.Exit(1)


@app.command()
def trial_report(root: Path = typer.Argument(Path("results/trials"), exists=True, file_okay=False),
                 out: Path = typer.Option(..., "--out"),
                 html: Path | None = typer.Option(None, "--html", help="Write a standalone leaderboard")):
    """Export a summary grouped by condition, including unsuccessful attempts."""
    from .runner.trial_report import render_board, summarize
    report = summarize(root)
    if html and (html.exists() or html.resolve() == out.resolve()):
        raise typer.BadParameter("Choose a new, distinct HTML file")
    with out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    if html:
        with html.open("x", encoding="utf-8") as file:
            file.write(render_board(report))


@app.command(name="score-v8")
def score_v8(source: Path = typer.Argument(..., exists=True)):
    """Score an existing ZIP, map directory or Info.dat offline. Prints JSON."""
    from .scoring.review_io import _map_source, _load
    from .scoring.scoring_v8 import assess_package_v8
    with _map_source(source.resolve()) as (info_path, _, _root):
        pkg, _, _ = _load(info_path)
        report = assess_package_v8(pkg)
    typer.echo(json.dumps(report, indent=2, allow_nan=False))


@app.command()
def evaluate(
    audio: str,
    endpoint: str = typer.Option("https://openrouter.ai/api/v1"),
    key: str = typer.Option(None),
    model: str = typer.Option(...),
    title: str = typer.Option(None),
    author: str = typer.Option(None),
    bpm: float = typer.Option(None),
    nps: float = typer.Option(None, help="Target average notes-per-second density"),
    difficulty: list[str] = typer.Option(None, "--difficulty", "-d"),
    constrained: bool = typer.Option(False, "--constrained"),
    v2: bool = typer.Option(False, "--v2"),
    reasoning_effort: str = typer.Option(None, "--reasoning-effort",
                                         help="Extended thinking effort for models that support it (e.g. high)"),
    audio_fullrate: bool = typer.Option(False, "--audio-fullrate",
                                        help="Send audio at original quality (44.1 kHz stereo mp3) instead of 16 kHz mono"),
    input_mode: str = typer.Option("audio", help="audio, spectrogram, hybrid (audio+spectrogram), or python; common modes use fresh experiment directories"),
    backend: str = typer.Option("api", help="api, codex (subscription CLI), or local (loopback llama.cpp)"),
    sandbox_distro: str = typer.Option("Ubuntu-24.04", help="WSL distribution for the Python sandbox"),
    model_call_timeout: float = typer.Option(300, help="Seconds per model request in audio and common modes"),
    reasoning_summary: str = typer.Option("detailed", help="Codex summary: auto, concise, detailed, none; not full internal CoT"),
    album: str = typer.Option(None, "--album", help="Path to album.json whose shared context is injected into this track's prompts"),
    album_reflect: bool = typer.Option(False, "--album-reflect",
                                       help="After a successful run, auto-generate this track's album fingerprint and update album.json"),
):
    """Generate, score and package a full map for one track."""
    resolved_key = key or os.environ.get("BEATBENCH_KEY")
    if input_mode not in ("audio", "spectrogram", "hybrid", "python") or backend not in ("api", "codex", "local"):
        raise typer.BadParameter("choose --input-mode audio/spectrogram/hybrid/python and --backend api/codex/local")
    if backend in ("codex", "local") and input_mode in ("audio", "hybrid"):
        raise typer.BadParameter("Codex/local require --input-mode spectrogram or python")
    if backend == "api" and not resolved_key:
        console.print("[red]No API key: pass --key or set the BEATBENCH_KEY environment variable.[/red]")
        raise typer.Exit(code=2)
    audio_path = Path(audio)
    meta = load_meta(audio_path, {
        "title": title,
        "author": author,
        "bpm": bpm,
        "nps": nps,
        "difficulties": list(difficulty) if difficulty else None,
    })
    cfg = load_config()
    mode_options = {}
    if input_mode != "audio" or backend != "api":
        mode_options = {"input_mode": input_mode, "backend": backend, "sandbox_distro": sandbox_distro}
    if model_call_timeout != 300:
        mode_options["model_call_timeout"] = model_call_timeout
    if backend == "codex":
        mode_options["reasoning_summary"] = reasoning_summary
    album_obj = None
    if album:
        from .album import load as load_album
        album_obj = load_album(Path(album))
    out_dir = evaluate_track(audio_path, endpoint, resolved_key or "", model, meta, cfg,
                             constrained=constrained, v2=v2,
                             reasoning_effort=reasoning_effort,
                             audio_fullrate=audio_fullrate, album=album_obj,
                             album_reflect=album_reflect, **mode_options)

    data = _load_status(out_dir)
    final = data.get("experimental_score")
    table = Table(title="BeatBench evaluation")
    table.add_column("Model")
    table.add_column("Song")
    table.add_column("Status")
    table.add_column("Experimental v6.0 proxy / 100")
    table.add_row(
        str(data.get("model", model)),
        str(data.get("song", audio_path.stem)),
        str(data.get("status", "unknown")),
        f"{final:.1f}/100" if isinstance(final, (int, float)) else "-",
    )
    console.print(table)
    console.print("Experimental axis proxies require playtesting/calibration. Status 'ok' means format checks passed.")
    console.print(f"Results: {out_dir}")

    if v2:
        v2_path = out_dir / f"{audio_path.stem}-v2.zip"
        if v2_path.exists():
            console.print(f"V2 zip: {v2_path}")
        else:
            console.print("[yellow]v2 export failed; see log warnings[/yellow]")

    if data.get("status") != "ok":
        raise typer.Exit(code=1)


@app.command(name="analyze-reasoning")
def analyze_reasoning_command(source: Path, output_root: Path = typer.Option(None)):
    """Index exposed summaries, code and actions from a saved run without model calls."""
    from .runner.reasoning import analyze_reasoning
    if not (source / "raw").is_dir():
        raise typer.BadParameter("Provide a run directory containing raw/")
    analysis, path = analyze_reasoning(source, output_root)
    console.print(f"Reasoning summaries: {analysis['capture_status']}; {analysis['summary_items']} items, "
                  f"{analysis['summary_characters']} characters. Python actions: {len(analysis['observable_python_actions'])}.")
    console.print(f"Analysis: {path}")


@app.command(name="judge-human")
def judge_human(results_dir: str):
    """Collect absolute 0-100 player ratings for the primary map ZIP in a run directory."""
    answers = {}
    labels = {
        "musicality": "Musical timing, accents and note choice",
        "phrase_response": "Response to sections, changes and recurring phrases",
        "density_and_rest": "Whether notes and pauses feel intentional; no filler for NPS",
        "playability": "Pattern quality, hand comfort and readability",
        "presentation": "Lighting, colors and environment in the headset",
    }
    for key in SCORE_KEYS:
        while True:
            try:
                value = typer.prompt(f"{labels[key]} (0-100)", type=int)
            except ValueError:
                console.print("[red]Enter an integer between 0 and 100.[/red]")
                continue
            if 0 <= value <= 100:
                answers[key] = value
                break
            console.print("[red]Enter an integer between 0 and 100.[/red]")
    comment = typer.prompt("Comment", default="", show_default=False)

    out_path = collect_ratings(Path(results_dir), {**answers, "comment": comment})
    data = json.loads(out_path.read_text(encoding="utf-8"))
    console.print(f"Player-rated quality: [bold]{data['overall_score_100']:.1f}/100[/bold]")
    if data.get("source_binding_status") != "bound_to_primary_zip":
        console.print("[yellow]Rating saved, but no unique primary ZIP was found; it will not attach to a map review.[/yellow]")


@app.command(name="review-map")
def review_map(
    source: Path = typer.Argument(..., help="Existing V2/V3 ZIP, Info.dat, map or run directory"),
    output_root: Path = typer.Option(Path("results/scoring-reviews"), help="Fresh review directories; source files are read only"),
    target_nps: float = typer.Option(None, help="Optional density requirement, not a quality rating"),
    json_only: bool = typer.Option(False, help="Inspect only map JSON; no audio feature analysis"),
):
    """Review existing maps offline; no model calls or legacy result changes."""
    try:
        review, path = review_source(source, output_root, target_nps, analyze_audio=not json_only)
    except (ValueError, KeyError, OSError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    table = Table(title="Experimental v6.0 proxy / 100 + diagnostics")
    for label in ("Difficulty", "Score", "Notes", "NPS", "Return candidates L/R", "Lighting authored", "Issues"):
        table.add_column(label)
    for name, data in review["difficulty_reviews"].items():
        if not data.get("assessed"):
            table.add_row(name, "-", "-", "-", "-", "unknown", data.get("reason", "unassessed"))
            continue
        flow = data["flow"]
        nps = data.get("structure", {}).get("actual_nps")
        score = review["assessment"]["difficulty_assessments"][name].get("experimental_score")
        table.add_row(name, f"{score:.1f}" if score is not None else "unrated", str(data["note_count"]), f"{nps:.2f}" if nps is not None else "unknown",
                      f"{flow['0']['short_gap_return_candidates']}/{flow['1']['short_gap_return_candidates']}"
                      if all(v["timebase_assessed"] for v in flow.values()) else "unknown",
                      "yes" if data["lighting"]["authored_standard_lighting_present"] else "absent",
                      ", ".join(issue["code"] for issue in data["issues"]))
    console.print(table)
    player_rating = review.get("player_rating")
    if player_rating:
        console.print(f"Player-rated quality: [bold]{player_rating['overall_score_100']:.1f}/100[/bold] "
                      f"({player_rating['rating_count']} rating(s), {player_rating['calibration_status']})")
    else:
        console.print("Player-rated quality: unrated. Experimental axis values are diagnostics, not absolute quality scores.")
    console.print(f"Review: {path}")


@app.command(name="replay")
def replay_map(
    target: str,
    model: str = typer.Option(None, help="Model label for the run folder (used when preparing from an audio file)"),
    title: str = typer.Option(None),
    author: str = typer.Option(None),
    bpm: float = typer.Option(None),
    nps: float = typer.Option(None),
    difficulty: list[str] = typer.Option(None, "--difficulty", "-d"),
    v2: bool = typer.Option(False, "--v2"),
    root: str = typer.Option("results/manual", help="Root directory holding per-run input folders"),
    album: str = typer.Option(None, "--album", help="Path to album.json whose shared context is injected into run prompts"),
):
    """Manual web-UI runs: prepare an inputs folder from audio, then score pasted replies.

    Run once on an audio file to create <root>/<model>/<stem>/<UTC-id>/ with per-stage
    prompts, audio, cover and an OUTPUT.md template. Feed each stage to a model web UI,
    paste each reply into its '## stage:' block (JSON is parsed, surrounding text is kept
    as reasoning/CoT), then run this command again on that folder to score it exactly as
    if the replies came from the live API.
    """
    from .runner.pipeline import find_cover
    from .runner.replay import evaluate_folder, prepare_folder
    from .album import load as load_album

    album_obj = load_album(Path(album)) if album else None
    path = Path(target)
    cfg = load_config()
    if path.is_dir():
        out = evaluate_folder(path, cfg, v2=v2, album=album_obj)
        data = _load_status(out)
        table = Table(title="BeatBench replay (manual web reply)")
        table.add_column("Model")
        table.add_column("Song")
        table.add_column("Status")
        table.add_column("Experimental v6.0 proxy / 100")
        final = data.get("experimental_score")
        table.add_row(
            str(data.get("model", "")),
            str(data.get("song", "")),
            str(data.get("status", "unknown")),
            f"{final:.1f}/100" if isinstance(final, (int, float)) else "-",
        )
        console.print(table)
        console.print(f"Results: {out}")
        if data.get("status") != "ok":
            raise typer.Exit(code=1)
        return
    if not model:
        raise typer.BadParameter("Pass --model <name> when preparing a run from an audio file")
    if not path.is_file():
        raise typer.BadParameter(
            f"target must be an audio file (prepare) or a run directory (evaluate): {path}")
    meta = load_meta(path, {
        "title": title,
        "author": author,
        "bpm": bpm,
        "nps": nps,
        "difficulties": list(difficulty) if difficulty else None,
    })
    folder = prepare_folder(path, meta, model, Path(root), cover=find_cover(path), album=album_obj)
    console.print(f"[green]Run folder:[/green] {folder}")
    console.print("Feed each stage prompt + audio/cover to your model web UI, paste each reply")
    console.print("into its '## stage:' block in OUTPUT.md, then re-run:")
    console.print(f"[bold]beatbench replay {folder}[/bold]")


def _load_status(out_dir: Path) -> dict:
    paths = [out_dir / name for name in ("status.json", "results.json")]
    existing = [path for path in paths if path.exists()]
    if existing:
        path = max(existing, key=lambda candidate: candidate.stat().st_mtime_ns)
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@app.command()
def extend(
    map_dir: str,
    model: str = typer.Option(...),
    difficulty: list[str] = typer.Option(None, "--difficulty", "-d",
                                         help="New difficulty(s) to ADD, e.g. -d Hard. "
                                              "The existing difficulty is preserved."),
    source: str = typer.Option("ExpertPlus", "--source",
                               help="Existing difficulty to keep and use as the in-context reference"),
    endpoint: str = typer.Option("https://openrouter.ai/api/v1"),
    key: str = typer.Option(None),
    title: str = typer.Option(None),
    author: str = typer.Option(None),
    bpm: float = typer.Option(None),
    nps: float = typer.Option(None, help="Target notes-per-second for the new difficulty"),
    constrained: bool = typer.Option(False, "--constrained"),
    v2: bool = typer.Option(False, "--v2"),
    reasoning_effort: str = typer.Option(None, "--reasoning-effort"),
    input_mode: str = typer.Option("spectrogram",
                                   help="audio, spectrogram, or hybrid (audio+spectrogram)"),
    audio_fullrate: bool = typer.Option(False, "--audio-fullrate"),
    model_call_timeout: float = typer.Option(300),
):
    """Add one or more new difficulties to an existing packaged map, preserving originals.

    Point MAP_DIR at a folder containing Info.dat + source difficulty .dat + song/cover
    (e.g. a results run folder or a ready map). The model sees the existing difficulty and
    writes a brand-new difficulty at --difficulty; the result is packaged with BOTH.
    """
    from .meta import DIFFICULTY_ALIASES
    from .runner.pipeline import evaluate_extend

    resolved_key = key or os.environ.get("BEATBENCH_KEY")
    if not resolved_key:
        console.print("[red]No API key: pass --key or set the BEATBENCH_KEY environment variable.[/red]")
        raise typer.Exit(code=2)
    if input_mode not in ("audio", "spectrogram", "hybrid"):
        raise typer.BadParameter("choose --input-mode audio/spectrogram/hybrid")
    if not difficulty:
        raise typer.BadParameter("pass at least one --difficulty to add, e.g. -d Hard")
    targets = [DIFFICULTY_ALIASES.get(str(d).lower(), d) for d in difficulty]

    cfg = load_config()
    meta = load_meta(Path(map_dir), {
        "title": title, "author": author, "bpm": bpm, "nps": nps,
        "difficulties": targets,
    })

    results = []
    for target in targets:
        console.print(f"[cyan]Adding {target} to {map_dir} (preserving {source})[/cyan]")
        out = evaluate_extend(
            Path(map_dir), source, target, endpoint, resolved_key, model, meta, cfg,
            v2=v2, constrained=constrained, reasoning_effort=reasoning_effort,
            input_mode=input_mode,
            hybrid_audio=(input_mode == "hybrid"),
            model_call_timeout=model_call_timeout)
        data = _load_status(out)
        table = Table(title=f"BeatBench extend — add {target}")
        table.add_column("Model")
        table.add_column("Song")
        table.add_column("Status")
        table.add_column("Experimental v6.0 proxy / 100")
        final = data.get("experimental_score")
        table.add_row(str(data.get("model", "")), str(data.get("song", "")),
                      str(data.get("status", "unknown")),
                      f"{final:.1f}/100" if isinstance(final, (int, float)) else "-")
        console.print(table)
        console.print(f"Results: {out}")
        results.append((target, data.get("status"), out))
        if data.get("status") != "ok":
            raise typer.Exit(code=1)
    if len(results) > 1:
        console.print("[green]All added difficulties scored ok.[/green]")


@app.command(name="album-show")
def album_show(album: str = typer.Argument(..., help="Path to album.json")):
    """Print the currently assembled album context (brief + fingerprints/digest)."""
    from .album import load as load_album, shared_context, fingerprints_text

    alb = load_album(Path(album))
    console.print(f"[bold]Album:[/bold] {alb.name}" + (f" by {alb.artist}" if alb.artist else ""))
    console.print(f"[bold]Tracks fingerprinted:[/bold] {len(alb.fingerprints)}")
    console.print(f"[bold]Context budget:[/bold] {alb.max_context_tokens} tokens")
    console.print("\n[bold]--- Assembled shared context ---\n[/bold]")
    ctx = shared_context(alb)
    console.print(ctx if ctx else "(empty — run `album brief` and `album reflect`)")
    for fp in alb.fingerprints:
        console.print(f"\n[bold]· {fp.title or '(untitled)'} [/bold]")
        console.print(fp.text)


@app.command(name="album-init")
def album_init(
    name: str = typer.Option(..., help="Album name"),
    artist: str = typer.Option("", help="Artist / mapper label"),
    notes: str = typer.Option("", help="Curator seed: album concept, track list, palette hints"),
    path: str = typer.Option("album.json", "--path", help="Where to write the album.json"),
    max_tokens: int = typer.Option(DEFAULT_MAX_CONTEXT_TOKENS, "--max-tokens",
                                   help="Context budget in tokens (runaway guard only; fingerprints are not squeezed)"),
    endpoint: str = typer.Option("https://openrouter.ai/api/v1"),
    key: str = typer.Option(None),
    model: str = typer.Option(None),
    brief: bool = typer.Option(False, "--brief", help="Also generate the initial album brief via the model"),
    reasoning_effort: str = typer.Option(None, "--reasoning-effort"),
):
    """Create a new album context file (fully auto: model writes the brief when asked)."""
    from .album import new_album, save, generate_brief

    alb = new_album(name, artist=artist, notes=notes, path=Path(path), max_context_tokens=max_tokens)
    save(alb)
    console.print(f"[green]Album created:[/green] {path}")
    if brief:
        resolved_key = key or os.environ.get("BEATBENCH_KEY")
        if not (model and resolved_key):
            console.print("[yellow]Skipping brief: pass --model and --key/BEATBENCH_KEY.[/yellow]")
        else:
            generate_brief(alb, endpoint, resolved_key, model,
                           reasoning_effort=reasoning_effort)
            save(alb)
            console.print("[green]Album brief generated.[/green]")
    console.print("Then, per track in order:\n"
                  "  beatbench evaluate ... --album <path> [--album-reflect]\n"
                  "or for web flow:  beatbench replay ... --album <path>")


@app.command(name="album-brief")
def album_brief(
    album: str = typer.Argument(..., help="Path to album.json"),
    endpoint: str = typer.Option("https://openrouter.ai/api/v1"),
    key: str = typer.Option(None),
    model: str = typer.Option(...),
    reasoning_effort: str = typer.Option(None, "--reasoning-effort"),
):
    """(Re)generate the album brief from the stored notes via the model (fully auto)."""
    from .album import load, save, generate_brief

    resolved_key = key or os.environ.get("BEATBENCH_KEY")
    if not resolved_key:
        raise typer.BadParameter("No API key: pass --key or set BEATBENCH_KEY")
    alb = load(Path(album))
    generate_brief(alb, endpoint, resolved_key, model, reasoning_effort=reasoning_effort)
    save(alb)
    console.print("[green]Brief regenerated.[/green]\n" + alb.brief)


@app.command(name="album-reflect")
def album_reflect(
    album: str = typer.Argument(..., help="Path to album.json"),
    map_dir: str = typer.Option(..., "--map", help="Folder with Info.dat + *.dat + audio + cover of the finished track"),
    track: str = typer.Option(None, "--track", help="Optional track title override"),
    author: str = typer.Option("Unknown", "--author"),
    endpoint: str = typer.Option("https://openrouter.ai/api/v1"),
    key: str = typer.Option(None),
    model: str = typer.Option(...),
    reasoning_effort: str = typer.Option(None, "--reasoning-effort"),
):
    """Distill one finished track into an album fingerprint and append it (fully auto)."""
    from .album import load, save, generate_fingerprint, maybe_digest
    from .runner.pipeline import find_cover

    resolved_key = key or os.environ.get("BEATBENCH_KEY")
    if not resolved_key:
        raise typer.BadParameter("No API key: pass --key or set BEATBENCH_KEY")
    info, difficulties, audio = _load_map_folder(Path(map_dir))
    if not audio:
        raise typer.BadParameter(f"No audio found in {map_dir} (expected song.ogg/song.wav)")
    from .meta import load_meta
    meta = load_meta(audio, {"title": track, "author": author})
    alb = load(Path(album))
    cover = find_cover(audio)
    generate_fingerprint(alb, meta, info, difficulties, cover, audio,
                         endpoint, resolved_key, model,
                         reasoning_effort=reasoning_effort)
    maybe_digest(alb, endpoint, resolved_key, model,
                 reasoning_effort=reasoning_effort)
    save(alb)
    console.print(f"[green]Fingerprint for '{meta.title}' appended ({len(alb.fingerprints)} total).[/green]")


@app.command(name="album-digest")
def album_digest(
    album: str = typer.Argument(..., help="Path to album.json"),
    endpoint: str = typer.Option("https://openrouter.ai/api/v1"),
    key: str = typer.Option(None),
    model: str = typer.Option(...),
    reasoning_effort: str = typer.Option(None, "--reasoning-effort"),
):
    """Forcibly compress all fingerprints into a shorter shared digest (fully auto)."""
    from .album import load, save, generate_digest

    resolved_key = key or os.environ.get("BEATBENCH_KEY")
    if not resolved_key:
        raise typer.BadParameter("No API key: pass --key or set BEATBENCH_KEY")
    alb = load(Path(album))
    generate_digest(alb, endpoint, resolved_key, model, reasoning_effort=reasoning_effort)
    save(alb)
    console.print("[green]Digest regenerated.[/green]")


@app.command(name="album-render")
def album_render(
    album: str = typer.Argument(..., help="Path to album.json"),
    out_dir: str = typer.Option("album_web", "--out", help="Directory to write the web-ready brief + reflect prompt files under"),
    title: str = typer.Option("Track title", "--title"),
    author: str = typer.Option("Track author", "--author"),
    difficulty: list[str] = typer.Option(None, "--difficulty", "-d"),
):
    """Web flow helper: render the album brief and a per-track reflect prompt as .txt
    files to paste into a UI; replies go back via `album-ingest`."""
    from .album import load, build_brief_messages, build_fingerprint_messages, shared_context
    from .runner.replay import _prompt_text
    from .types import TrackMeta

    alb = load(Path(album))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "album-brief.prompt.txt").write_text(
        _prompt_text(build_brief_messages(alb)), encoding="utf-8")
    meta = TrackMeta(title=title, author=author,
                     difficulties=[d for d in (difficulty or ["ExpertPlus"])])
    ph_info = {"version": "2.2.0", "songName": title, "songAuthorName": author,
               "songFilename": "song.ogg", "coverImageFilename": "cover",
               "difficultyBeatmapSets": []}
    console.print(f"[green]Rendered:[/green] {out}")
    console.print("Paste album-brief.prompt.txt (with album notes) into your model, then place\n"
                  "its JSON reply into album.json `brief` field manually, or reuse the API `album brief`.")
    console.print(f"Share context already assembled ({_tokens_len(shared_context(alb))} chars): "
                  f"{'yes' if shared_context(alb).strip() else 'empty'}")


@app.command(name="album-ingest")
def album_ingest(
    album: str = typer.Argument(..., help="Path to album.json"),
    what: str = typer.Option(..., "--what", help="'brief' or 'reflect'"),
    file: str = typer.Option(..., "--file", help="Path to the pasted model reply (JSON)"),
    title: str = typer.Option(None, "--title", help="Track title for a 'reflect' reply"),
):
    """Web flow helper: parse a pasted brief/reflect JSON reply and store it in album.json."""
    from .album import load, save
    from .runner.client import extract_json

    data = extract_json(Path(file).read_text(encoding="utf-8"))
    alb = load(Path(album))
    if what == "brief":
        from .album import _render_brief
        alb.brief = _render_brief(
            data.get("pitch") or data.get("brief") or "",
            {k: v for k, v in data.items() if k not in ("pitch", "brief")})
        console.print("[green]Brief ingested.[/green]")
    elif what == "reflect":
        from .album import TrackFingerprint, _render_fingerprint, now
        name = data.get("track") or title or "track"
        alb.fingerprints.append(TrackFingerprint(title=name, text=_render_fingerprint(data), at=now()))
        console.print(f"[green]Fingerprint for '{name}' ingested.[/green]")
    else:
        raise typer.BadParameter("--what must be 'brief' or 'reflect'")
    save(alb)


def _tokens_len(text: str) -> int:
    return len(text)


@app.command(name="prepare-master")
def prepare_master(
    audio: str,
    model: str = typer.Option("manual", help="Model label for the run folder"),
    title: str = typer.Option(None),
    author: str = typer.Option(None),
    bpm: float = typer.Option(None),
    nps: float = typer.Option(3.5, help="Target average NPS"),
    difficulty: list[str] = typer.Option(None, "--difficulty", "-d"),
    album: str = typer.Option(None, "--album", help="album.json to inject as shared context"),
    root: str = typer.Option("results/manual-master", help="Root for the master run folders"),
):
    """Neon xHigh Master: write the 5-module prompt pack for one track (one AI Studio chat)."""
    from .runner.pipeline import find_cover
    from .runner.replay import prepare_master_folder
    from .album import load as load_album
    from .meta import load_meta

    album_obj = load_album(Path(album)) if album else None
    audio_path = Path(audio)
    meta = load_meta(audio_path, {"title": title, "author": author, "bpm": bpm, "nps": nps,
                                  "difficulties": list(difficulty) if difficulty else None})
    folder = prepare_master_folder(audio_path, meta, model, Path(root),
                                   cover=find_cover(audio_path), album=album_obj)
    console.print(f"[green]Master run folder:[/green] {folder}")
    console.print("Paste MODULE_SYSTEM.txt then module_1..7.txt into ONE chat (neon xhigh), with audio + cover + 4s spectrograms.")


@app.command(name="neon-pack")
def neon_pack(
    run_dir: str,
    out: str = typer.Option(None, "--out", help="Output zip path"),
):
    """Turn the module-5 (final) JSON pasted into OUTPUT.md of a master run into a working
    V3 zip (Chroma+Noodle preserved), single translit folder."""
    from .runner.replay import _json_span
    from .runner.prompts import master_final_json
    from .export.packager import sanitize_folder

    folder = Path(run_dir)
    if (folder / "OUTPUT.md").exists():
        md = (folder / "OUTPUT.md").read_text(encoding="utf-8")
        # parse '## module: N' blocks (they end the answer of that module)
        import re as _re
        blocks = dict(_re.findall(r"^## module:\s*(\d+)\s*$([\s\S]*?)(?=^##|\Z)", md, _re.M))
        # use the highest-numbered completed module that parses to a dict with info/difficulty
        chosen = None
        for key in sorted(blocks, key=int, reverse=True):
            try:
                _, obj = _json_span(blocks[key])
            except Exception:
                continue
            release = master_final_json(obj)
            if release["info"] and release["difficulty_ExpertPlus"]:
                chosen = (key, obj)
                break
        if chosen is None:
            raise typer.BadParameter("No parseable '## module: 5' (final) reply found in OUTPUT.md")
        _, obj = chosen
    else:
        raise typer.BadParameter("run_dir must contain OUTPUT.md")
    release = master_final_json(obj)
    info, dat = release["info"], release["difficulty_ExpertPlus"]
    if not info or not dat:
        raise typer.BadParameter("Module-5 JSON must contain info + difficulty_ExpertPlus")
    # complete the V3 spec so the loader accepts it
    for k, empty in (("_fxEventsCollection", {}), ("basicEventTypesWithKeywords", []),
                     ("lightRotationEventBoxGroups", []), ("lightTranslationEventBoxGroups", []),
                     ("vfxEventBoxGroups", [])):
        dat.setdefault(k, empty)
    if "version" not in dat:
        dat["version"] = "3.3.0"
    info.setdefault("coverImageFilename", "cover.jpg")
    folder_name = sanitize_folder(f"{info.get('songAuthorName') or 'Artist'} - {info.get('songName') or 'Track'}")
    song = info.get("songFilename") or "song.ogg"
    cover = info.get("coverImageFilename") or "cover.jpg"
    audio_src = folder / "song.ogg"
    if not audio_src.exists():
        audio_src = next((folder / f) for f in os.listdir(folder) if f.lower().endswith((".ogg", ".mp3", ".wav")))
    cover_src = folder / "cover.jpg"
    if not cover_src.exists():
        cover_src = next((folder / f) for f in os.listdir(folder)
                         if f.lower().endswith((".jpg", ".jpeg", ".png"))) if any(
                             f.lower().endswith((".jpg", ".jpeg", ".png")) for f in os.listdir(folder)) else None
    import zipfile
    out_path = Path(out) if out else folder / f"{folder_name}.zip"
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{folder_name}/Info.dat", json.dumps(info, ensure_ascii=False, indent=2))
        z.writestr(f"{folder_name}/ExpertPlus.dat", json.dumps(dat, ensure_ascii=False, indent=2))
        stem = Path(audio_src).stem
        if stem != "song":
            info2 = {**info, "songFilename": f"{stem}{Path(audio_src).suffix}"}
            z.writestr(f"{folder_name}/Info.dat", json.dumps(info2, ensure_ascii=False, indent=2))
        z.write(audio_src, f"{folder_name}/{Path(audio_src).name}")
        if cover_src is not None:
            z.write(cover_src, f"{folder_name}/{Path(cover_src).name}")
    console.print(f"[green]Packed:[/green] {out_path}")


def _load_map_folder(map_dir: Path) -> tuple[dict, dict, Path | None]:
    """Read Info.dat + difficulty .dat files + audio from a packaged map folder.

    Returns (info, difficulties, audio_path_or_None). Handles V2 (underscored)
    Info.dat as-is; V3 keys are passed through.
    """
    info_path = map_dir / "Info.dat"
    if not info_path.exists():
        raise typer.BadParameter(f"No Info.dat in {map_dir}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    difficulties = {}
    for dat in sorted(map_dir.glob("*.dat")):
        if dat.name == "Info.dat":
            continue
        difficulties[dat.name] = json.loads(dat.read_text(encoding="utf-8"))
    audio = None
    for name in ("song.ogg", "song.wav", info.get("songFilename"), info.get("_songFilename")):
        if name:
            candidate = map_dir / str(name)
            if candidate.exists():
                audio = candidate
                break
    return info, difficulties, audio


if __name__ == "__main__":
    app()
