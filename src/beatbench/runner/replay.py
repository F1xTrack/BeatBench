"""Manual web-UI workflow: prepare an inputs folder per run, then replay the
model's pasted replies through the exact same generation/gate/scoring path.

The bench makes one call per stage (Info, then each difficulty). For a manual run
you paste each web reply into its ``## stage:`` block in ``OUTPUT.md``; the JSON is
auto-parsed and any surrounding text is kept as chain-of-thought reasoning, exactly
as a live provider's reasoning field would be captured.
"""
from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from ..export.packager import sanitize_folder
from ..types import TrackMeta
from .client import ChatReply, ReplayClient
from .pipeline import _evaluate_track
from . import prompts as _prompts

_STAGE_HEADER = re.compile(r"^## stage:\s*(.+?)\s*$")


def _canonical_stage(raw: str) -> str:
    """Normalize a stage header so a resumed reply under a longer header
    (`## stage: difficulty ExpertPlus - user "resume" ...`) replaces the
    interrupted one under the same canonical key."""
    raw = raw.strip()
    if raw.startswith("info"):
        return "info"
    if raw.startswith("difficulty"):
        rest = raw[len("difficulty"):].strip()
        token = rest.split(maxsplit=1)[0] if rest else ""
        return f"difficulty {token}"
    return raw


def _prompt_text(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts.extend(p["text"] for p in content if p.get("type") == "text")
        elif isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)


def _placeholder_info(meta: TrackMeta) -> dict:
    """Template-only info: the model is told it may rely on its own Info reply."""
    sets = [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": [
        {"_difficulty": d, "_beatmapFilename": f"{d}.dat"}]} for d in meta.difficulties]
    return {"version": "2.2.0", "songName": meta.title, "songAuthorName": meta.author,
            "songFilename": "song.ogg", "coverImageFilename": "cover",
            "difficultyBeatmapSets": sets}


def prepare_folder(audio: Path, meta: TrackMeta, model: str, root: Path,
                   cover: Path | None = None, album=None) -> Path:
    """Create a per-run inputs folder: run metadata, per-stage prompts, audio, cover
    and the OUTPUT.md template. Nothing is sent to a model here."""
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S.%fZ") + "-" + uuid.uuid4().hex[:8]
    folder = root / sanitize_folder(model) / audio.stem / run_id
    folder.mkdir(parents=True, exist_ok=False)

    audio_name = audio.name
    shutil.copy2(audio, folder / audio_name)
    cover_name = None
    if cover is not None:
        cover_name = cover.name
        shutil.copy2(cover, folder / cover_name)

    info_text = _prompt_text(_prompts.build_info_messages(meta, None, audio, album=album))
    (folder / "stage.info.prompt.txt").write_text(info_text, encoding="utf-8")
    placeholder = _placeholder_info(meta)
    for difficulty in meta.difficulties:
        text = _prompt_text(_prompts.build_difficulty_messages(meta, placeholder, difficulty, None, audio, album=album))
        (folder / f"stage.{difficulty}.prompt.txt").write_text(text, encoding="utf-8")

    run = {"model": model, "run_id": run_id, "title": meta.title, "author": meta.author,
           "bpm": meta.bpm, "nps": meta.nps, "difficulties": list(meta.difficulties),
           "audio_file": audio_name, "cover_file": cover_name}
    (folder / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")

    stages = ["info"] + [f"difficulty {d}" for d in meta.difficulties]
    def _stage_block(name: str) -> str:
        return f"## stage: {name}\n\n# CoT\n\n\n# Output\n```json\n\n```\n"
    template = [
        f"# BeatBench manual run — {model}",
        f"Track: {meta.title} — {meta.author}",
        "",
        "Feed each stage's prompt (stage.*.prompt.txt) together with the audio/cover in this",
        "folder into your model, ONE stage per chat.",
        "",
        "For each stage paste the reply: reasoning under '# CoT', the JSON answer under",
        "'# Output'. The JSON object is parsed automatically (the last JSON in the Output",
        "block wins) and everything around it is kept as reasoning/CoT.",
        "",
        *[_stage_block(name) for name in stages],
    ]
    (folder / "OUTPUT.md").write_text("\n".join(template), encoding="utf-8")
    return folder


def _split_stages(text: str) -> list[tuple[str, str]]:
    stages, current, buf = [], None, []
    for line in text.splitlines():
        match = _STAGE_HEADER.match(line)
        if match:
            if current is not None:
                stages.append((current, "\n".join(buf)))
            current, buf = _canonical_stage(match.group(1)), []
        else:
            buf.append(line)
    if current is not None:
        stages.append((current, "\n".join(buf)))
    return stages


def _json_span(text: str) -> tuple[str, dict]:
    """Return (reasoning_text, parsed_json_object) for one stage's pasted reply.

    Scans for the LAST well-formed JSON object (a ``{...}`` that actually parses as a
    dict), so braces inside chain-of-thought prose are ignored. The final JSON object in
    a block is the model's actual answer (it may include earlier draft/example JSON
    objects in the CoT); everything outside the chosen JSON span is kept as reasoning.
    If a fenced code block is present, only its content is scanned.
    """
    text = text.strip()
    if "```" in text:
        for chunk in text.split("```"):
            chunk = chunk.strip().removeprefix("json").strip()
            if chunk.startswith("{"):
                text = chunk
                break
    n = len(text)
    i = 0
    last = None
    while True:
        i = text.find("{", i)
        if i == -1:
            break
        depth = in_string = escaped = 0
        j = i
        while j < n:
            ch = text[j]
            if in_string:
                if escaped:
                    escaped = 0
                elif ch == "\\":
                    escaped = 1
                elif ch == '"':
                    in_string = 0
            elif ch == '"':
                in_string = 1
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth == 0 and j < n:
            candidate = text[i:j + 1]
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                # Keep the LAST dict: earlier dict-shaped objects may be CoT drafts.
                last = (i, j, obj)
                i = j + 1
                continue
            i = j + 1  # balanced span but not a dict: skip past it
        else:
            # Unbalanced '{' (no matching close before end of block) from stray
            # prose braces: do not give up — skip just this '{' and keep scanning
            # for a later self-contained JSON object (e.g. after a "# Result" line).
            i += 1
    if last is None:
        raise ValueError("no valid JSON object found in stage block")
    i, j, obj = last
    reasoning = (text[:i] + "\n" + text[j + 1:]).strip()
    return reasoning, obj


def _usage():
    return {"prompt_tokens": 0, "completion_tokens": 0, "source": "manual_web_reply"}


def evaluate_folder(folder: Path, cfg: dict, v2: bool = False,
                    model_call_timeout: float = 300, album=None) -> Path:
    """Score the replies pasted into OUTPUT.md as if they came from the live API."""
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    output = (folder / "OUTPUT.md").read_text(encoding="utf-8")
    stages = dict(_split_stages(output))

    def require(name: str) -> str:
        if name not in stages or not stages[name].strip():
            raise ValueError(f"OUTPUT.md: missing/empty stage {name!r}")
        return stages[name]

    replies = []
    reasoning, info_obj = _json_span(require("info"))
    replies.append(ChatReply(json.dumps(info_obj, ensure_ascii=False), _usage(), 0.0, reasoning=reasoning))
    for difficulty in run["difficulties"]:
        reasoning, diff_obj = _json_span(require(f"difficulty {difficulty}"))
        replies.append(ChatReply(json.dumps(diff_obj, ensure_ascii=False), _usage(), 0.0, reasoning=reasoning))

    meta = TrackMeta(title=run.get("title") or "Unknown", author=run.get("author") or "Unknown",
                     bpm=run.get("bpm"), nps=run.get("nps"), difficulties=list(run["difficulties"]))
    audio_path = folder / run["audio_file"]
    client = ReplayClient(replies, run["model"])
    return _evaluate_track(audio_path, "", "", run["model"], meta, cfg, v2=v2,
                           client=client, output_dir=folder, model_call_timeout=model_call_timeout,
                           album=album)


def prepare_master_folder(audio: Path, meta: TrackMeta, model: str, root: Path,
                          cover: Path | None = None, album=None,
                          include_spectrograms: bool = True,
                          spectrogram_seconds: float = 4.0) -> Path:
    """Neon xHigh Master: write the 7-module prompt pack for ONE track (one AI Studio chat).

    Files written into <root>/<track-stem>/: MODULE_SYSTEM.txt, module_1..7.txt,
    OUTPUT.md (7 '## module:' blocks), the audio, cover if present, 4-second spectrograms/,
    and run.json.
    """
    from . import prompts as _p
    from .representations import build_spectrograms

    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S.%fZ") + "-" + uuid.uuid4().hex[:8]
    folder = root / sanitize_folder(model) / audio.stem / run_id
    folder.mkdir(parents=True, exist_ok=False)

    audio_name = f"{audio.stem}{audio.suffix}"
    shutil.copy2(audio, folder / audio_name)
    cover_name = None
    if cover is not None:
        cover_name = cover.name
        shutil.copy2(cover, folder / cover_name)

    spectrogram_files: list[str] = []
    if include_spectrograms:
        spec_dir = folder / "spectrograms"
        _, spec_manifest = build_spectrograms(
            folder / audio_name,
            spec_dir,
            segment_seconds=spectrogram_seconds,
            max_segments=0,
        )
        spectrogram_files = [f"spectrograms/{img['file']}" for img in spec_manifest.get("images", [])]

    nps = meta.nps if meta.nps is not None else 3.5
    difficulty = (meta.difficulties or ["ExpertPlus"])[0]
    turns = _p.master_turn_texts(meta, album, audio, difficulty, nps)

    (folder / "MODULE_SYSTEM.txt").write_text(
        "# SYSTEM INSTRUCTION (paste once at the start of the chat)\n\n" + _p._MASTER_PROFILE +
        "\n\n" + _p._ENV_REF + "\n\n" + _p._CHROMA_REF + "\n\n" + _p._NOODLE_REF +
        "\n\n" + _p._CHROMA_EFFECTS_REF + "\n\n" + _p._NOODLE_EFFECTS_REF +
        "\n\n" + _p._VISUAL_WOW_REF + "\n\n" + _p._COMPAT_REF, encoding="utf-8")
    for i, text in enumerate(turns, start=1):
        (folder / f"module_{i}.txt").write_text(text, encoding="utf-8")

    total_modules = len(turns)
    run = {"model": model, "run_id": run_id, "mode": "neon-xhigh-master",
           "module_count": total_modules,
           "title": meta.title, "author": meta.author, "bpm": meta.bpm,
           "nps": meta.nps, "difficulties": list(meta.difficulties),
           "audio_file": audio_name, "cover_file": cover_name,
           "spectrogram_seconds": spectrogram_seconds if include_spectrograms else None,
           "spectrogram_files": spectrogram_files}
    (folder / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")

    def _module_block(n: int) -> str:
        return f"## module: {n}\n\n# CoT\n\n\n# Output\n```json\n\n```\n"
    blocks = "\n".join(_module_block(i) for i in range(1, total_modules + 1))
    template = (
        f"# BeatBench Neon xHigh Master — {model}\n"
        f"Track: {meta.title} — {meta.author}\n\n"
        f"Work in ONE chat with the model. First paste MODULE_SYSTEM.txt. Then, one by one, "
        f"paste module_1..{total_modules}.txt together with the audio (+ cover + 4s spectrograms on module 1). "
        "For each module paste its reply: reasoning under '# CoT', the JSON answer under "
        f"'# Output'. Only module {total_modules}'s JSON is the final playable map.\n\n" + blocks)
    (folder / "OUTPUT.md").write_text(template, encoding="utf-8")
    return folder
