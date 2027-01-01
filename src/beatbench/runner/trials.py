"""Single-attempt protocol. Only the host validates, scores and packages submissions."""
from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import soundfile as sf

from ..config import MAX_AUDIO_SECONDS
from ..export.packager import BASE_GAME_ENVIRONMENTS, build_zip
from ..meta import DIFFICULTY_ALIASES, load_meta
from ..scoring.schema_check import check_schema
from ..types import GeneratedPackage, TrackMeta
from .prompts import _SYSTEM_PROMPT, _audio_part, _cover_part, difficulty_rank
from .representations import sha256
from .vivify import BRIEFS, instructions, load_pack, scene_evidence

CLIENTS = {
    "one-shot-api": ("api",),
    "native-cli": ("codex", "claude", "agy"),
    "opencode-variation": ("opencode",),
}
MAX_ANSWER = 8 * 1024**2


def brief(meta: TrackMeta, style: str) -> str:
    difficulty, = meta.difficulties
    fields = {"songName": meta.title, "songAuthorName": meta.author,
              "songFilename": "song.ogg", "coverImageFilename": "cover.png",
              "version": "2.2.0", "beatsPerMinute": meta.bpm or "<infer>",
              "environmentName": "<choose a base-game environment>",
              "difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard",
                  "_difficultyBeatmaps": [{"_difficulty": difficulty,
                      "_difficultyRank": difficulty_rank(difficulty),
                      "_beatmapFilename": f"{difficulty}.dat",
                      "_noteJumpMovementSpeed": "<number>",
                      "_noteJumpStartBeatOffset": "<number>"}]}]}
    goal = "Make an enjoyable, playable Beat Saber map with lighting for the full song."
    if style == "legacy":
        goal = _SYSTEM_PROMPT
    if meta.nps:
        goal += f" Target {meta.nps} notes/sec on average."
    return (
        f"{goal}\nCreate an original map. Do not look up or reuse existing maps.\n"
        'Return one JSON object with exactly two keys: "info" and "difficulty". '
        'Use this Info.dat convention, replacing placeholders with actual values:\n'
        f"{json.dumps(fields, ensure_ascii=False)}\n"
        '"difficulty" is the entire V3 object (version 3.3.0, colorNotes, '
        'basicBeatmapEvents and any other map elements). Use beats. No Markdown.'
    )


def _unique_pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate key in submitted JSON")
        obj[key] = value
    return obj


def parse_answer(raw: str, meta: TrackMeta, inputs: Path) -> GeneratedPackage:
    obj = json.loads(raw, object_pairs_hook=_unique_pairs)
    if not isinstance(obj, dict) or set(obj) != {"info", "difficulty"}:
        raise ValueError("Expected info and difficulty")
    json.dumps(obj, allow_nan=False)
    info, dat = obj["info"], obj["difficulty"]
    difficulty, = meta.difficulties
    name = difficulty + ".dat"
    pkg = GeneratedPackage(info, {name: dat}, inputs / "song.ogg", inputs / "cover.png")
    passed, errors = check_schema(pkg)
    if not passed:
        raise ValueError(errors[0][:300])
    if any(k.startswith("_") and k != "_customData" for k in info) or "customData" in info:
        raise ValueError("Use trial Info keys; only _customData takes a top-level underscore")
    if "_assetBundle" in info.get("_customData", {}):
        raise ValueError("Only the host can supply a bundle CRC")
    group, = info["difficultyBeatmapSets"]
    profile, = group["_difficultyBeatmaps"]
    if (group["_beatmapCharacteristicName"] != "Standard"
            or profile["_difficulty"] != difficulty
            or profile.get("_difficultyRank") != difficulty_rank(difficulty)
            or profile["_beatmapFilename"] != name
            or not 0 < profile.get("_noteJumpMovementSpeed", 0) <= 100
            or info["version"] != "2.2.0" or dat["version"] != "3.3.0"
            or info["songFilename"] != "song.ogg" or info["coverImageFilename"] != "cover.png"
            or info["songName"] != meta.title or info["songAuthorName"] != meta.author
            or info.get("environmentName") not in BASE_GAME_ENVIRONMENTS
            or not 1 <= info["beatsPerMinute"] <= 1000
            or (meta.bpm and info["beatsPerMinute"] != meta.bpm)):
        raise ValueError("Info or difficulty does not match the trial contract")
    if not dat["colorNotes"] or len(dat["colorNotes"]) > 12000:
        raise ValueError("Expected 1–12000 notes")
    if sum(c["sc"] for c in dat.get("burstSliders", [])) > 24000:
        raise ValueError("Chain slice limit exceeded")
    for event in dat.get("bpmEvents", []):
        if not 1 <= event["m"] <= 1000:
            raise ValueError("Unsupported tempo")
    return pkg


def _endpoint(url: str):
    target = urlsplit(url)
    local = target.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not target.hostname or target.username is not None or target.query or target.fragment
            or (target.scheme != "https" and not (target.scheme == "http" and local))):
        raise ValueError("Expected an HTTPS base URL or HTTP loopback endpoint")
    return target


def single_post(url: str, key: str, model: str, inputs: Path, prompt: str, timeout: int) -> str:
    """Exactly one POST, including on provider error, disconnect or redirect."""
    target = _endpoint(url)
    content = [{"type": "text", "text": prompt}, _audio_part(inputs / "song.ogg", fullrate=True),
               _cover_part(inputs / "cover.png")]
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}]})
    connection = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
    conn = connection(target.hostname, target.port, timeout=timeout)
    try:
        conn.request("POST", target.path.rstrip("/") + "/chat/completions", body,
                     {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        payload = response.read(2 * MAX_ANSWER + 1)
        if len(payload) > 2 * MAX_ANSWER:
            raise ValueError("Provider response too large")
        return json.loads(payload)["choices"][0]["message"]["content"]
    finally:
        conn.close()


def score(pkg, nps):
    from ..scoring.scoring_v8 import assess_package_v8
    return assess_package_v8(pkg, target_nps=nps)


def _write(path: Path, data: dict):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _prepare(audio: Path, cover: Path, style: str) -> TrackMeta:
    meta = load_meta(audio, {})
    if style not in ("minimal", "legacy"):
        raise ValueError("Choose minimal or legacy")
    if len(meta.difficulties) != 1 or meta.difficulties[0] not in DIFFICULTY_ALIASES.values():
        raise ValueError("Provide one Standard difficulty")
    for value in (meta.nps, meta.bpm):
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError("Invalid NPS or BPM")
    if not audio.is_file() or not cover.is_file():
        raise ValueError("Provide the audio file and a PNG cover")
    with cover.open("rb") as stream:
        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("Expected a PNG cover")
    with sf.SoundFile(audio) as stream:
        if stream.format != "OGG" or not 0 < stream.frames / stream.samplerate <= MAX_AUDIO_SECONDS:
            raise ValueError(f"Use an OGG up to {MAX_AUDIO_SECONDS} seconds")
    return meta


def run_trial(audio: Path, track: str, model: str, client: str | None, cover: Path | None,
              style: str, timeout: int, endpoint: str, key: str | None, dry_run: bool,
              vivify: str = "none", scene_pack: Path | None = None,
              public_web: bool = False) -> tuple[Path, dict]:
    choices = CLIENTS.get(track, ())
    if client is None and len(choices) == 1:
        client = choices[0]
    if client not in choices:
        raise ValueError(f"Expected client in {choices}" if choices else f"Choose a track: {list(CLIENTS)}")
    if not model.strip() or model.startswith("-") or timeout <= 0:
        raise ValueError("Provide a model and a positive timeout")
    is_api = track == "one-shot-api"
    if is_api and public_web:
        raise ValueError("Public web access is agent-only")
    if vivify not in BRIEFS or (is_api and vivify != "none"):
        raise ValueError("Vivify modes are agent-only: none, lite, medium, high")
    if scene_pack and vivify == "none":
        raise ValueError("A scene pack requires a Vivify brief")
    pack = load_pack(scene_pack) if scene_pack else None
    if is_api:
        _endpoint(endpoint)
        if not (dry_run or key):
            raise ValueError("Set BEATBENCH_KEY for an API trial")
    cover = cover or audio.with_name("cover.png")
    meta = _prepare(audio, cover, style)
    task = brief(meta, style) + instructions(vivify, pack)
    prompt = task if is_api else task + "\nUse /input/song.ogg and /input/cover.png. Write /output/answer.json."
    root = Path("results/trials") / track / uuid.uuid4().hex
    inputs, output = root / "input", root / "output"
    root.mkdir(mode=0o700, parents=True)
    inputs.mkdir()
    output.mkdir()
    shutil.copyfile(audio, inputs / "song.ogg")
    shutil.copyfile(cover, inputs / "cover.png")
    (inputs / "prompt.txt").write_bytes(prompt.encode())
    from ..scoring import scoring_v8, scoring_v7_1
    record = {
        "protocol": "three-tracks-v1", "id": root.name, "track": track,
        "model": model, "client": client, "prompt_style": style, "timeout_s": timeout,
        "egress": None if is_api else ("public-web" if public_web else "allowlist"),
        "vivify": None if is_api else vivify, "bundle_sha256": pack.digest if pack else None,
        "scorer": scoring_v8.VERSION, "scorer_sha256": scoring_v8.CODE_SHA256,
        "baseline_sha256": scoring_v7_1.CODE_SHA256,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "input_sha256": {p.name: sha256(p) for p in inputs.iterdir()},
        "brief_sha256": hashlib.sha256(task.encode()).hexdigest(),
        "difficulty": meta.difficulties[0], "target_nps": meta.nps,
        "signal": "mp3-44100-stereo" if is_api else "original-ogg",
        "status": "preview" if dry_run else "running",
    }
    if is_api:
        record["provider_host"] = _endpoint(endpoint).hostname
    _write(root / "trial.json", record)
    if dry_run:
        return root, record
    answer = output / "answer.json"
    start = time.monotonic()
    phase = "generation"
    try:
        if is_api:
            raw = single_post(endpoint, key, model, inputs, prompt, timeout)
            phase = "submission"
            answer.write_bytes(raw.encode())
        else:
            from .agent_docker import SandboxError, SubmissionError, run_agent
            try:
                # The outer 0700 run directory stays private. Linux bind mounts
                # preserve host permissions, while the container runs as UID 1001.
                if os.name == "posix" and os.getuid() != 1001:
                    inputs.chmod(0o755)
                    for item in inputs.iterdir():
                        item.chmod(0o644)
                    output.chmod(0o1777)
                record["sandbox"] = run_agent(client, model, inputs.resolve(), output.resolve(),
                                              timeout, public_web=public_web)
            except (SandboxError, TimeoutError) as exc:
                record["sandbox"] = {"isolation": getattr(exc, "isolation", {})}
                if isinstance(exc, SubmissionError):
                    phase = "submission"
                raise
            finally:
                if os.name == "posix":
                    output.chmod(0o700)
        record["generation_s"] = round(time.monotonic() - start, 3)
        phase = "submission"
        if (answer.is_symlink() or not answer.is_file() or answer.stat().st_nlink != 1
                or answer.stat().st_size > MAX_ANSWER):
            raise ValueError("Missing or unsafe submission")
        record["answer_sha256"] = sha256(answer)
        pkg = parse_answer(answer.read_text(encoding="utf-8"), meta, inputs)
        scene = scene_evidence(pkg, vivify, pack)
        record["scene"] = scene
        phase = "scoring"
        assessment = score(pkg, meta.nps)
        _write(root / "assessment.json", assessment)
        record["scorer"] = assessment["version"]
        record["score"] = assessment["experimental_score"]
        bundle = pack.bundle if pack and scene["prefab_instances"] else None
        if bundle and sha256(bundle) != pack.digest:
            raise ValueError("Bundle changed during trial")
        record["map_sha256"] = sha256(build_zip(pkg, root, "map", scene_bundle=bundle, game_info=True))
        record["status"] = "ok" if record["score"] is not None else "unrated"
    except Exception as exc:
        # Provider errors and agent output can contain private payloads or credentials.
        record.update(status="invalid" if phase == "submission" else "failed",
                      phase=phase, error_type=type(exc).__name__)
    finally:
        record["elapsed_s"] = round(time.monotonic() - start, 3)
        _write(root / "trial.json", record)
    return root, record
