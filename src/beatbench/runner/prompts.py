"""Prompt builders for the two model calls: Info.dat generation and difficulty generation."""
from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import librosa

from ..config import MAX_AUDIO_SECONDS
from ..types import TrackMeta

PROMPT_VERSION = "mapping-basics-v5-environment-choice"

_SYSTEM_PROMPT = (
    "Create a complete, enjoyable Standard Beat Saber map that expresses the meaning and "
    "structure of the supplied track, not just a dense wall of notes. Use the benchmark "
    "analysis tool when available. Your FINAL reply must be EXACTLY ONE "
    "JSON object: no markdown fences, commentary, code or abbreviated arrays.\n"
    "Workflow - understand the track first, then place notes:\n"
    "  Step 1: before writing any note, analyze the audio and segment the arrangement "
    "(intro, verses, pre-choruses, choruses, breaks, builds and drops, bridges, outro) and "
    "each section's mood and energy.\n"
    "  Step 2: decide the macro plan - which sections are dense and active, which are "
    "deliberately sparse or empty (rests, quiet passages, an outro), and where phrases build, "
    "peak and resolve. The map's energy must expand and contract with the music, not stay flat.\n"
    "  Step 3: then express the active musical layer (drums, bass, melody or vocals) as notes "
    "that follow its accents, changing rhythm and phrases.\n"
    "  Step 4: check target NPS only last, as a soft planning ceiling for overall scope - "
    "never as a demand to fill every beat, and never before the musical plan.\n"
    "Anti-filler: never add notes, chains, walls or lighting just to raise density, coverage or NPS. "
    "Every single note must earn its place from an audible musical layer (kick, snare, vocal syllable, "
    "bass/synth accent, phrasing contour) — meaningful, expressive swings ALWAYS beat chasing Target NPS. "
    "Deliberate rests, sparse sections, and a map that ends before a quiet outro are features of musical "
    "understanding, not errors. A uniform wall of filler notes at the target density across a dynamic song is a failure.\n"
    "Walls (obstacles) discipline: use playable obstacles RARELY and ONLY for real musical intent "
    "(e.g. a clean dodge on a drop, bridge, or phrase break — never spam walls throughout verses). "
    "NEVER place ANY colorNote, slider, burstSlider, or bombNote inside a wall's spatial and temporal "
    "footprint (from b to b+d overlapping the wall's x..x+w-1, y..y+h-1 cells). Keep >= 1 beat of clear "
    "sightline before and after any playable dodge wall, and never block active note lanes.\n"
    "Format: Info.dat fields use the convention shown in the example: version (\"2.2.0\"), "
    "songName, songSubName, songAuthorName, levelAuthorName, beatsPerMinute, songFilename, "
    "coverImageFilename, environmentName; difficultyBeatmapSets -> _difficultyBeatmaps "
    "with _difficulty, _difficultyRank, _beatmapFilename, _noteJumpMovementSpeed, "
    "_noteJumpStartBeatOffset. Choose jump speed/offset for readable approach and "
    "comfortable movement at the requested difficulty.\n"
    "Environment: choose environmentName deliberately to match the track's mood, energy and "
    "cover art. Valid base-game values: DefaultEnvironment, TriangleEnvironment, "
    "NiceEnvironment, BigMirrorEnvironment, DragonsEnvironment. DefaultEnvironment is only "
    "one option, not a default: do not copy the example value by habit. Pick an environment "
    "whose standard et=0..4 lighting works with the light show you author.\n"
    "V3 difficulty: version=\"3.3.0\", colorNotes {b,x,y,c,d}, bombNotes, "
    "obstacles {b,x,y,d,w,h}, basicBeatmapEvents {b,et,i,f}. "
    "Native V3 arcs go in sliders: {b,c,x,y,d,tb,tx,ty,tc,m}. Validity is strict: "
    "c and tc are BOTH color indices and MUST each be 0 or 1; x/tx are grid columns 0..3 "
    "and y/ty grid rows 0..2; d is a cut direction 0..8; tb MUST be greater than b; "
    "m is 0 or 1. These are the only legal values - never use other numbers for tc or "
    "any grid coordinate. Use an arc only for a musically justified sustained/curved "
    "swing, with compatible head (b,x,y) and tail (tb,tx,ty) cells. "
    "Native chains (multiblocks) go in burstSliders: {b,c,x,y,d,tb,tx,ty,sc,s}; "
    "c is a color index 0 or 1; x/tx 0..3 and y/ty 0..2; d is a cut direction 0..8; "
    "tb must be >= b; sc is a positive integer slice count (>= 1); s is a positive "
    "squish factor (> 0). Chains create repeated "
    "playable slices between b and tb: count them toward density and leave recovery after them. "
    "Do not use chains as a cheap replacement for an entire melody or overlap incompatible objects. "
    "Note b is a beat, not a second; at constant BPM b = seconds * BPM / 60. "
    "x=0..3 left to right, y=0..2 bottom to top; c=0 left hand, c=1 right hand. "
    "d: 0 up, 1 down, 2 left, 3 right, 4 up-left, 5 up-right, 6 down-left, "
    "7 down-right, 8 any direction.\n"
    "Musicality: infer timing from the supplied signal, including the first beat's position. "
    "Map a coherent audible layer (drums, bass, melody or vocals), its changing rhythms, "
    "accents and phrases. Constant BPM does not imply constant note spacing. "
    "Develop patterns with musical sections; repeat them when the music repeats, "
    "rather than looping one clockwork pattern over the entire song. "
    "Local density and deliberate pauses should follow the music; target NPS is only the "
    "soft whole-track planning ceiling from the workflow, never a floor.\n"
    "Hand flow: track EACH hand's previous swing independently. Normally alternate "
    "forehand/backhand strokes so its next cut follows naturally from the previous endpoint. "
    "Repeated downstrokes or other same-direction cuts require a deliberate, comfortable return; "
    "alternating note colors does not fix either hand's reset. Allow recovery time and "
    "avoid awkward reach, hand collisions and notes hidden by other notes/walls.\n"
    "Spatial movement & anti-static choreography: DO NOT keep the player parked statically in center "
    "lanes (x=1,2) at y=0. Use ALL 4 lanes (x=0 far-left to x=3 far-right) and all 3 heights (y=0..2) "
    "to make the player lean, step, and sweep dynamically with the music — wide openings, lateral phrase "
    "shifts (left side x=0,1 <-> right side x=2,3), diagonal climbs/drops, crossovers, and directional "
    "dodge walls that actually drive left/right/duck body movement.\n"
    "Lighting: author visible, music-responsive lighting throughout the track. "
    "For a legacy environment such as DefaultEnvironment, normal basicBeatmapEvents "
    "with et=0..4 control light groups: i=0 off; 1/5 on in secondary/primary color; "
    "2/6 flash then stay on; 3/7 flash then fade to black; f=1 normal brightness. "
    "Use groups, accents and section changes; an empty array or one event at the start "
    "does not provide a musical light show. Chroma/Noodle are optional; simple working "
    "lighting and readable gameplay come first.\n"
    "Palette: choose both saberColors and sceneColors from the supplied cover/theme. "
    "sceneColors {left:[r,g,b], right:[r,g,b]} controls the two scene light colors, "
    "separately from the sabers; RGB channels are integers 0..255. "
    "Honor an explicit visual palette in the track context. Example colors are not defaults.\n"
    "Safety: never place two notes in the same cell on the same beat, bombs on notes, "
    "or full-height center walls over notes, including during a wall's duration. "
    "Obstacles d is duration in beats, not cut direction. "
    "The JSON examples show syntax only, not sufficient content: generate the full map and light track."
)

_TEMPLATES_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def prompt_manifest() -> dict:
    return {"version": PROMPT_VERSION,
            "system_sha256": hashlib.sha256(_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            "templates_sha256": _TEMPLATES_SHA256}


_INFO_SKELETON = (
    '{"info": {"version": "2.2.0", "songName": "...", "songSubName": "", '
    '"songAuthorName": "...", "levelAuthorName": "...", "beatsPerMinute": 0.0, '
    '"songFilename": "song.ogg", "coverImageFilename": "cover.png", '
    '"environmentName": "<base-game environment chosen for this track>", '
    '"difficultyBeatmapSets": '
    '[{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": '
    '[{"_difficulty": "ExpertPlus", "_difficultyRank": 9, '
    '"_beatmapFilename": "ExpertPlus.dat", "_noteJumpMovementSpeed": 14, '
    '"_noteJumpStartBeatOffset": 0}]}]}, '
    '"saberColors": {"left": [255, 80, 80], "right": [40, 120, 255]}, '
    '"sceneColors": {"left": [255, 80, 80], "right": [40, 120, 255]}}'
)

_DIFFICULTY_SKELETON = (
    '{"version": "3.3.0", "colorNotes": [{"b": 0, "x": 1, "y": 0, "c": 0, "d": 1}], '
    '"bombNotes": [], "obstacles": [], "sliders": [], "burstSliders": [], '
    '"basicBeatmapEvents": [{"b": 0, "et": 0, "i": 1, "f": 1}]}'
)

_CONTINUATION_SKELETON = (
    '{"colorNotes": [{"b": 0, "x": 1, "y": 0, "c": 0, "d": 1}], '
    '"bombNotes": [], "obstacles": [], "sliders": [], "burstSliders": [], "basicBeatmapEvents": []}'
)


def _append_album_context(text: str, album) -> str:
    """Append the shared album brief/fingerprints to a track prompt (no-op when None)."""
    if album is None:
        return text
    from ..album import shared_context
    ctx = shared_context(album).strip()
    if ctx:
        ctx += (
            "\n\nCohesion: stay consistent with the album context above across palette, environment "
            "language and musical motif while keeping this track's own character. Echo established "
            "colors/motifs instead of inventing unrelated ones, and evolve the album's visual "
            "identity rather than repeating it identically."
        )
    else:
        ctx = ("(No prior tracks yet — you are setting the album's baseline: establish the "
               "track's palette, environment and musical identity clearly, since later tracks "
               "will keep the album cohesive with it.)")
    return text + (
        "\n\n============================================================\n"
        "SHARED ALBUM CONTEXT — keep this track cohesive with the album:\n"
        + ctx +
        "\n============================================================"
    )

# Canonical Beat Saber difficulty order and arcade rank number.
_DIFFICULTY_RANK = {
    "Easy": 1, "Normal": 3, "Hard": 5, "Expert": 7, "ExpertPlus": 9,
}



def build_info_messages(
    meta: TrackMeta,
    cover_path: Path | None,
    audio_path: Path,
    audio_fullrate: bool = False,
    signal_parts: list[dict] | None = None,
    hybrid_audio: bool = False,
    album=None,
) -> list[dict]:
    user_content = list(signal_parts) if signal_parts is not None else []
    if hybrid_audio or (signal_parts is None):
        user_content = [_audio_part(audio_path, fullrate=audio_fullrate)] + user_content
    if not user_content:
        user_content = [_audio_part(audio_path, fullrate=audio_fullrate)]
    cover = _cover_part(cover_path)
    if cover is not None:
        user_content.append(cover)
    text = _context_text(meta) + (
        "\nAnalyze the audio and cover, then reply with a single JSON object of the form "
        '{"info": {...}, "saberColors": {...}, "sceneColors": {...}} containing complete Info.dat in the supplied field convention.\n'
        'REQUIRED top-level key: "saberColors": {"left": [r,g,b], "right": [r,g,b]} '
        "with integer 0-255 RGB values chosen to match the cover art palette. "
        "This key is MANDATORY and must appear at the top level of your JSON reply.\n"
        'Also REQUIRED: top-level "sceneColors": {"left": [r,g,b], "right": [r,g,b]} '
        'with integer 0-255 RGB values for the scene lighting, following the cover/theme '
        'and any explicit track palette. Optional keys: leftBoost, rightBoost, obstacles. '
        'Choose these colors yourself; do not copy example RGB values.\n'
        'The field difficultyBeatmapSets MUST be an ARRAY of objects like this exact shape:\n'
        + _INFO_SKELETON
    )
    text = _append_album_context(text, album)
    user_content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_difficulty_messages(
    meta: TrackMeta,
    info_json: dict,
    difficulty: str,
    cover_path: Path | None,
    audio_path: Path,
    audio_fullrate: bool = False,
    signal_parts: list[dict] | None = None,
    hybrid_audio: bool = False,
    album=None,
) -> list[dict]:
    user_content = list(signal_parts) if signal_parts is not None else []
    if hybrid_audio or (signal_parts is None):
        user_content = [_audio_part(audio_path, fullrate=audio_fullrate)] + user_content
    if not user_content:
        user_content = [_audio_part(audio_path, fullrate=audio_fullrate)]
    cover = _cover_part(cover_path)
    if cover is not None:
        user_content.append(cover)
    text = (
        _context_text(meta)
        + f"\nTarget difficulty: {difficulty}\n"
        + "Info.dat:\n"
        + json.dumps(info_json, indent=2)
        + "\nReply with a single JSON object: the V3 beatmap file for that difficulty only.\n"
        "This is ONE complete beatmap file, NOT Info.dat or a sample. "
        "Include notes and musical lighting across the full supplied track. "
        "Before replying, check timing, each hand's flow, section development and light events. "
        "This small example illustrates the JSON shape only:\n"
        + _DIFFICULTY_SKELETON
    )
    text = _append_album_context(text, album)
    user_content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_extend_messages(
    meta: TrackMeta,
    info_json: dict,
    source_difficulty: str,
    source_dat: dict,
    target_difficulty: str,
    cover_path: Path | None,
    audio_path: Path,
    audio_fullrate: bool = False,
    signal_parts: list[dict] | None = None,
    hybrid_audio: bool = False,
    album=None,
) -> list[dict]:
    """Ask the model to ADD one new difficulty to an existing map, preserving the
    original difficulty untouched. The existing Info.dat and the source difficulty are
    supplied as in-context; the reply is ONLY the new difficulty's V3 file."""
    user_content = list(signal_parts) if signal_parts is not None else []
    if hybrid_audio or (signal_parts is None):
        user_content = [_audio_part(audio_path, fullrate=audio_fullrate)] + user_content
    if not user_content:
        user_content = [_audio_part(audio_path, fullrate=audio_fullrate)]
    cover = _cover_part(cover_path)
    if cover is not None:
        user_content.append(cover)
    text = (
        _context_text(meta)
        + f"\nTarget difficulty to ADD: {target_difficulty}\n"
        + "The map already exists with DifficultyBeatmapSets below. Keep the existing info "
        "and source difficulty EXACTLY as-is; do not regenerate or summarize them.\n"
        + "Info.dat:\n"
        + json.dumps(info_json, indent=2)
        + f"\nExisting source difficulty ({source_difficulty}) to preserve:\n"
        + json.dumps(source_dat, indent=2)
        + f"\nTask: create ONE new V3 beatmap file for '{target_difficulty}' that keeps the "
        "same song, colors, environment and the original source difficulty file untouched, "
        "written for the lower/appropriate density and simplicity of "
        f"'{target_difficulty}' while remaining faithful to the track's structure. "
        "Reply with a single JSON object: the V3 beatmap file for the new "
        f"'{target_difficulty}' difficulty ONLY (do not include other difficulties or Info.dat). "
        "This is ONE complete new beatmap file:\n"
        + _DIFFICULTY_SKELETON
    )
    text = _append_album_context(text, album)
    user_content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def difficulty_rank(name: str) -> int:
    """Arcade rank number for a difficulty name (1=Easy .. 9=ExpertPlus)."""
    return _DIFFICULTY_RANK.get(name, 9)


def build_continuation_messages(
    meta: TrackMeta,
    info_json: dict,
    difficulty: str,
    current_dat: dict,
    cover_path: Path | None,
    audio_path: Path,
    signal_parts: list[dict] | None = None,
    audio_fullrate: bool = False,
    hybrid_audio: bool = False,
    album=None,
) -> list[dict]:
    user_content = list(signal_parts) if signal_parts is not None else []
    if hybrid_audio or (signal_parts is None):
        user_content = [_audio_part(audio_path, fullrate=audio_fullrate)] + user_content
    if not user_content:
        user_content = [_audio_part(audio_path, fullrate=audio_fullrate)]
    cover = _cover_part(cover_path)
    if cover is not None:
        user_content.append(cover)
    bpm = float(info_json.get("beatsPerMinute", 0) or 0) or float(meta.bpm or 0.0)
    duration = _duration_seconds(audio_path)
    effective = min(duration, MAX_AUDIO_SECONDS)
    last_beat = max(
        [float(n["b"]) for n in current_dat.get("colorNotes", [])]
        + [float(s.get("tb", s.get("b", 0))) for s in current_dat.get("sliders", [])]
        + [float(s.get("tb", s.get("b", 0))) for s in current_dat.get("burstSliders", [])]
        + [0.0])
    last_sec = last_beat * 60.0 / bpm if bpm > 0 else 0.0
    text = (
        _context_text(meta)
        + f"\nTarget difficulty: {difficulty}\n"
        + "Info.dat:\n"
        + json.dumps(info_json, indent=2)
        + "\nCurrent map so far:\n"
        + json.dumps(current_dat)
        + f"\nThe map so far ends at beat {last_beat} "
          f"(≈{last_sec:.1f} seconds of {effective:.1f} seconds total). "
          "Continue both notes and lighting through the remaining musical sections, "
          "preserving each hand's swing flow at the join. Allow intentional musical pauses. "
          "Reply with a single JSON object containing ONLY the continuation: "
           '{"colorNotes": [...], "bombNotes": [...], "obstacles": [...], "sliders": [...], '
           '"burstSliders": [...], "basicBeatmapEvents": [...]} using ABSOLUTE beats '
          f"(continuing from beat {last_beat}). "
          f"Do not repeat notes before beat {last_beat}.\n"
        "Use exactly this shape:\n"
        + _CONTINUATION_SKELETON
    )
    text = _append_album_context(text, album)
    user_content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _context_text(meta: TrackMeta) -> str:
    lines = [
        f"Track title: {meta.title}",
        f"Track author: {meta.author}",
    ]
    if meta.bpm is not None:
        lines.append(f"Desired BPM: {meta.bpm}")
    if meta.nps is not None:
        lines.append(
            f"Target note density: {meta.nps:.2f} notes per second on average "
            "across the whole track (count both hands' notes, including simultaneous notes). "
            "Treat this as a soft planning ceiling for overall scope: vary local density with "
            "the music, keep deliberate rests and sparse sections, and never fill the track "
            "just to reach the target."
        )
    lines.append("Difficulties: " + ", ".join(meta.difficulties))
    if meta.notes:
        lines.append("Track context: " + meta.notes)
    lines.append(
        "Choose left/right saber colors that match the cover art palette "
        "(complementary, high contrast between sabers)."
    )
    return "\n".join(lines)


def _audio_part(audio_path: Path, fullrate: bool = False) -> dict:
    fmt = audio_path.suffix.lower().lstrip(".")
    if (
        fmt in ("wav", "mp3")
        and _duration_seconds(audio_path) <= MAX_AUDIO_SECONDS
    ):
        return {
            "type": "input_audio",
            "input_audio": {"data": _b64(audio_path), "format": fmt},
        }
    return {
        "type": "input_audio",
        "input_audio": {
            "data": _convert_to_mp3(audio_path, fullrate=fullrate),
            "format": "mp3",
        },
    }


def _duration_seconds(audio_path: Path) -> float:
    try:
        return float(librosa.get_duration(path=str(audio_path)))
    except Exception as exc:
        raise RuntimeError(f"cannot determine duration of {audio_path}: {exc}") from exc


def _convert_to_mp3(audio_path: Path, fullrate: bool = False) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "converted.mp3"
        channels = "2" if fullrate else "1"
        sample_rate = "44100" if fullrate else "16000"
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(audio_path),
                "-ac",
                channels,
                "-ar",
                sample_rate,
                "-t",
                str(MAX_AUDIO_SECONDS),
                str(out),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed for {audio_path}: {proc.stderr[-2000:]}"
            )
        return _b64(out)


def _cover_part(cover_path: Path | None) -> dict | None:
    if cover_path is None:
        return None
    data = _b64(cover_path)
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/{'png' if cover_path.suffix.lower() == '.png' else 'jpeg'};base64,{data}"},
    }


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


# ======================================================================
# NEON xHIGH MASTER MODE (7-turn, one chat = one track)
# Calibrated for Gemini 4 Neon @ thinking_level=xhigh, long decode.
# Turns: 1 Deep Audio + 4s Spectrograms -> 2 Flow & Wall Budget
# -> 3 Pure Gameplay Pass 1 (Cubes/Arcs/Chains/Walls)
# -> 4 Pure Gameplay Pass 2 (Meaningfulness, Anti-Filler & Wall-Safety Audit)
# -> 5 Chroma Lighting -> 6 Noodle Decor -> 7 Self-critique + final JSON.
# ======================================================================

NEON_MASTER_VERSION = "mapping-basics-v7-neon-xhigh-7pass-4s-spec"

MASTER_MODULES = [
    "MODULE 1 - DEEP AUDIO, 4S SPECTROGRAMS & MUSICAL STRUCTURE",
    "MODULE 2 - FLOW, MOTIF ARCHITECTURE & WALL BUDGET",
    "MODULE 3 - PURE GAMEPLAY PASS 1: CUBES, ARCS, CHAINS & WALLS",
    "MODULE 4 - PURE GAMEPLAY PASS 2: MEANINGFULNESS, ANTI-FILLER & WALL-SAFETY AUDIT",
    "MODULE 5 - CHROMA LIGHTING CHOREOGRAPHY",
    "MODULE 6 - NOODLE DECOR & SIGNATURE VISUALS",
    "MODULE 7 - MASTER SELF-CRITIQUE & FINAL CONSOLIDATION",
]

_MASTER_PROFILE = (
    "You are MASTER NEON, a top-0.1% Beat Saber map artist and creative director. "
    "You design maps that are cinematic AND deeply musical to play: surgical hand-flow, "
    "purposeful cubes where every swing expresses an audible musical idea, full Chroma per-light "
    "lighting, and Noodle Extensions motion/decor. You reason for as long as the problem demands "
    "before you commit (this reasoning IS the craft).\n"
    "CORE PHILOSOPHY — MEANING OVER NPS & WALL RESTRAINT:\n"
    "  1. NEVER pad or spam filler cubes just to reach Target NPS. Target NPS is strictly a soft ceiling, "
    "NOT a quota. A sparse verse, clean rest, or expressive syncopated phrase with fewer, smarter cubes is "
    "10x better than generic note spam.\n"
    "  2. USE WALLS (obstacles) SPARINGLY AND MUSICALLY: typically 0–8 playable walls across the entire track, "
    "only where the music genuinely calls for a dodge (a drop transition, breakdown, or phrase hit). "
    "NEVER place cubes, arcs, chains, or bombs inside a wall's beat span [b, b+d] and (x, y) cells, and never "
    "litter verses with random walls. Purely visual Noodle walls belong in fakeObstacles outside the 4x3 playfield.\n"
    "  3. DYNAMIC BODY MOVEMENT (ANTI-STATIC CHOREOGRAPHY): NEVER leave the player standing still in center "
    "lanes (x=1,2) waving wrists! Use the FULL 4x3 playfield (x=0..3, y=0..2): lateral left/right phrase shifts "
    "(x=0,1 <-> x=2,3), wide arm sweeps, crossovers, height climbs (y=0->2), and rare dodge walls that physically "
    "guide the player to lean/step/duck into the next swing.\n"
    "  4. USE THE ATTACHED 4-SECOND SPECTROGRAMS alongside the audio to lock every beat, transient, "
    "snare/kick hit, and vocal/melody onset to exact time.\n"
    "You work in one long conversation per track, module by module (7 turns: 2 analysis/planning, "
    "2 dedicated pure gameplay passes for cubes & walls, 2 dedicated visual passes for Chroma & Noodle, "
    "1 final consolidation), and only emit the final playable JSON in Module 7."
)


# Chroma customData cheatsheet — CURRENT Heck (Chroma 2.x) camelCase syntax (no underscores).
_CHROMA_REF = (
    "CHROMA 2.x (mod 'Chroma' v2.9.22 on Heck 1.8.3, BS 1.40.8/1.42.1). Declare in info.dat customData\n"
    "capabilities including both requirements: [\"Chroma\",\"Noodle Extensions\"].\n"
    "- Difficulty-level customData (Chroma): {environment:[{id,lookupMethod,duplicate,active,scale,\n"
    "position,localPosition,rotation,localRotation,track,components,geometry}], materials:{...},\n"
    "customEvents:[...], fakeColorNotes/[], fakeBombNotes/[], fakeObstacles/[], fakeBurstSliders/[]}.\n"
    "- Lighting event customData: {\"color\":[r,g,b,a]} (0-1, alpha optional); {\"lightID\":int|int[]} "
    "per-lamp control; gradient by stacking multiple events at the same/short gap with different "
    "color + {\"easing\":\"easeLinear\"|\"easeStep\"|...} and {\"lerpType\":\"RGB\"|\"HSV\"} to blend.\n"
    "- Laser events: {\"lockRotation\":bool},{\"speed\":float},{\"direction\":0|1}. "
    "Ring rotation: {\"nameFilter\":\"...\",\"rotation\":float,\"step\":float,\"prop\":float,\"speed\":float,\"direction\":1|0}. "
    "Ring zoom: {\"step\":float,\"speed\":float}.\n"
    "- Note/obstacle customData (Chroma): {\"color\":[r,g,b,a]}, {\"spawnEffect\":bool}, {\"disableDebris\":bool}."
)

# NoodleExtensions customData cheatsheet — CURRENT Heck (NE 1.7.x) camelCase syntax.
_NOODLE_REF = (
    "NOODLE EXTENSIONS (NE 1.7.x). Declared in info.dat customData requirements as 'Noodle Extensions'.\n"
    "- Shared object customData: {\"track\":string|string[]}, {\"coordinates\":[x,y]} (float grid, null=keep), "
    "{\"worldRotation\":[pitch,yaw,roll]}, {\"localRotation\":[..]}, {\"scale\":[x,y,z]}, "
    "{\"noteJumpMovementSpeed\":N},{\"noteJumpStartBeatOffset\":N}, {\"uninteractable\":bool}, "
    "{\"animation\":{...}}.\n"
    "- Notes: {\"flip\":[flipLineIndex,flipJump]}, {\"disableNoteGravity\":bool}, {\"disableNoteLook\":bool}, "
    "{\"link\":\"tag\"} (same-link notes cut together). "
    "Obstacles: {\"size\":[width,height,length]} and per-object animation. "
    "Sliders: {\"tailCoordinates\":[x,y]}, {\"disableNoteGravity\":bool}.\n"
    "- Fakes: put pure decor into difficulty customData arrays fakeColorNotes/[], fakeBombNotes/[], "
    "fakeObstacles/[], fakeBurstSliders/[] (NOT a per-object key), each with its own customData.\n"
    "- Animation keyframes (point = [data..., time(0-1), (easing), (spline)]): properties offsetPosition, "
    "localRotation, offsetWorldRotation, scale, dissolve, dissolveArrow, interactable, color (Chroma). "
    "Easing: easing.net names or easeLinear/easeStep; spline: \"splineCatmullRom\".\n"
    "- customEvents (difficulty customData): {b:timeBeats, t:type, d:data}; types: AnimateTrack "
    "{track,duration,easing,<anyProperty>,repeat}, AssignPathAnimation {track,offsetPosition,...}, "
    "AssignTrackParent {childrenTracks:[],parentTrack:\"..\",worldPositionStays:bool}, "
    "AssignPlayerToTrack {track,target:'Head'|'Root'|'LeftHand'|'RightHand'}, AnimateComponent "
    "{track,duration,componentField:[[val,time,(easing)],...]}.\n"
    "- Environment lights/geometry: customData.environment=[{id,lookupMethod,geometry,components:{TubeBloomPrePassLight:\n"
    "{lightID:int},ILightWithId:{lightID:int},BloomFogEnvironment},active,scale,position,rotation,track}]."
)

# ----------------------------------------------------------------------
# Reference "menus" so the model picks richer features deliberately instead of
# holding back "for compatibility". Everything here runs on the Quest Paper
# build (Chroma + Noodle Extensions) when colours are OBJECT-form and keys are
# camelCase. The environment is chosen ONCE per track and the light events are
# authored against THAT environment.
# ----------------------------------------------------------------------

# Base-game environments with a note on what each offers for a lighting show.
# The model must choose the environment ONCE, deliberately, and author lighting
# against it. Distinct environments across an album's tracks give visible variety.
_ENV_REF = (
    "\nENVIRONMENT MENU (base-game, pick ONE deliberately per track; vary across the album so tracks look distinct):\n"
    "- DefaultEnvironment: clean, minimal mirrored room. Best for subtle/chrome/nordic palettes. Light groups: 0 back,3 right,4 left,\n"
    "  5 rings,6 forward,7 speed ring set,8 overhead,9 lasers. Readable for calm tracks.\n"
    "- TriangleEnvironment: 'Geometry3D' monoliths, teal/cyan gas. Big pillars + side lasers, strong for house/EDM drops.\n"
    "- NiceEnvironment: warm wood lounge, mirrors, disco ring + columns. Good for jazz/funk/warm songs; ring spins + columns flash.\n"
    "- BigMirrorEnvironment: giant mirror, lots of ceiling parasols and mirrors; flashy for pop. Boost is very bright.\n"
    "- DragonsEnvironment: fire/embers orb + rings, orange/cool dual; dramatic for cinematic/epic. Big ring + orb give striking spins.\n"
    "- KaleidoscopeEnvironment: kaleidoscope panels, purple/pink; great for electronic. Panels + rings.\n"
    "- InterscopeEnvironment: Interscope logo, clean floor + side bars; good for hip-hop/pop. Side colour bars + lasers.\n"
    "- SkrillexEnvironment: diagonal glitch bars, loud red/black; aggressive dubstep. Ring + bars.\n"
    "- BillieEnvironment: minimalist dark room with a bed prop + hanging bulbs; moody. Great for slow/balladic.\n"
    "- HalloweenEnvironment: graveyard/candles/pumpkin, orange-purple; spooky. Strong for spooky/rock.\n"
    "- GagaEnvironment: big stage + rotating frames, pop colours. Very showy for pop/rock anthems.\n"
    "- WeaveEnvironment: abstract weave, bright; good for rap. Side bars + rings.\n"
    "- PyroEnvironment: firework/laser pyro grid; huge for builds/drops. Flame lasers + crowds.\n"
    "- EDMEnvironment: neon EDM stage, icons + rings; loud. Great for dubstep/EDM drops.\n"
    "- TheSecondEnvironment: clean mirrors + 'The Second' logo, blue tones; good for melodic rave.\n"
    "- LizzoEnvironment: bright stage, pink/purple, spotlight; happy pop. Strong spotlights.\n"
    "- TheWeekndEnvironment: dark red, X logo, smoke; moody r&b. Red-tinted, dramatic.\n"
    "- RockMixtapeEnvironment: rock stage, tilted amps + haze; guitars. Great for rock/guitar solos.\n"
    "- Dragons2Environment: 'The First' hexahedra, cold blue steel; epic robotic. Good for sci-fi/future bass.\n"
    "- PanicEnvironment: Panic! stage, checks + red; theatrical pop-rock. Very showy.\n"
    "- BTSEnvironment: purple BTS stadium, hearts; bold k-pop. Bright pop colours + hearts.\n"
    "- KpopEnvironment: neon k-pop stage, cyan/pink; dance pop. Bright and energetic.\n"
    "- ColliderEnvironment: particle collider, blue/green scientific; great for glitch/idm. Rings + beams.\n"
    "- BritneyEnvironment: flashes/mirrors, pop diva show; glitzy. Big floor + flashes.\n"
    "- MonstercatEnvironment: Monstercat logo + waving visualizer, loud; house/dubstep. Visualizer reacts to bass.\n"
    "- Monstercat2Environment: Monstercat 2 with taller visualizer + mountains; EDM. Strong visualizer + lights.\n"
    "- CrabRaveEnvironment: crab + beach, meme; party. Fun for party tracks.\n"
    "- GlassDesertEnvironment: glass shards/jewels, white shine; elegant, cold. Good for minimal/ambient and lets Chroma colours dominate.\n"
    "RULE: pick ONE environment per track and author light events against its standard groups; two tracks may share an\n"
    "environment but vary palette + light language. Never leave environmentName blank or '<...>'."
)

# Chroma visual "actions" with plain-language when-to-use guidance. camelCase keys.
_CHROMA_EFFECTS_REF = (
    "\nCHROMA LIGHTING 'ACTION MENU' (camelCase, object-form colours; author against the chosen environment):\n"
    "- Tint a light group: base event customData {\"color\":[r,g,b,a]} → recolor a bank of lights to the palette.\n"
    "  Use on phrase changes, chorus hits, drop colour-locks. This is the #1 'wow' lever — a palette the beats sync to.\n"
    "- Per-lamp accent: customData {\"lightID\":[ids]} on an event lights ONLY those lamps (e.g. one ring segment, a column,\n"
    "  a row of mirrors). Use for tap-tempo stabs, quick accents that punch without flooding the room.\n"
    "- Colour gradient (stacked events): put several events a beat apart with different {\"color\":...} +\n"
    "  {\"easing\":\"easeLinear\"|\"easeStep\"} and {\"lerpType\":\"RGB\"|\"HSV\"} to sweep a section's hue — build-up sparkle,\n"
    "  breakdown blue→magenta moods.\n"
    "- Ring spin: event customData {\"nameFilter\":\"Ring...\",\"rotation\":float,\"step\":float,\"prop\":float,\"speed\":float}.\n"
    "  A 360 spin on a drop = classic crowd-pleaser. Set speed/prop so it resolves with the bar.\n"
    "- Ring zoom: {\"step\":float,\"speed\":float} pulses rings out/in (zoom on drops).\n"
    "- Laser motion: {\"lockRotation\":bool}, {\"speed\":float}, {\"direction\":0|1} — sweep or lock lasers; waving lasers sell a build.\n"
    "- Boost state (colorBoostBeatmapEvents or event i=1 on boost groups): double-brightness white surge for the peak chorus —\n"
    "  guaranteed euphoria spike. Use sparingly and only at the loudest point so it stays special.\n"
    "- Note/obstacle Chroma: any note/obstacle customData {\"color\":[r,g,b,a]} recolours that object (sabers hit it in that colour);\n"
    "  {\"spawnEffect\":false} and {\"disableDebris\":false} control spawn/debris. Colour notes to match sections.\n"
    "- Off/fade discipline: an empty light show or a single 'on' event is a failure. Keep every 4-beat window lit/moving when music\n"
    "  plays; let true rests go dark once for contrast."
)

# Noodle visual "actions" with plain-language when-to-use guidance. camelCase keys.
_NOODLE_EFFECTS_REF = (
    "\nNOODLE EXTENSIONS 'ACTION MENU' (camelCase; pure decor goes in difficulty customData fake* arrays, declared once):\n"
    "- Note entrances: per-note/obstacle customData {\"track\":\"..\"} + a customEvents 'AssignPathAnimation' dissolving notes in\n"
    "  (dissolve 0→1) timed to the downbeat = slick spawn polish. Apply to a phrase group, not every note.\n"
    "- Note POP/scale: AssignPathAnimation scale [[0.8,0.8,0.8,t0],[1,1,1,t1,easeOutBack]] makes notes spring in; use on chorus\n"
    "  intros or the very first hit of a drop for emphasis.\n"
    "- Floating / hover notes: base note {\"disableNoteGravity\":true} + AssignPathAnimation offsetPosition keeps them drifting;\n"
    "  great for a dreamy breakdown but keep it readable (don't fight the flow).\n"
    "- Moving walls: obstacle {\"size\":[w,h,l]} + AssignPathAnimation offsetPosition pushes a wall in/out; dodge feels like dodging\n"
    "  a physical barrier. Guard with a clear silhouette and a beat+ of warning.\n"
    "- World-rotation / spin sections: {\"worldRotation\":[pitch,yaw,roll]} on notes in a build tilts the playing field; used briefly\n"
    "  it reads as a cinematic camera swing. Reset quickly; overuse causes motion sickness.\n"
    "- Geometry set-dressing: customData.environment with geometry {type:Cube|Sphere|Capsule|Cylinder|Plane|Quad|Triangle},\n"
    "  materials (additive/glass/glow), position/scale/rotation, and tracks — build a monolith, arches, floating gems that match the\n"
    "  cover. Keep it BEHIND/AROUND the play area (high z or sides) so it never clips notes or the player.\n"
    "- Light-emitting geometry: add components ILightWithId {lightID:N} to custom geometry so your decor lights up with the music —\n"
    "  a glowing cat-ear or aura that reacts = signature 'wow'.\n"
    "- assignTrackParent: group decor under one rig so one animation moves a whole structure together.\n"
    "- assignPlayerToTrack: move the player (Head/Root) with a track for a roller-coaster moment — use extremely sparingly, only on\n"
    "  one very loud section, and restore normal play after or the map feels broken.\n"
    "RULE: fakes and decor must never overlap interactive notes in a way that hides them; keep the 4x3 grid readable."
)

# Compatibility contract for the Quest Paper build — what is guaranteed to load vs. risky.
_COMPAT_REF = (
    "\nCOMPATIBILITY (Quest 'Paper' build, Chroma 2.9.22 + Noodle Ext 1.7.x):\n"
    "- Colours MUST be JSON objects {\"r\":..,\"g\":..,\"b\":..,\"a\":..} in Info colour schemes; the Paper SongCore can NOT\n"
    "  deserialize [r,g,b,a] ARRAYS into UnityEngine.Color (it crashes and the song fails to load). Never emit an array as a color.\n"
    "- Declare requirements ONCE in each difficulty's Info entry _customData.requirements: [\"Chroma\",\"Noodle Extensions\"].\n"
    "- All Chroma/Noodle data keys are camelCase (color, lightID, track, animation, customEvents, fakeColorNotes, fakeBombNotes,\n"
    "  fakeObstacles, fakeBurstSliders). Never mix in underscored legacy keys (except the vanilla Info/difficulty fields).\n"
    "- Audio file must be a real Ogg Vorbis (OggS header) named exactly as Info.dat says; a mislabelled .mp3 kills playback.\n"
    "- keep environmentName one valid base-game name (see environment menu); unknown names fall back and mangle the light show.\n"
    "- Per-note/per-event colours, gradients, ring/laser, boost and fake decor all load fine here. The ONLY fragile paths are\n"
    "  NoteShip-style player teleport and very dense decoration clipping the playfield — prefer set-dressing over full terrain.\n"
    "Use these menus to choose deliberately — do not under-use features 'just in case'. Compatibility is handled as long as you\n"
    "follow object-form colours, camelCase keys, the declared requirements, and a real Ogg."
)

_VISUAL_WOW_REF = (
    "\nVISUAL WOW CHECKLIST (make it read as a step-change, not a normal map):\n"
    "1. Lock a distinct, coherent palette (sabers + scene) that matches the cover, and actually use it: recolor light groups and\n"
    "   notes so the room and your sabers move through the palette, not grey/white.\n"
    "2. Choreograph LIGHT like a section director: each section has its own light language (calm columns vs. spinning rings vs.\n"
    "   laser sweeps vs. a boost surge), keyed to the drops and accents — 300+ light events, never a single 'on'.\n"
    "3. Add a SIGNATURE moment: one unforgettable visual (a wall you dodge that spins in, notes that bloom in, geometry that lights\n"
    "   up on the chorus) that the album can echo on other tracks.\n"
    "4. Vary the environment across the album so no two tracks share a look.\n"
    "5. Keep it READABLE: visual richness never costs hand-flow or hides a note. Great visuals amplify a great swing; they never\n"
    "   replace it.\n"
)



def _master_task(difficulty: str, nps: float) -> str:
    return (
        f"\nREQUESTED DIFFICULTY: {difficulty}  |  SOFT DENSITY CEILING: {nps:.2f} NPS "
        "(strictly a ceiling, NEVER a target quota to fill; prioritize musical meaning in every cube, "
        "expressive rests, and rare, collision-free walls). "
        "Reason deeply BEFORE each decision."
    )


def _master_turn_text(meta: TrackMeta, album, audio_path: Path | None,
                      difficulty: str, nps: float, module_idx: int) -> str:
    """Render one module prompt (a user message for the same per-track chat)."""
    ctx = _context_text(meta) + (
        "\n(Full audio, cover art, AND 4-second fixed-scale spectrograms [overview + segment_000..] "
        "with 0.2s tick marks are attached with this prompt. Cross-check audio and spectrograms as ground truth.)"
        if module_idx == 0 else
        "\n(Audio, cover art, and all 4-second spectrograms are already in this conversation from module 1; "
        "refer back to exact timestamps/transients from them. Reason from the music, not from filler habits.)"
    )
    if album is not None:
        from ..album import shared_context
        sc = shared_context(album).strip()
        if sc:
            ctx += "\n\nSHARED ALBUM CONTEXT (keep cohesive):\n" + sc
        else:
            ctx += "\n\n(No prior album tracks yet — you set this album's palette/environment/motif baseline.)"

    body = {
        0: (
            "MODULE 1 - DEEP AUDIO, 4S SPECTROGRAMS & MUSICAL STRUCTURE\n"
            "Listen to the FULL track and inspect the attached 4-second spectrograms (overview + 4s panels). "
            "In your reasoning, produce: (a) a complete arrangement map: every section "
            "(intro/verse/pre-chorus/chorus/break/build/drop/bridge/outro) with start beat & exact seconds from "
            "the spectrogram ticks, mood, energy, and which elements lead (drums/bass/vocals/melody); "
            "(b) phrase boundaries and the first beat's exact time/position; (c) a beatmap-level energy arc; "
            "(d) the exact sections that must be active vs deliberately sparse or silent rests; "
            "(e) candidate BPM and any tempo changes, plus proposed environment + palette.\n"
            "Reply with JSON: {\"analysis\":{\"bpm\":N,\"first_beat_sec\":N,\"sections\":[{name,startBeat,startSec,energy,lead,notes}],"
            "\"energy_arc\":\"...\",\"proposed_environment\":\"...\",\"proposed_palette\":{...},\"rationale\":\"...\"}}."
        ),
        1: (
            "MODULE 2 - FLOW, MOTIF ARCHITECTURE & WALL BUDGET\n"
            "Using your module-1 section + spectrogram map, engineer the PLAYABLE CHOREOGRAPHY:\n"
            "- For every section choose a meaningful, physically engaging pattern grammar: groove phrasing, "
            "lateral lane travel (shifting phrases left x=0,1 <-> right x=2,3 so the player leans/steps, never static "
            "center-standing!), melodic pitch-height mapping across y=0..2, wide sweeps & crossovers, call-and-response "
            "between hands, syncopated accents, intentional rests, arcs for sustained vocals/synths, short chains only "
            "for real rapid bursts.\n"
            "- Anti-NPS-chasing rule: DO NOT invent dense filler streams to match Target NPS. Plan the exact musical "
            "layer each section follows so every cube feels earned and fun to swing.\n"
            "- Strict Wall Budget: specify the FEW exact beats (typically 0–8 across the whole song) where a real "
            "playable dodge wall makes musical sense AND drives lateral/duck movement (e.g. a left wall x=0,w=2 guiding "
            "a lean right to x=2,3, or a crouch wall above y=0 swings), guaranteeing NO cubes overlap those beats/lanes.\n"
            "- Track EACH hand's swing continuity (forehand/backhand parity, recovery, zero collisions). Choose NJS/offset.\n"
            + _VISUAL_WOW_REF +
            "\nDecide this track's ENVIRONMENT and PALETTE now (Module 7 locks them): pick one base-game "
            "environment from the menu that fits the mood, lock primary/secondary saber + scene colours from the cover, "
            "and plan the signature visual moment for Module 6.\n"
            + _ENV_REF +
            "\nReply with JSON: {\"patterns\":{\"<section>\":{\"musical_layer\":\"...\",\"vocabulary\":\"...\","
            "\"left_right_flow\":\"...\",\"density\":\"...\"}},\"wall_budget\":[{\"beat\":N,\"duration\":N,\"reason\":\"...\"}],"
            "\"motif_catalog\":[{\"name\":\"...\",\"when\":\"...\",\"desc\":\"...\"}],"
            "\"njs\":N,\"offset\":N,\"environment\":\"...\",\"palette\":{...},\"signature_moment\":\"...\","
            "\"overall_flow_notes\":\"...\"}."
        ),
        2: (
            "MODULE 3 - PURE GAMEPLAY PASS 1: CUBES, ARCS, CHAINS & WALLS\n"
            "FOCUS 100% ON GAMEPLAY ONLY — DO NOT author lighting events or Noodle customEvents/decor yet!\n"
            "Write the COMPLETE playable V3 gameplay layer across the entire track: colorNotes, sliders, burstSliders, "
            "obstacles, and bombNotes.\n"
            "- Lock every note's beat `b` to real audible hits & spectrogram transients from Module 1.\n"
            "- Put meaning AND physical movement into every cube: reflect pitch contour in y (0..2), stereo/call-response "
            "& body weight shifts across ALL 4 lanes (x=0..3, deliberately moving left/right between x=0,1 and x=2,3, "
            "wide doubles x=0+3, crossovers, diagonal climbs — NEVER static center x=1,2 wrist-waving!), and musical "
            "phrasing in cut directions (d=0..8). Never pad empty beats with filler cubes to reach Target NPS.\n"
            "- Walls (`obstacles`): strictly follow your sparse Module 2 wall_budget. Keep playable walls OUTSIDE any "
            "colorNote/slider/burstSlider beat window [b, b+d] & occupied cells (x..x+w-1, y..y+h-1), with >=1.0 beat "
            "clear sightline before and after.\n"
            "Reply with JSON: {\"gameplay\":{\"colorNotes\":[...],\"bombNotes\":[...],\"obstacles\":[...],"
            "\"sliders\":[...],\"burstSliders\":[...]},\"note_count\":N,\"wall_count\":N}."
        ),
        3: (
            "MODULE 4 - PURE GAMEPLAY PASS 2: MEANINGFULNESS, ANTI-FILLER & WALL-SAFETY AUDIT\n"
            "This is your dedicated second gameplay refinement pass — still NO lighting or Noodle decor yet!\n"
            "Critically audit EVERY beat of your Module 3 gameplay arrays:\n"
            "  1. Meaning & Anti-Filler Audit: remove or rewrite any generic/repetitive cubes that were padded just to "
            "inflate NPS without matching an audible musical event. Sharpen rhythm sync to the 4s spectrograms, "
            "enhance contrast between verses and drops, and make sure pauses/breaths feel intentional.\n"
            "  2. Anti-Static Spatial & Movement Audit (CRITICAL): scan every 8-bar section — if notes stay clustered "
            "in center lanes (x=1,2) or flat y=0 without lateral weight shifts, rewrite those phrases to use x=0 and x=3, "
            "left<->right lane travel, vertical y=0..2 phrasing, crossovers, and sweeping arcs so the player actually moves!\n"
            "  3. Wall Audit (CRITICAL): inspect EVERY obstacle `{b,x,y,d,w,h}` against EVERY colorNote/slider/burstSlider/bomb. "
            "Delete any unmotivated/spammy walls, AND fix/remove ANY wall whose [b, b+d] and (x, y) footprint touches "
            "or obscures a playable cube! Zero cubes inside walls.\n"
            "  4. Hand Parity & Playability Audit: trace c=0 and c=1 independently from start to finish — fix every "
            "uncomfortable double-down/reset, same-cell collision, impossible angle snap, or unreadable slider.\n"
            "Emit the LOCKED, REFINED GAMEPLAY LAYER as JSON: "
            "{\"gameplay\":{\"colorNotes\":[...],\"bombNotes\":[...],\"obstacles\":[...],"
            "\"sliders\":[...],\"burstSliders\":[...]},\"fixes_applied\":\"...\",\"note_count\":N,\"wall_count\":N}."
        ),
        4: (
            "MODULE 5 - CHROMA LIGHTING CHOREOGRAPHY (VISUAL PASS 1)\n"
            + _ENV_REF +
            _CHROMA_EFFECTS_REF +
            "\nNow, built around your LOCKED Module 4 gameplay, author the complete Chroma LIGHTING SHOW:\n"
            "- Author `basicBeatmapEvents` (300+ musical events across the track) + `colorBoostBeatmapEvents` + "
            "per-`lightID` accents on drops/hits, gradients (`easing`/`lerpType`), ring spin/zoom, and laser motion.\n"
            "- Author per-note/obstacle Chroma `customData.color` overrides (subtle section/accent tints matching your palette) "
            "keyed by note/obstacle beat or section.\n"
            "Reply with JSON: {\"environment\":\"...\",\"palette_final\":{...},\"basicBeatmapEvents\":[...],"
            "\"colorBoostBeatmapEvents\":[...],\"note_color_rules\":[...],\"light_motifs\":\"...\"}."
        ),
        5: (
            "MODULE 6 - NOODLE DECOR & SIGNATURE VISUALS (VISUAL PASS 2)\n"
            + _NOODLE_REF +
            _NOODLE_EFFECTS_REF +
            "\nNow author the Noodle Extensions layer around your LOCKED Module 4 gameplay and Module 5 lighting:\n"
            "- Author `customData.environment` (custom geometry props, materials, `ILightWithId` reactive decor placed "
            "BEHIND/AROUND the playfield so nothing clips playable cubes), `customEvents` (`AnimateTrack`, "
            "`AssignPathAnimation`, `AssignTrackParent`), and optional `fakeColorNotes`/`fakeObstacles` strictly outside "
            "the 4x3 grid (`x <= -2` or `x >= 5` or `y >= 4`, `uninteractable: true`).\n"
            "- Deliver the unforgettable SIGNATURE VISUAL MOMENT you planned in Module 2 without hurting note readability.\n"
            "Reply with JSON: {\"environment_decor\":[...],\"materials\":{...},\"customEvents\":[...],"
            "\"fakeColorNotes\":[...],\"fakeObstacles\":[...],\"note_track_assignments\":[...]}."
        ),
        6: (
            "MODULE 7 - MASTER SELF-CRITIQUE & FINAL CONSOLIDATION\n"
            + _COMPAT_REF +
            "Consolidate your LOCKED Module 4 gameplay (`colorNotes`, `bombNotes`, `obstacles`, `sliders`, `burstSliders`), "
            "Module 5 Chroma lighting (`basicBeatmapEvents`, `colorBoostBeatmapEvents`, note colors), and Module 6 Noodle "
            "decor (`customData.environment`, `materials`, `customEvents`, `fake*`).\n"
            "Final strict verification before emitting:\n"
            "  - Zero cubes inside walls (no colorNote/slider/burstSlider overlapping any obstacle's [b, b+d] & x/y).\n"
            "  - Zero same-cell collisions, clean hand parity, and sparse/musical walls.\n"
            "  - Info colour schemes use OBJECT-form {\"r\",\"g\",\"b\",\"a\"} — never arrays; all Chroma/Noodle keys are camelCase.\n"
            "  - Lighting runs across the full track (not empty or single event).\n"
            "Emit THE FINAL PLAYABLE RELEASE as ONE JSON object:\n"
            '{"info":{<Info.dat incl. environmentName, beatsPerMinute, coverImageFilename, '
            'difficultyBeatmapSets, and customData:{"capabilities":["Chroma","Noodle Extensions"]}; '
            'saberColors/sceneColors at top level>},'
            '"design_doc":"short production summary incl. gameplay phrasing & signature visual moment",'
            '"difficulty_ExpertPlus":{<the complete final V3 .dat (version 3.3.0, with colorNotes, bombNotes, obstacles, '
            'sliders, burstSliders, basicBeatmapEvents, colorBoostBeatmapEvents, plus customData:{"environment":[...],'
            '"materials":{...},"customEvents":[...],"fakeColorNotes":[],...}; camelCase Chroma+Noodle keys only)>}}.'
        ),
    }[module_idx]

    return ctx + "\n\n" + body + _master_task(difficulty, nps)


def master_turn_texts(meta: TrackMeta, album, audio_path: Path | None,
                      difficulty: str, nps: float) -> list[str]:
    """Return the 5 module prompt strings for one track (one chat = 5 messages)."""
    return [_master_turn_text(meta, album, audio_path, difficulty, nps, i)
            for i in range(len(MASTER_MODULES))]


def master_final_json(obj: dict) -> dict:
    """Normalize the module-5 consolidated reply into (info, data) for packaging."""
    info = obj.get("info") or {}
    dat = obj.get("difficulty_ExpertPlus") or obj.get("difficulty") or {}
    return {"info": info, "difficulty_ExpertPlus": dat}

