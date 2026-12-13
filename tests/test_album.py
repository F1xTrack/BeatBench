"""Album/chain context tests: persistence, assembled context, digest policy, and prompt injection."""
from __future__ import annotations

import json
from pathlib import Path

from beatbench.album import (
    Album,
    TrackFingerprint,
    fingerprints_text,
    load,
    new_album,
    save,
    shared_context,
    needs_digest,
    generate_digest,  # noqa: F401  (import check)
    generate_brief,   # noqa: F401
    generate_fingerprint,  # noqa: F401
    _render_fingerprint,
)
from beatbench.types import TrackMeta
from beatbench.runner.prompts import build_info_messages, build_difficulty_messages

SABER = {"left": [255, 80, 80], "right": [40, 120, 255]}


def _album(tmp_path: Path) -> Album:
    alb = new_album("Neon", artist="mzlff", notes="cyber neon night", path=tmp_path / "a.json",
                    max_context_tokens=2000)
    alb.brief = "ALBUM BRIEF TEXT"
    save(alb)
    return alb


def test_save_load_roundtrip(tmp_path):
    alb = _album(tmp_path)
    alb.fingerprints.append(TrackFingerprint(title="T1", text="fingerprint one", at="2026"))
    save(alb)
    again = load(tmp_path / "a.json")
    assert again.name == "Neon"
    assert again.artist == "mzlff"
    assert again.brief == "ALBUM BRIEF TEXT"
    assert again.fingerprints[0].title == "T1"


def test_shared_context_has_brief_and_fingerprints(tmp_path):
    alb = _album(tmp_path)
    alb.fingerprints.append(TrackFingerprint(title="T1", text="fingerprint one", at="x"))
    ctx = shared_context(alb)
    assert "ALBUM BRIEF TEXT" in ctx
    assert "fingerprint one" in ctx
    # Fingerprints fit within the default budget, digest not shadowing.
    assert "DISTILLED ALBUM DIGEST" not in ctx


def test_no_album_returns_text_unchanged(tmp_path):
    import numpy as np
    import soundfile as sf
    audio = tmp_path / "track.wav"
    sf.write(audio, np.zeros(2000, dtype="float32"), 44100, format="WAV")
    # Just check the helper semantics via difficulty builder with an album.
    info = {"songName": "T", "beatsPerMinute": 120.0, "difficultyBeatmapSets": []}
    msgs = build_difficulty_messages(TrackMeta(title="T", author="A", difficulties=["ExpertPlus"]),
                                     info, "ExpertPlus", None, audio, album=None)
    text = _user_text(msgs)
    assert "SHARED ALBUM CONTEXT" not in text


def test_prompt_injection_with_album(tmp_path):
    import numpy as np
    import soundfile as sf
    audio = tmp_path / "track.wav"
    sf.write(audio, np.zeros(2000, dtype="float32"), 44100, format="WAV")
    info = {"songName": "T", "beatsPerMinute": 120.0, "difficultyBeatmapSets": []}
    meta = TrackMeta(title="T", author="A", difficulties=["ExpertPlus"])
    msgs = build_info_messages(meta, None, audio, album=_album(tmp_path))
    text = _user_text(msgs)
    assert "SHARED ALBUM CONTEXT" in text
    assert "ALBUM BRIEF TEXT" in text


def test_digest_fallback_when_fingerprints_overflow():
    alb = Album(name="X", brief="b", max_context_tokens=20)  # tiny budget
    alb.fingerprints.append(TrackFingerprint(title="T1", text="z" * 500, at="x"))
    alb.digest = "COMPRESSED DIGEST"
    ctx = shared_context(alb)
    assert "DISTILLED ALBUM DIGEST" in ctx
    assert "COMPRESSED DIGEST" in ctx


def test_needs_digest():
    small = Album(name="X", brief="b", max_context_tokens=2000)
    small.fingerprints.append(TrackFingerprint(title="T1", text="short", at="x"))
    assert needs_digest(small) is False

    big = Album(name="X", brief="b", max_context_tokens=20)
    big.fingerprints.append(TrackFingerprint(title="T1", text="z" * 500, at="x"))
    assert needs_digest(big) is True


def test_render_fingerprint_fields():
    out = {"track": "T", "identity": "id", "palette_used": "pal",
           "environment_used": "env", "motifs_patterns": ["a", "b"],
           "energy_shape": "shape", "carry_to_next": "carry"}
    text = _render_fingerprint(out)
    assert "Identity: id" in text
    assert "Palette used: pal" in text
    assert "Environment: env" in text
    assert "a; b" in text  # list motif collapsed


def test_fingerprints_text_lists_tracks():
    alb = Album(name="X")
    alb.fingerprints.append(TrackFingerprint(title="T2", text="fp", at="x"))
    out = fingerprints_text(alb)
    assert "T2" in out
    assert "fp" in out


def _user_text(messages):
    parts = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            parts.extend(p.get("text", "") for p in content if p.get("type") == "text")
        elif isinstance(content, str):
            parts.append(content)
    return "\n".join(parts)
