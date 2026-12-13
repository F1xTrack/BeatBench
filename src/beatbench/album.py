"""Album / chain context for batch ("DJ") map generation.

The tool stays one-prompt-per-track, but a whole chain of tracks shares a living
"album context": a model-generated brief at the start, a compact per-track
fingerprint after each finished track, and (when fingerprints overflow the token
budget) a model distillation into a shorter digest. The assembled context is
injected into every track's Info + difficulty prompts by :mod:`beatbench.runner.prompts`,
so both the live API flow and the manual web-UI (replay) flow see it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .runner.client import ModelClient, extract_json
from .types import TrackMeta

# A generation session already runs at 200k+ tokens, so a handful of rich per-track
# fingerprints is noise. The cap is only a runaway guard, not a creative constraint:
# 32k tokens is ~128k chars, far more than 8 detailed fingerprints ever need.
DEFAULT_MAX_CONTEXT_TOKENS = 32000
_ALBUM_VERSION = 1


@dataclass
class TrackFingerprint:
    title: str = ""
    text: str = ""
    at: str = ""


@dataclass
class Album:
    name: str = ""
    artist: str = ""
    notes: str = ""                      # curator seed: album concept + track list
    brief: str = ""                      # model-generated album brief
    fingerprints: list[TrackFingerprint] = field(default_factory=list)
    digest: str = ""                     # model-compressed shared digest
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    path: Path | None = None
    created_at: str = ""
    updated_at: str = ""

    # ---- persistence ---------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "album_version": _ALBUM_VERSION,
            "name": self.name,
            "artist": self.artist,
            "notes": self.notes,
            "brief": self.brief,
            "digest": self.digest,
            "max_context_tokens": self.max_context_tokens,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "tracks": [
                {"title": fp.title, "text": fp.text, "at": fp.at}
                for fp in self.fingerprints
            ],
        }

    @classmethod
    def from_dict(cls, data: dict, path: Path | None = None) -> "Album":
        return cls(
            name=data.get("name", ""),
            artist=data.get("artist", ""),
            notes=data.get("notes", ""),
            brief=data.get("brief", ""),
            digest=data.get("digest", ""),
            max_context_tokens=int(data.get("max_context_tokens", DEFAULT_MAX_CONTEXT_TOKENS)),
            path=path,
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            fingerprints=[
                TrackFingerprint(title=t.get("title", ""), text=t.get("text", ""), at=t.get("at", ""))
                for t in data.get("tracks", [])
            ],
        )


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load(path: Path) -> Album:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Album.from_dict(data, path=Path(path))


def save(album: Album) -> Path:
    album.updated_at = now()
    path = album.path or Path(album.name or "album").with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(album.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def new_album(name: str, artist: str = "", notes: str = "",
              path: Path | None = None, max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS) -> Album:
    ts = now()
    return Album(name=name, artist=artist, notes=notes, path=path,
                 max_context_tokens=int(max_context_tokens), created_at=ts, updated_at=ts)


# ---- token budget / context assembly ----------------------------------
def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def fingerprints_text(album: Album) -> str:
    if not album.fingerprints:
        return ""
    lines = ["Signatures / fingerprints of tracks already mapped in this album (in order):"]
    for fp in album.fingerprints:
        title = f" — {fp.title}" if fp.title else ""
        lines.append(f"- Track{title}: {fp.text.strip()}")
    return "\n".join(lines)


def _body_limit(album: Album, reserved: int = 0) -> int:
    return max(1, album.max_context_tokens - reserved)


def shared_context(album: Album) -> str:
    """Assemble the pure context block injected into track prompts.

    Never calls a model. If fingerprints fit the budget they are included
    verbatim; otherwise the (already generated) digest is used — so reflection
    should keep the digest fresh via :func:`maybe_digest`.
    """
    parts: list[str] = []
    if album.brief.strip():
        parts.append(f"ALBUM BRIEF ({album.name}):\n{album.brief.strip()}")
    budget = _body_limit(album, reserved=_tokens("ALBUM BRIEF: " + album.brief) if album.brief else 0)
    fps = fingerprints_text(album)
    digest = album.digest.strip()
    if fps and _tokens(fps) <= budget:
        parts.append(fps)
    elif digest:
        parts.append(f"DISTILLED ALBUM DIGEST (covers earlier tracks):\n{digest}")
    return "\n\n".join(parts)


def needs_digest(album: Album) -> bool:
    """True when fingerprints alone overflow the budget and there is no fresh digest."""
    budget = _body_limit(album)
    fps = fingerprints_text(album)
    if not fps:
        return False
    if _tokens(fps) <= budget:
        # Fingerprints already fit; a stale digest should not shadow them.
        if album.digest:
            return False
        return False
    return True


# ---- prompt builders ---------------------------------------------------
_BRIEF_SYSTEM = (
    "You are the creative director for a Beat Saber map album. Keep every track "
    "cohesive while letting each song keep its own character. Reply with EXACTLY ONE "
    "JSON object and nothing else.\n"
)


def build_brief_messages(album: Album) -> list[dict]:
    user = (
        f"Design the shared brief for the Beat Saber album '{album.name}'"
        + (f" by {album.artist}" if album.artist else "")
        + ".\n"
        + "Album concept / notes:\n"
        + (album.notes.strip() or "(no notes supplied)")
        + "\n\nProduce a compact but rich JSON brief with keys:\n"
        + json.dumps({
            "pitch": "1-2 sentence album concept and emotional arc across tracks",
            "palette": "shared visual identity: temperature, contrast, any recurring accent color; how primary/secondary saber + scene colors should relate album-wide while staying track-appropriate",
            "environment_strategy": "how Base environments should be chosen for variety vs. cohesion across fading/energetic/quiet tracks",
            "musical_thread": "recurring musical language, motif use, how section energy expands/contracts, how lighting language should carry across tracks",
            "consistency_rules": "3-6 short hard rules the mapper must follow every track to keep the album one whole",
        }, ensure_ascii=False)
        + "\nEach value is concise prose (no markdown). Do not invent track-specific "
          "details the notes do not imply; stay at album level.",
    )
    return [
        {"role": "system", "content": _BRIEF_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_fingerprint_messages(album: Album, meta: TrackMeta, info: dict,
                               difficulties: dict, cover_path: Path | None,
                               audio_path: Path) -> list[dict]:
    """Render a compact 'fingerprint' of one finished track to fold into the album."""
    from .prompts import _audio_part, _context_text
    user_content: list[dict] = [_audio_part(audio_path)]
    if cover_path is not None:
        from .prompts import _cover_part
        cover = _cover_part(cover_path)
        if cover is not None:
            user_content.append(cover)

    info_text = json.dumps(info, ensure_ascii=False, indent=1)
    diffs = "\n".join(
        f"--- {name} ---\n" + json.dumps(dat, ensure_ascii=False)
        for name, dat in difficulties.items()
    )
    existing = shared_context(album)
    prompt = (
        _context_text(meta)
        + "\n\nAlbum context already established:\n"
        + (existing or "(this is the first track; the brief may be empty)")
        + "\n\nHere is the PRODUCED map for this track (Info.dat + difficulty files):\n"
        + info_text + "\n" + diffs
        + "\n\nWrite a rich, well-organized JSON fingerprint so the NEXT track stays cohesive with this one. "
          "Do not compress it: include the concrete numbers (note count, NPS, beat ranges, prop IDs, "
          "material names, section timings) that let the next track echo or deliberately avoid this one. "
          "Keys (prose per key, no markdown):\n"
        + json.dumps({
            "track": "title of this track",
            "identity": "what this track establishes tonally / musically",
            "palette_used": "exact saber + scene colors with their values and the mood they create",
            "environment_used": "environment chosen and why",
            "motifs_patterns": "every recurring pattern / motif / light language introduced that later tracks may echo, with IDs and placements",
            "energy_shape": "how this track's density/lighting energy rises and falls, with note counts, NPS and section timings",
            "carry_to_next": "the strongest things the next track should remember from this one, and what it must not repeat",
        }, ensure_ascii=False)
        + "\nReturn ONLY the JSON object; completeness over brevity, no markdown.",
    )
    user_content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": _BRIEF_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def build_digest_messages(album: Album) -> list[dict]:
    fps = fingerprints_text(album)
    user = (
        f"Condense the album '{album.name}' brief and these per-track fingerprints into "
        "one shorter shared digest (still JSON with a single 'digest' string), keeping every "
        "distinct palette decision, environment choice, recurring motif and carry-to-next "
        "idea, but removing redundancy.\n"
        "Brief:\n" + (album.brief.strip() or "(none)") +
        "\n\nFingerprints:\n" + fps +
        "\n\nReply with EXACTLY ONE JSON object of the form {\"digest\": \"...\"} and nothing else.",
    )
    return [
        {"role": "system", "content": _BRIEF_SYSTEM},
        {"role": "user", "content": user},
    ]


def _album_call(client: ModelClient, messages: list[dict],
                reasoning_effort: str | None = None) -> dict:
    reply = client.chat(messages, response_format=None, reasoning_effort=reasoning_effort)
    return extract_json(reply.content)


def generate_brief(album: Album, endpoint: str, key: str, model: str,
                   reasoning_effort: str | None = None, timeout: float = 300) -> Album:
    if not album.name:
        raise ValueError("album needs a name before generating a brief")
    client = ModelClient(endpoint, key, model, timeout=timeout)
    out = _album_call(client, build_brief_messages(album), reasoning_effort=reasoning_effort)
    album.brief = out.get("pitch") or out.get("brief") or album.brief
    # Merge rich, non-empty keys into the stored brief as readable prose.
    extra = {k: v for k, v in out.items()
             if k not in ("pitch", "brief") and isinstance(v, str) and v.strip()}
    album.brief = _render_brief(album.brief, extra)
    return album


def _render_brief(pitch: str, extra: dict) -> str:
    lines = [pitch.strip()]
    labels = {
        "palette": "Palette",
        "environment_strategy": "Environment strategy",
        "musical_thread": "Musical thread",
        "consistency_rules": "Consistency rules",
    }
    for key, label in labels.items():
        if extra.get(key, "").strip():
            lines.append(f"{label}: {extra[key].strip()}")
    return "\n".join(lines).strip() or pitch.strip()


def generate_fingerprint(album: Album, meta: TrackMeta, info: dict, difficulties: dict,
                         cover_path: Path | None, audio_path: Path, endpoint: str, key: str,
                         model: str, reasoning_effort: str | None = None, timeout: float = 300) -> Album:
    client = ModelClient(endpoint, key, model, timeout=timeout)
    messages = build_fingerprint_messages(album, meta, info, difficulties, cover_path, audio_path)
    out = _album_call(client, messages, reasoning_effort=reasoning_effort)
    title = out.get("track") or meta.title
    text = _render_fingerprint(out)
    # Replace a fingerprint for the same track title if re-run.
    album.fingerprints = [fp for fp in album.fingerprints if (fp.title or "").lower() != (title or "").lower()]
    album.fingerprints.append(TrackFingerprint(title=title, text=text, at=now()))
    return album


def _render_fingerprint(out: dict) -> str:
    bits = []
    pairs = [
        ("identity", "Identity"),
        ("palette_used", "Palette used"),
        ("environment_used", "Environment"),
        ("motifs_patterns", "Motifs/patterns"),
        ("energy_shape", "Energy shape"),
        ("carry_to_next", "Carry to next"),
    ]
    for key, label in pairs:
        val = out.get(key)
        if isinstance(val, str) and val.strip():
            bits.append(f"{label}: {val.strip()}")
        elif isinstance(val, list):
            bits.append(f"{label}: " + "; ".join(str(x) for x in val))
    return "\n".join(bits) or (out.get("text") or "")


def generate_digest(album: Album, endpoint: str, key: str, model: str,
                    reasoning_effort: str | None = None, timeout: float = 300) -> Album:
    client = ModelClient(endpoint, key, model, timeout=timeout)
    out = _album_call(client, build_digest_messages(album), reasoning_effort=reasoning_effort)
    album.digest = out.get("digest") or out.get("text") or album.digest
    return album


def maybe_digest(album: Album, endpoint: str, key: str, model: str,
                 reasoning_effort: str | None = None, timeout: float = 300) -> Album:
    """After adding a fingerprint, compress to a digest when over budget."""
    if needs_digest(album):
        return generate_digest(album, endpoint, key, model, reasoning_effort=reasoning_effort, timeout=timeout)
    return album
