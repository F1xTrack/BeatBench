"""BeatBench experimental-v7.0 scoring engine.

Self-contained, model-blind offline evaluation engine designed to reward real
mapping craft (musical phrasing, ergonomic Beat Saber flow, structural motif
development, dynamic breathing, readability, and authored lighting/staging)
while rejecting both BeatSage-style random onset slop and rigid template loops.

Can be used in two ways:
1. Inside BeatBench as a drop-in module via ``assess_package_v7(pkg, ...)``.
2. As a standalone CLI to score a ZIP, map folder, or directory tree of ZIPs:
       python scoring_v7.py results/ --csv v7_metrics.csv --with-slop-baseline
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import csv
import ctypes
import ctypes.util
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import sys
import tempfile
from typing import Any
import zipfile

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, resample_poly, stft

# ---------------------------------------------------------------------------
# Version, frozen weights & engineering hypotheses (model-blind, disclosed)
# ---------------------------------------------------------------------------

VERSION = "experimental-v7.1"

# Primary BeatBench v7 weights include staging/lighting because BeatBench
# evaluates complete map authoring, not bare note placement.
WEIGHTS: dict[str, float] = {
    "presentation_staging": 0.30,
    "musicality": 0.20,
    "motif_development": 0.18,
    "choreography_flow": 0.15,
    "structure_dynamics": 0.13,
    "readability": 0.04,
}

GAMEPLAY_AXES: tuple[str, ...] = (
    "musicality",
    "choreography_flow",
    "motif_development",
    "structure_dynamics",
    "readability",
)


def _renormalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        return {k: 0.0 for k in weights}
    return {k: v / total for k, v in weights.items()}


GAMEPLAY_WEIGHTS: dict[str, float] = _renormalize(
    {k: WEIGHTS[k] for k in GAMEPLAY_AXES}
)

PARAMETERS: dict[str, Any] = {
    "max_audio_seconds": 600.0,
    "section_seconds": 4.0,
    "onset_refractory_frames": 3,         # ~30 ms at 22050 Hz / hop 220
    "attack_tolerance_seconds": 0.05,     # 50 ms timing window
    "tight_tolerance_seconds": 0.025,     # 25 ms pro-tight timing window
    "light_tolerance_seconds": 0.05,      # 50 ms light-to-onset alignment (was 100ms)
    "null_shifts": 64,
    "motif_null_shuffles": 48,
    "density_null_shuffles": 64,
    "fast_parity_seconds": 0.65,
    "awkward_twist_seconds": 0.45,
    "comfortable_hand_speed_cells_s": 7.5,
    "inversion_grace_fraction": 0.20,     # allow rare stylized inverted swings
    "minimum_geometry_support": 0.80,
    "density_tolerance": 0.25,
    "cap_max_fast_parity_breaks": 32.0,   # strict 0-100 ceiling under v7.1 headroom
    "pervasive_parity_break_ratio": 0.35,
    "cap_max_major_unmapped": 28.0,
    "major_unmapped_ratio": 0.50,
    "off_beat_musicality_ceiling": 0.32,
    "gamma_musicality": 1.25,
    "gamma_flow": 1.30,
    "gamma_motif": 1.20,
    "gamma_structure": 1.20,
    "gamma_readability": 1.25,
    "gamma_presentation": 1.25,
    "seed_timing": 1138,
    "seed_density": 5105,
}

try:
    CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
except OSError:
    CODE_SHA256 = "unavailable"

# Beat Saber cut direction -> angle in degrees (standard Cartesian: 0=right, 90=up)
_ANGLES: dict[int, float] = {
    0: 90.0,   # Up
    1: 270.0,  # Down
    2: 180.0,  # Left
    3: 0.0,    # Right
    4: 135.0,  # Up-Left
    5: 45.0,   # Up-Right
    6: 225.0,  # Down-Left
    7: 315.0,  # Down-Right
}


# ---------------------------------------------------------------------------
# Generic helpers & V2/V3 map normalization
# ---------------------------------------------------------------------------

def _clip(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(np.clip(value, lo, hi))


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _axis_result(
    score_0_1: float | None,
    evidence: dict[str, Any],
    limitations: tuple[str, ...] | list[str] = (),
    confidence: str = "limited",
) -> dict[str, Any]:
    if score_0_1 is None or not math.isfinite(score_0_1):
        return {
            "score": None,
            "raw_proxy_0_1": None,
            "confidence": "unavailable",
            "evidence": evidence,
            "limitations": list(limitations),
        }
    clipped = _clip(score_0_1)
    return {
        "score": round(clipped * 100.0, 2),
        "raw_proxy_0_1": round(clipped, 6),
        "confidence": confidence,
        "evidence": evidence,
        "limitations": list(limitations),
    }


def geometric_score(
    axes: dict[str, dict[str, Any]],
    weights: dict[str, float] = WEIGHTS,
) -> float | None:
    """Weighted geometric mean on 0-100 scale. Never renormalizes missing axes."""
    values = [axes.get(name, {}).get("score") for name in weights]
    if any(v is None for v in values):
        return None
    if any(v <= 0 for v in values):
        return 0.0
    log_sum = sum(
        weights[name] * math.log(axes[name]["score"] / 100.0)
        for name in weights
    )
    return float(math.exp(log_sum) * 100.0)


def _distances(times: np.ndarray, targets: np.ndarray) -> np.ndarray | None:
    times = np.asarray(times, dtype=float)
    targets = np.asarray(targets, dtype=float)
    if len(targets) == 0 or len(times) == 0:
        return None
    idx = np.searchsorted(targets, times)
    left = targets[np.clip(idx - 1, 0, len(targets) - 1)]
    right = targets[np.clip(idx, 0, len(targets) - 1)]
    return np.minimum(np.abs(times - left), np.abs(times - right))


class BeatClock:
    """Integrate official V3 bpmEvents accurately without altering editor data."""

    def __init__(self, bpm: float, events: list[dict[str, Any]] | None = None):
        if not _finite(bpm) or bpm <= 0:
            raise ValueError(f"Invalid base BPM: {bpm!r}")
        changes: dict[float, float] = {0.0: float(bpm)}
        for event in events or []:
            beat = float(event["b"])
            rate = float(event["m"])
            if not math.isfinite(beat) or beat < 0 or not math.isfinite(rate) or rate <= 0:
                raise ValueError("Invalid official V3 BPM event")
            changes[beat] = rate
        self.beats = sorted(changes)
        self.rates = [changes[b] for b in self.beats]
        self.times = [0.0]
        for idx in range(1, len(self.beats)):
            dt = (self.beats[idx] - self.beats[idx - 1]) * 60.0 / self.rates[idx - 1]
            self.times.append(self.times[-1] + dt)

    def seconds(self, beat: float) -> float:
        idx = max(0, bisect_right(self.beats, beat) - 1)
        return self.times[idx] + (beat - self.beats[idx]) * 60.0 / self.rates[idx]

    def bpm_at(self, beat: float) -> float:
        idx = max(0, bisect_right(self.beats, beat) - 1)
        return self.rates[idx]


def normalize_beatmap(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize V2 beatmap JSON into a V3-compatible dict without mutating input."""
    version = str(data.get("version", data.get("_version", "")))
    if version.startswith("3.") or "colorNotes" in data:
        return data
    if not version.startswith("2.") and "_notes" not in data:
        raise ValueError(f"Unsupported beatmap version: {version!r}")
    notes = data.get("_notes", []) or []
    return {
        "version": "3.0.0",
        "sourceVersion": version or "2.0.0",
        "bpmEvents": [],
        "colorNotes": [
            {
                "b": float(n["_time"]),
                "x": int(n["_lineIndex"]),
                "y": int(n["_lineLayer"]),
                "c": int(n["_type"]),
                "d": int(n["_cutDirection"]),
                "a": 0,
                "customData": n.get("_customData", {}) or {},
            }
            for n in notes
            if n.get("_type") in (0, 1)
        ],
        "bombNotes": [
            {
                "b": float(n["_time"]),
                "x": int(n["_lineIndex"]),
                "y": int(n["_lineLayer"]),
            }
            for n in notes
            if n.get("_type") == 3
        ],
        "obstacles": [
            {
                "b": float(o["_time"]),
                "x": int(o["_lineIndex"]),
                "y": 0 if int(o.get("_type", 0)) == 0 else 2,
                "d": float(o.get("_duration", 0.0)),
                "w": int(o.get("_width", 1)),
                "h": 5 if int(o.get("_type", 0)) == 0 else 3,
                "customData": o.get("_customData", {}) or {},
            }
            for o in (data.get("_obstacles", []) or [])
        ],
        "sliders": [],
        "burstSliders": [],
        "basicBeatmapEvents": [
            {
                "b": float(e["_time"]),
                "et": int(e["_type"]),
                "i": int(e["_value"]),
                "f": float(e.get("_floatValue", 1.0)),
                "customData": e.get("_customData", {}) or {},
            }
            for e in (data.get("_events", []) or [])
        ],
        "lightColorEventBoxGroups": [],
        "lightRotationEventBoxGroups": [],
        "lightTranslationEventBoxGroups": [],
        "customData": data.get("_customData", {}) or {},
        "_BPMChanges": data.get("_BPMChanges", []) or [],
    }


def _cell_key(item: dict[str, Any]) -> tuple[float, int | None, int | None, int | None]:
    return (round(float(item.get("b", 0.0)), 4), item.get("c"), item.get("x"), item.get("y"))


def discrete_hits(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Conservative discrete projection of V3 colorNotes, arcs (heads) and chains (slices)."""
    hits = [dict(note) for note in (data.get("colorNotes", []) or [])]
    existing = {_cell_key(note) for note in hits}

    for idx, arc in enumerate(data.get("sliders", []) or []):
        try:
            head = {
                "b": float(arc["b"]),
                "x": int(arc["x"]),
                "y": int(arc["y"]),
                "c": int(arc["c"]),
                "d": int(arc.get("d", 8)),
                "a": 0,
                "_arc_head": True,
                "_arc_index": idx,
            }
        except (KeyError, TypeError, ValueError):
            continue
        if _cell_key(head) not in existing:
            existing.add(_cell_key(head))
            hits.append(head)

    for c_idx, chain in enumerate(data.get("burstSliders", []) or []):
        try:
            count = max(1, int(chain["sc"]))
            start, end = float(chain["b"]), float(chain["tb"])
            sx, sy = float(chain["x"]), float(chain["y"])
            tx, ty = float(chain["tx"]), float(chain["ty"])
            color, direction = int(chain["c"]), int(chain.get("d", 8))
        except (KeyError, TypeError, ValueError):
            continue
        for s_idx in range(count):
            ratio = s_idx / max(1, count - 1)
            hit = {
                "b": start + (end - start) * ratio,
                "x": round(sx + (tx - sx) * ratio),
                "y": round(sy + (ty - sy) * ratio),
                "c": color,
                "d": direction if s_idx == 0 else 8,
                "a": 0,
                "_chain_slice": True,
                "_chain_index": c_idx,
                "_chain_slice_index": s_idx,
            }
            if _cell_key(hit) not in existing:
                existing.add(_cell_key(hit))
                hits.append(hit)
    return hits


def _geometry_is_unknown(note: dict[str, Any]) -> bool:
    """Only custom position/animation mods make spatial geometry unknown.

    Native V3 note angle offset ``a`` is supported directly in angle math.
    """
    custom = note.get("customData") or {}
    return bool(
        custom.get("animation")
        or custom.get("_animation")
        or any(
            key in custom
            for key in ("position", "_position", "coordinates", "_positionOverride")
        )
    )


def _note_angle_deg(note: dict[str, Any]) -> float | None:
    d = note.get("d")
    if d not in _ANGLES:
        return None
    offset = float(note.get("a", 0) or 0)
    # In Beat Saber V3, positive angle offset rotates counter-clockwise
    return (_ANGLES[d] + offset) % 360.0


# ---------------------------------------------------------------------------
# Robust audio decoding (fixes OGG header vs decoded-frames mismatch!)
# ---------------------------------------------------------------------------

def _read_audio_ctypes_sndfile(path: Path, max_seconds: float) -> tuple[np.ndarray, int]:
    """Fallback OGG/WAV/FLAC reader via system libsndfile when soundfile pkg is absent."""
    lib_name = ctypes.util.find_library("sndfile") or "libsndfile.so.1"
    libsf = ctypes.CDLL(lib_name)

    class _SF_INFO(ctypes.Structure):
        _fields_ = [
            ("frames", ctypes.c_int64),
            ("samplerate", ctypes.c_int),
            ("channels", ctypes.c_int),
            ("format", ctypes.c_int),
            ("sections", ctypes.c_int),
            ("seekable", ctypes.c_int),
        ]

    libsf.sf_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(_SF_INFO)]
    libsf.sf_open.restype = ctypes.c_void_p
    libsf.sf_readf_float.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
    ]
    libsf.sf_readf_float.restype = ctypes.c_int64
    libsf.sf_close.argtypes = [ctypes.c_void_p]
    libsf.sf_close.restype = ctypes.c_int

    info = _SF_INFO()
    handle = libsf.sf_open(str(path).encode("utf-8"), 0x10, ctypes.byref(info))
    if not handle:
        raise OSError(f"libsndfile failed to open {path}")
    try:
        sr = int(info.samplerate)
        ch = max(1, int(info.channels))
        max_frames = int(max_seconds * sr)
        chunks: list[np.ndarray] = []
        total = 0
        chunk_frames = 65536
        buf = np.empty((chunk_frames, ch), dtype=np.float32)
        ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        while total < max_frames:
            to_read = min(chunk_frames, max_frames - total)
            n = int(libsf.sf_readf_float(handle, ptr, to_read))
            if n <= 0:
                break
            chunks.append(buf[:n].copy())
            total += n
        data = np.vstack(chunks) if chunks else np.empty((0, ch), dtype=np.float32)
        return data, sr
    finally:
        libsf.sf_close(handle)


def _decode_audio(path: Path, max_seconds: float) -> tuple[np.ndarray, int, bool]:
    """Decode audio strictly from PCM stream (never trusting faulty OGG header length).

    Returns ``(samples_2d, sample_rate, was_truncated)``.
    """
    # 1. Preferred: pysoundfile (standard BeatBench dependency)
    try:
        import soundfile as sf  # type: ignore

        with sf.SoundFile(str(path)) as stream:
            sr = int(stream.samplerate)
            max_frames = int(max_seconds * sr)
            # Read 1 extra frame to detect genuine truncation vs EOF
            samples = stream.read(max_frames + 1, dtype="float32", always_2d=True)
            truncated = len(samples) > max_frames
            if truncated:
                samples = samples[:max_frames]
            return samples, sr, truncated
    except ImportError:
        pass

    # 2. Fallback: system libsndfile via ctypes (works without extra pip packages)
    try:
        samples, sr = _read_audio_ctypes_sndfile(path, max_seconds + 0.05)
        max_frames = int(max_seconds * sr)
        truncated = len(samples) > max_frames
        if truncated:
            samples = samples[:max_frames]
        return samples, sr, truncated
    except Exception:
        pass

    # 3. Last resort: librosa
    import librosa  # type: ignore

    y, sr = librosa.load(str(path), sr=None, mono=False, duration=max_seconds + 0.05)
    if y.ndim == 1:
        samples = y[:, None].astype(np.float32)
    else:
        samples = y.T.astype(np.float32)
    max_frames = int(max_seconds * int(sr))
    truncated = len(samples) > max_frames
    if truncated:
        samples = samples[:max_frames]
    return samples, int(sr), truncated


# ---------------------------------------------------------------------------
# Audio feature extraction (HPSS + Mel/Chroma SSM + Tempo / Novelty)
# ---------------------------------------------------------------------------

def _build_mel_filterbank(
    sr: int, n_fft: int, n_mels: int = 24, fmin: float = 40.0, fmax: float = 10000.0
) -> np.ndarray:
    hz2mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(freqs)), dtype=float)
    for idx in range(n_mels):
        lo, center, hi = hz[idx], hz[idx + 1], hz[idx + 2]
        fb[idx] = np.maximum(
            0.0,
            np.minimum(
                (freqs - lo) / max(1e-9, center - lo),
                (hi - freqs) / max(1e-9, hi - center),
            ),
        )
    return fb


def _build_chroma_filterbank(
    sr: int, n_fft: int, fmin: float = 65.0, fmax: float = 4000.0
) -> np.ndarray:
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    cb = np.zeros((12, len(freqs)), dtype=float)
    for idx, freq in enumerate(freqs):
        if fmin <= freq <= fmax:
            midi = 69.0 + 12.0 * math.log2(freq / 440.0)
            cb[int(round(midi)) % 12, idx] = 1.0
    cb /= np.maximum(cb.sum(axis=1, keepdims=True), 1.0)
    return cb


def _estimate_bpm_tempogram(
    onset_curve: np.ndarray,
    fs_env: float,
    bpm_min: float = 65.0,
    bpm_max: float = 195.0,
) -> list[tuple[float, float]]:
    """Estimate dominant tempo candidates using harmonic-summed Fourier tempogram."""
    if len(onset_curve) < 50 or float(np.std(onset_curve)) < 1e-8:
        return []
    centered = onset_curve - float(np.mean(onset_curve))
    t = np.arange(len(centered), dtype=float) / fs_env
    bpms = np.arange(bpm_min, bpm_max + 0.1, 0.25)
    scores = np.zeros(len(bpms), dtype=float)
    for harmonic, weight in ((1.0, 1.0), (2.0, 0.6), (0.5, 0.3)):
        freqs = bpms / 60.0 * harmonic
        for start in range(0, len(freqs), 96):
            f_slice = freqs[start : start + 96, None]
            proj = np.abs(np.exp(-2j * np.pi * f_slice * t[None, :]) @ centered)
            scores[start : start + 96] += weight * proj
    max_score = float(scores.max())
    if max_score <= 1e-12:
        return []
    peaks, _ = find_peaks(scores, distance=8)
    ranked = sorted(peaks, key=lambda idx: scores[idx], reverse=True)[:5]
    return [(round(float(bpms[p]), 2), round(float(scores[p] / max_score), 3)) for p in ranked]


@lru_cache(maxsize=8)
def _extract_audio_features(
    path_str: str, size: int, mtime_ns: int
) -> dict[str, Any]:
    """Compute cached v7 audio features from decoded PCM (size/mtime = cache key)."""
    del size, mtime_ns
    samples, sr, truncated = _decode_audio(
        Path(path_str), float(PARAMETERS["max_audio_seconds"])
    )
    duration = len(samples) / float(sr)
    if duration <= 0.5:
        raise ValueError("Audio file is empty or too short")

    sec_len = float(PARAMETERS["section_seconds"])
    n_win = int(duration // sec_len)
    edges = np.arange(0.0, (n_win + 1) * sec_len, sec_len)

    # Windowed RMS and dBFS levels
    rms = np.array(
        [
            math.sqrt(
                float(
                    np.mean(
                        samples[int(a * sr) : min(len(samples), int(b * sr))] ** 2
                    )
                )
            )
            for a, b in zip(edges[:-1], edges[1:])
        ],
        dtype=float,
    )
    levels = 20.0 * np.log10(np.maximum(rms, 1e-12))
    silence_thresh = max(-70.0, float(np.max(levels)) - 40.0) if len(levels) else -70.0
    audible = levels >= silence_thresh

    # Resample mono to 22050 Hz for consistent STFT resolution (~10 ms hop)
    mono = samples.mean(axis=1)
    target_sr = 22050
    divisor = math.gcd(sr, target_sr)
    mono22 = resample_poly(mono, target_sr // divisor, sr // divisor)
    hop = 220
    n_fft = 1024
    freqs, frame_times, Z = stft(
        mono22,
        fs=target_sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Z)

    # Harmonic-Percussive Source Separation (HPSS) via median filters
    # Allows musicality to hear soft vocals/synths alongside crisp drums.
    eps = 1e-10
    harm_med = median_filter(mag, size=(1, 21))
    perc_med = median_filter(mag, size=(17, 1))
    denom = harm_med ** 2 + perc_med ** 2 + eps
    mag_h = mag * (harm_med ** 2 / denom)
    mag_p = mag * (perc_med ** 2 / denom)

    def _onset_env(matrix: np.ndarray, f_lo: float = 30.0, f_hi: float = 11025.0) -> np.ndarray:
        band = (freqs >= f_lo) & (freqs < f_hi)
        log_m = np.log1p(10.0 * matrix[band])
        return np.maximum(np.diff(log_m, axis=1, prepend=log_m[:, :1]), 0.0).sum(axis=0)

    env_perc = _onset_env(mag_p, 30.0, 11025.0)
    env_harm = _onset_env(mag_h, 80.0, 4000.0)
    env_comb = (
        0.65 * (env_perc / (float(np.std(env_perc)) + eps))
        + 0.35 * (env_harm / (float(np.std(env_harm)) + eps))
    )

    peaks, _ = find_peaks(
        env_comb,
        distance=int(PARAMETERS["onset_refractory_frames"]),
        prominence=max(float(env_comb.max()) * 0.04, float(np.std(env_comb)) * 0.65),
    )
    atk_all = peaks * hop / float(target_sr)
    valid_mask = (atk_all >= 0.0) & (atk_all < duration)
    atk_times = atk_all[valid_mask]
    atk_strengths = env_comb[peaks[valid_mask]]

    # Timbre (24 log-Mel) + Harmony (12 Chroma) per 4-second section for Audio SSM
    mel_fb = _build_mel_filterbank(target_sr, n_fft, n_mels=24)
    chr_fb = _build_chroma_filterbank(target_sr, n_fft)
    mel_spec = np.log1p(10.0 * (mel_fb @ mag))
    chr_spec = chr_fb @ mag_h
    chr_spec /= np.maximum(np.linalg.norm(chr_spec, axis=0, keepdims=True), eps)

    sec_timbre = np.zeros((n_win, 36), dtype=float)
    sec_attacks = np.zeros(n_win, dtype=float)
    for w in range(n_win):
        t0, t1 = edges[w], edges[w + 1]
        fm = (frame_times >= t0) & (frame_times < t1)
        if fm.any():
            sec_timbre[w, :24] = mel_spec[:, fm].mean(axis=1)
            sec_timbre[w, 24:] = chr_spec[:, fm].mean(axis=1)
        sec_attacks[w] = float(np.sum((atk_times >= t0) & (atk_times < t1)))

    if n_win >= 2:
        z = sec_timbre - sec_timbre.mean(axis=0)
        z /= np.maximum(sec_timbre.std(axis=0), 1e-6)
        z_norm = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
        audio_ssm = np.clip(z_norm @ z_norm.T, -1.0, 1.0)
        audio_novelty = np.array(
            [1.0 - audio_ssm[i, i + 1] for i in range(n_win - 1)], dtype=float
        )
    else:
        audio_ssm = np.ones((n_win, n_win), dtype=float)
        audio_novelty = np.array([], dtype=float)

    frame_harm = np.sum(mag_h ** 2, axis=0) / np.maximum(
        np.sum(mag_h ** 2 + mag_p ** 2, axis=0), eps
    )

    tempo_candidates = _estimate_bpm_tempogram(env_comb, target_sr / float(hop))

    return {
        "duration": duration,
        "truncated": truncated,
        "n_win": n_win,
        "edges": edges,
        "sec_len": sec_len,
        "rms": rms,
        "levels": levels,
        "audible": audible,
        "silence_thresh": silence_thresh,
        "env_comb": env_comb,
        "atk_times": atk_times,
        "atk_strengths": atk_strengths,
        "sec_attacks": sec_attacks,
        "audio_ssm": audio_ssm,
        "audio_novelty": audio_novelty,
        "frame_times": frame_times,
        "frame_harm": frame_harm,
        "hop": hop,
        "sr_proc": target_sr,
        "tempo_candidates": tempo_candidates,
    }


# ---------------------------------------------------------------------------
# Axis 1: Musicality (multi-layer timing + accent coupling + BPM diagnostics)
# ---------------------------------------------------------------------------

def _timing_phase_diagnostics(
    times: np.ndarray,
    declared_bpm: float,
    features: dict[str, Any],
) -> dict[str, Any]:
    """Diagnose constant phase offset and half-to-half BPM drift."""
    env = features["env_comb"]
    fs_e = features["sr_proc"] / float(features["hop"])
    dur = features["duration"]

    lags = np.linspace(-0.20, 0.20, 81)

    def _best_lag(ts: np.ndarray) -> tuple[float | None, float | None, float | None]:
        if len(ts) < 6:
            return None, None, None
        vals = []
        for lag in lags:
            idx = np.clip(np.round((ts + lag) * fs_e).astype(int), 0, len(env) - 1)
            local = [float(env[max(0, i - 2) : min(len(env), i + 3)].max()) for i in idx]
            vals.append(float(np.mean(local)))
        best_i = int(np.argmax(vals))
        zero_v = vals[40]
        best_v = vals[best_i]
        return (
            round(float(lags[best_i] * 1000.0), 1),
            round(zero_v / max(1e-9, best_v), 3),
            round(best_v, 3),
        )

    best_ms, zero_ratio, _ = _best_lag(times)
    mid = dur * 0.5
    lag_h1, _, _ = _best_lag(times[times < mid])
    lag_h2, _, _ = _best_lag(times[times >= mid])

    cands = features.get("tempo_candidates", [])
    est_bpm = cands[0][0] if cands else None
    bpm_err_pct = None
    if est_bpm and declared_bpm > 0:
        # Check fundamental, half-time, and double-time ratios
        errs = [
            abs(declared_bpm - est_bpm * mult) / (est_bpm * mult) * 100.0
            for mult in (0.5, 1.0, 2.0)
        ]
        bpm_err_pct = round(min(errs), 2)

    return {
        "declared_bpm": round(declared_bpm, 2),
        "estimated_bpm_candidates": cands[:3],
        "nearest_harmonic_bpm_error_pct": bpm_err_pct,
        "best_phase_offset_ms": best_ms,
        "phase_offset_first_half_ms": lag_h1,
        "phase_offset_second_half_ms": lag_h2,
        "zero_vs_best_lag_ratio": zero_ratio,
    }


def _score_musicality(
    data: dict[str, Any],
    hits: list[dict[str, Any]],
    clock: BeatClock,
    features: dict[str, Any],
) -> dict[str, Any]:
    dur = features["duration"]
    all_t = np.asarray([clock.seconds(n["b"]) for n in hits], dtype=float)
    times = np.unique(all_t[(all_t >= 0.0) & (all_t < dur)])
    if len(times) < 8 or len(features["atk_times"]) < 8:
        return _axis_result(
            None,
            {"unique_hits": int(len(times)), "detected_attacks": int(len(features["atk_times"]))},
            ["Insufficient playable hits or audible onsets for timing analysis."],
        )

    env = features["env_comb"]
    fs_e = features["sr_proc"] / float(features["hop"])
    tol = float(PARAMETERS["attack_tolerance_seconds"])
    tight_tol = float(PARAMETERS["tight_tolerance_seconds"])

    def _mean_env_at(ts: np.ndarray) -> float:
        idx = np.clip(np.round(ts * fs_e).astype(int), 0, len(env) - 1)
        return float(
            np.mean([env[max(0, i - 3) : min(len(env), i + 4)].max() for i in idx])
        )

    # 1. Continuous onset-envelope lift over circular shifts (robust on dense tracks)
    obs_env = _mean_env_at(times)
    rng = np.random.default_rng(int(PARAMETERS["seed_timing"]))
    shifts = rng.uniform(0.25, max(0.251, dur - 0.25), int(PARAMETERS["null_shifts"]))
    null_envs = np.array([_mean_env_at(np.sort((times + s) % dur)) for s in shifts])
    env_z = (obs_env - float(np.mean(null_envs))) / max(1e-6, float(np.std(null_envs)))
    env_lift = _clip(env_z / 9.0)

    # 2. Discrete attack precision at 50ms & pro-tight 25ms + chance-corrected excess
    atks = features["atk_times"]
    dists = _distances(times, atks)
    assert dists is not None
    prec50 = float(np.mean(dists <= tol))
    prec25 = float(np.mean(dists <= tight_tol))
    null_p50 = float(
        np.mean(
            [
                np.mean(_distances(np.sort((times + s) % dur), atks) <= tol)
                for s in shifts
            ]
        )
    )
    null_p25 = float(
        np.mean(
            [
                np.mean(_distances(np.sort((times + s) % dur), atks) <= tight_tol)
                for s in shifts
            ]
        )
    )
    excess50 = _clip((prec50 - null_p50) / max(1e-6, 1.0 - null_p50))
    excess25 = _clip((prec25 - null_p25) / max(1e-6, 1.0 - null_p25))

    # 3. Accent-to-emphasis coupling (anti-slop: doubles/chains/arc-heads on strong hits)
    by_b: dict[float, list[dict[str, Any]]] = {}
    for n in data.get("colorNotes", []) or []:
        by_b.setdefault(round(float(n["b"]), 4), []).append(n)
    chain_beats = {round(float(c["b"]), 4) for c in (data.get("burstSliders", []) or [])}
    arc_beats = {round(float(a["b"]), 4) for a in (data.get("sliders", []) or [])}

    emph_t: list[float] = []
    norm_t: list[float] = []
    for beat, grp in by_b.items():
        t = clock.seconds(beat)
        if not (0.0 <= t < dur):
            continue
        if len(grp) >= 2 or beat in chain_beats or beat in arc_beats:
            emph_t.append(t)
        else:
            norm_t.append(t)

    if len(emph_t) >= 4 and len(norm_t) >= 8:
        accent_ratio = _mean_env_at(np.asarray(emph_t)) / max(
            1e-6, _mean_env_at(np.asarray(norm_t))
        )
        # Neutral ratio=1.0 -> 0.25; strong mapper emphasis ratio>=1.45 -> 1.0
        accent_score = _clip(0.25 + (accent_ratio - 1.0) / 0.60)
    else:
        accent_ratio = None
        accent_score = 0.20  # flat hierarchy without doubles/chains/arcs

    raw_score = (
        0.25 * (0.45 * prec50 + 0.55 * prec25)
        + 0.45 * max(0.5 * excess50 + 0.5 * excess25, env_lift)
        + 0.30 * accent_score
    )
    score = _clip(raw_score) ** float(PARAMETERS["gamma_musicality"])

    # Guardrail: timing no better than random shift cannot score above ceiling
    off_beat_guarded = False
    if env_z < 0.5 and prec50 <= null_p50:
        score = min(score, float(PARAMETERS["off_beat_musicality_ceiling"]))
        off_beat_guarded = True

    phase_diag = _timing_phase_diagnostics(times, clock.rates[0], features)

    evidence = {
        "unique_hits": int(len(times)),
        "within_25ms": round(prec25, 4),
        "within_50ms": round(prec50, 4),
        "shifted_null_50ms": round(null_p50, 4),
        "excess_25ms": round(excess25, 4),
        "excess_50ms": round(excess50, 4),
        "median_distance_ms": round(float(np.median(dists) * 1000.0), 1),
        "onset_env_zscore": round(env_z, 2),
        "onset_env_lift": round(env_lift, 4),
        "accent_emphasis_ratio": round(accent_ratio, 3) if accent_ratio is not None else None,
        "accent_coupling_score": round(accent_score, 4),
        "off_beat_guarded": off_beat_guarded,
        "tempo_and_phase": phase_diag,
    }
    return _axis_result(
        score,
        evidence,
        [
            "Combines HPSS percussive and harmonic onset envelopes, but semantic vocal phrasing still benefits from human listening.",
            "Phase offset and Fourier BPM estimates are diagnostic aids; maps with wrong BPM or phase drift remain strictly penalized.",
        ],
    )


# ---------------------------------------------------------------------------
# Axis 2: Choreography & Flow (true parity, row ergonomics, anti-slop phrasing)
# ---------------------------------------------------------------------------

def _parity_family(color: int, direction: int, angle_offset: float = 0.0) -> str:
    """True Beat Saber Forehand (FH) vs Backhand (BH) parity classification."""
    if direction not in _ANGLES:
        return "DOT"
    if abs(angle_offset) > 22.5:
        ang = (_ANGLES[direction] + angle_offset) % 360.0
        if 202.5 <= ang <= 337.5:
            return "FH"
        if 22.5 <= ang <= 157.5:
            return "BH"
        # Horizontal-ish rotated notes
        if ang > 337.5 or ang < 22.5:  # pointing right
            return "FH" if color == 0 else "BH"
        return "BH" if color == 0 else "FH"
    if direction in (1, 6, 7):
        return "FH"
    if direction in (0, 4, 5):
        return "BH"
    if direction == 2:  # Left cut: outward for left hand (BH), inward for right (FH)
        return "BH" if color == 0 else "FH"
    if direction == 3:  # Right cut: inward for left hand (FH), outward for right (BH)
        return "FH" if color == 0 else "BH"
    return "DOT"


def _same_swing(prev: dict[str, Any], cur: dict[str, Any], clock: BeatClock) -> bool:
    """Group V3 chain slices and straight stacks/sliders into a single swing."""
    # Group all slices of the same V3 burstSlider (chain) into one swing
    if (
        prev.get("_chain_slice")
        and cur.get("_chain_slice")
        and prev.get("_chain_index") == cur.get("_chain_index")
    ):
        return True
    # Also attach first chain slice to a coinciding head note if present
    if cur.get("_chain_slice") and cur.get("_chain_slice_index", 0) > 0:
        dt = clock.seconds(cur["b"]) - clock.seconds(prev["b"])
        if 0.0 <= dt <= 0.15:
            return True

    ang_prev = _note_angle_deg(prev)
    ang_cur = _note_angle_deg(cur)
    if ang_prev is None or ang_cur is None or abs(ang_prev - ang_cur) > 1.0:
        return False
    delta_b = float(cur["b"]) - float(prev["b"])
    if delta_b < 0.0 or delta_b > 0.125:
        return False
    if clock.seconds(cur["b"]) - clock.seconds(prev["b"]) > 0.09:
        return False
    dx = float(cur["x"]) - float(prev["x"])
    dy = float(cur["y"]) - float(prev["y"])
    if dx == 0.0 and dy == 0.0:
        return False
    rad = math.radians(ang_prev)
    along = dx * math.cos(rad) + dy * math.sin(rad)
    across = abs(dx * math.sin(rad) - dy * math.cos(rad))
    return across < 0.25 and (abs(along) > 0.1 if delta_b == 0.0 else along > 0.1)


def _group_hand_swings(
    hits: list[dict[str, Any]], clock: BeatClock
) -> list[list[list[dict[str, Any]]]]:
    hands: list[list[list[dict[str, Any]]]] = []
    for color in (0, 1):
        hand_hits = sorted(
            (n for n in hits if n.get("c") == color),
            key=lambda n: (float(n["b"]), int(n.get("_chain_slice_index", 0)), int(n["x"]), int(n["y"])),
        )
        groups: list[list[dict[str, Any]]] = []
        for note in hand_hits:
            if (
                groups
                and not _geometry_is_unknown(note)
                and not _geometry_is_unknown(groups[-1][-1])
                and _same_swing(groups[-1][-1], note, clock)
            ):
                groups[-1].append(note)
            else:
                groups.append([note])
        hands.append(groups)
    return hands


def _score_choreography_flow(
    data: dict[str, Any],
    hits: list[dict[str, Any]],
    clock: BeatClock,
) -> dict[str, Any]:
    groups = _group_hand_swings(hits, clock)
    bombs = [clock.seconds(b["b"]) for b in (data.get("bombNotes", []) or [])]

    total = assessed = parity_breaks = fast_parity_breaks = 0
    parity_burden = 0.0
    awkward_wrist = 0.0
    excessive_jump = 0.0
    recovery_comfort_sum = 0.0
    valid_c_arcs_90 = 0
    examples: list[dict[str, Any]] = []

    fast_par_s = float(PARAMETERS["fast_parity_seconds"])
    twist_s = float(PARAMETERS["awkward_twist_seconds"])
    speed_cap = float(PARAMETERS["comfortable_hand_speed_cells_s"])

    for hand_idx, sequence in enumerate(groups):
        for prev_grp, cur_grp in zip(sequence, sequence[1:]):
            total += 1
            # Use first note of swing for angle if tail is a dot chain slice
            a_end = prev_grp[-1]
            a_ang_note = prev_grp[0] if _note_angle_deg(a_end) is None else a_end
            b_start = cur_grp[0]
            if _geometry_is_unknown(a_end) or _geometry_is_unknown(b_start):
                continue
            ang_a = _note_angle_deg(a_ang_note)
            ang_b = _note_angle_deg(b_start)
            if ang_a is None or ang_b is None:
                continue

            assessed += 1
            ta = clock.seconds(a_end["b"])
            tb = clock.seconds(b_start["b"])
            gap = tb - ta
            if gap <= 1e-4:
                continue

            fa = _parity_family(hand_idx, int(a_ang_note["d"]), float(a_ang_note.get("a", 0) or 0))
            fb = _parity_family(hand_idx, int(b_start["d"]), float(b_start.get("a", 0) or 0))
            reset_ctx = any(ta < bt < tb for bt in bombs)
            delta = abs(ang_a - ang_b)
            delta = min(delta, 360.0 - delta)

            # 1. True FH/BH parity violation check
            if fa == fb and fa != "DOT" and not reset_ctx:
                parity_breaks += 1
                if gap < fast_par_s:
                    fast_parity_breaks += 1
                    sev = 1.0 - gap / fast_par_s
                    parity_burden += sev
                else:
                    sev = 0.15 * math.exp(-(gap - fast_par_s) / 0.5)
                    parity_burden += sev
                if len(examples) < 15:
                    examples.append(
                        {
                            "hand": hand_idx,
                            "beat": float(b_start["b"]),
                            "seconds": round(tb, 3),
                            "gap_seconds": round(gap, 3),
                            "parity": f"{fa}->{fb}",
                            "angle_delta": round(delta, 1),
                        }
                    )
            else:
                # Valid FH <-> BH transition!
                # Normal 90-degree diagonal C-arcs (6<->4, 7<->5) are rewarded/free.
                if 80.0 <= delta <= 100.0:
                    valid_c_arcs_90 += 1
                # Only penalize fast awkward twists (e.g. horizontal 2->6 at high speed)
                if delta <= 45.0 and gap < twist_s:
                    awkward_wrist += 0.5 * (1.0 - gap / twist_s)

            # 2. NPS-neutral ergonomic travel speed & spatial recovery comfort
            va = np.array([math.cos(math.radians(ang_a)), math.sin(math.radians(ang_a))])
            vb = np.array([math.cos(math.radians(ang_b)), math.sin(math.radians(ang_b))])
            end_pos = np.array([float(a_end["x"]), float(a_end["y"])]) + 0.5 * va
            start_pos = np.array([float(b_start["x"]), float(b_start["y"])]) - 0.5 * vb
            rec_dist = float(np.linalg.norm(start_pos - end_pos))
            speed = rec_dist / gap
            if speed > speed_cap:
                excessive_jump += _clip((speed - speed_cap) / 10.0)

            # Spatial continuity: recovery distance <= 1.8 cells is comfortable;
            # wide random teleports across the 4x3 grid reduce comfort smoothly.
            recovery_comfort_sum += _clip(1.0 - max(0.0, rec_dist - 1.8) / 2.8)

    support = assessed / total if total else 0.0
    if assessed < 8 or support < float(PARAMETERS["minimum_geometry_support"]):
        return _axis_result(
            None,
            {"transitions": total, "assessed": assessed, "assessment_fraction": round(support, 4)},
            ["Too few supported directional transitions for choreography/flow evaluation."],
        )

    # 3. Canonical vertical row ergonomics (catches systemic up@y=0 / down@y=2 inversion!)
    color_notes = sorted(
        data.get("colorNotes", []) or [],
        key=lambda n: (float(n["b"]), int(n["c"]), int(n["x"]), int(n["y"])),
    )
    arc_cells = {
        (round(float(a["b"]), 4), int(a["c"]), int(a["x"]), int(a["y"]))
        for a in (data.get("sliders", []) or [])
    } | {
        (round(float(a["tb"]), 4), int(a["tc"]), int(a["tx"]), int(a["ty"]))
        for a in (data.get("sliders", []) or [])
    }
    chain_heads = {
        (round(float(c["b"]), 4), int(c["c"]), int(c["x"]), int(c["y"]))
        for c in (data.get("burstSliders", []) or [])
    }

    vertical_checked = 0
    inverted_count = 0
    for n in color_notes:
        d = int(n.get("d", 8))
        y = int(n.get("y", 1))
        key = (round(float(n["b"]), 4), int(n["c"]), int(n["x"]), y)
        if key in arc_cells or key in chain_heads:
            continue
        if d in (0, 4, 5):  # Up-family
            vertical_checked += 1
            if y == 0:
                inverted_count += 1
        elif d in (1, 6, 7):  # Down-family
            vertical_checked += 1
            if y == 2:
                inverted_count += 1

    inversion_rate = inverted_count / max(1, vertical_checked)
    grace = float(PARAMETERS["inversion_grace_fraction"])
    # Occasional stylized inverted notes (<=25%) are free; systemic inversion is penalized
    row_ergonomics = _clip(1.0 - max(0.0, inversion_rate - grace) / (1.0 - grace) * 0.70)

    # 4. Cross-hand collision check on simultaneous beats
    by_b: dict[float, list[dict[str, Any]]] = {}
    for n in color_notes:
        by_b.setdefault(round(float(n["b"]), 4), []).append(n)
    doubles = 0
    clashes = 0
    for grp in by_b.values():
        if len(grp) == 2 and grp[0]["c"] != grp[1]["c"]:
            doubles += 1
            left = grp[0] if grp[0]["c"] == 0 else grp[1]
            right = grp[1] if grp[0]["c"] == 0 else grp[0]
            if left["x"] > right["x"] and left["y"] == right["y"]:
                clashes += 1

    # 5. Anti-robotic hand phrasing (sweet spot 0.68..0.94 L/R alternation)
    singles = [v[0] for _, v in sorted(by_b.items()) if len(v) == 1]
    alt_rate = sum(
        a["c"] != b["c"] for a, b in zip(singles, singles[1:])
    ) / max(1, len(singles) - 1)
    if alt_rate > 0.90:
        hand_phrasing = 1.0 - ((alt_rate - 0.90) / 0.10) * 0.45
    elif alt_rate < 0.65:
        hand_phrasing = _clip(alt_rate / 0.65)
    else:
        hand_phrasing = 1.0

    # 6. Choreographic & rhythmic vocabulary (strict headroom for real human mapping)
    used_cells = len({(int(n["x"]), int(n["y"])) for n in color_notes})
    used_dirs = len({int(n["d"]) for n in color_notes if int(n["d"]) in _ANGLES})
    horiz_frac = sum(1 for n in color_notes if int(n.get("d", 8)) in (2, 3)) / max(1, len(color_notes))
    double_shapes = len(
        {
            tuple(sorted((int(n["c"]), int(n["x"]), int(n["y"]), int(n["d"])) for n in grp))
            for grp in by_b.values()
            if len(grp) >= 2
        }
    )
    vocab = (
        0.30 * _clip(used_cells / 11.0)
        + 0.30 * _clip(used_dirs / 8.0)
        + 0.20 * _clip(horiz_frac / 0.08)
        + 0.20 * _clip(double_shapes / 8.0)
    )

    # Rhythmic phrasing entropy across inter-onset intervals (beats)
    sorted_beats = sorted(by_b)
    iois = [round(b - a, 2) for a, b in zip(sorted_beats, sorted_beats[1:]) if b > a]
    if len(iois) >= 8:
        probs = np.array(list(Counter(iois).values()), dtype=float)
        probs /= probs.sum()
        ioi_ent = float(-np.sum(probs * np.log2(probs)))
        rhythm_phrasing = _clip(ioi_ent / 2.2)  # rich human rhythms reach 2.0-2.6 bits
    else:
        ioi_ent = 0.0
        rhythm_phrasing = 0.0

    seq = [(int(n["c"]), int(n["x"]), int(n["y"]), int(n["d"])) for n in color_notes]
    if len(seq) >= 12:
        u4 = len({tuple(seq[i : i + 4]) for i in range(len(seq) - 3)}) / (len(seq) - 3)
        double_frac = doubles / max(1, len(by_b))
        # Pure random onset scatter has u4 > 0.90 and almost zero intentional doubles
        chaos_pen = _clip((u4 - 0.85) / 0.15) * (0.35 if double_frac < 0.02 else 0.16)
    else:
        u4 = 0.5
        chaos_pen = 0.0

    safety = _clip(
        1.0
        - 2.2 * (parity_burden / assessed)
        - 0.6 * (awkward_wrist / assessed)
        - 0.9 * (excessive_jump / assessed)
        - 0.6 * (clashes / max(1, doubles))
    )
    recovery_comfort = recovery_comfort_sum / assessed

    # Lower free base (0.20 vs v7.0's 0.45) + convex headroom curve
    craft_mult = (
        0.20
        + 0.24 * row_ergonomics
        + 0.16 * recovery_comfort
        + 0.15 * hand_phrasing
        + 0.13 * vocab
        + 0.12 * rhythm_phrasing
    )
    score = (_clip(safety * craft_mult * (1.0 - chaos_pen))) ** float(PARAMETERS["gamma_flow"])

    evidence = {
        "transitions": total,
        "assessed": assessed,
        "assessment_fraction": round(support, 4),
        "parity_breaks": parity_breaks,
        "fast_parity_breaks": fast_parity_breaks,
        "parity_burden": round(parity_burden / assessed, 4),
        "valid_90deg_c_arcs": valid_c_arcs_90,
        "excessive_jump_burden": round(excessive_jump / assessed, 4),
        "recovery_comfort": round(recovery_comfort, 4),
        "vertical_inversion_rate": round(inversion_rate, 4),
        "row_ergonomics": round(row_ergonomics, 4),
        "cross_hand_clashes": clashes,
        "single_lr_alternation_rate": round(alt_rate, 4),
        "hand_phrasing": round(hand_phrasing, 4),
        "combined_4gram_uniqueness": round(u4, 4),
        "chaos_penalty": round(chaos_pen, 4),
        "examples": examples,
    }
    return _axis_result(
        score,
        evidence,
        [
            "Uses FH/BH parity, ergonomic row placement, and travel-speed thresholds; does not run full 3D inverse kinematics.",
            "Valid 90-degree diagonal C-arcs (FH<->BH) are never penalized; bomb resets are excluded.",
        ],
    )


# ---------------------------------------------------------------------------
# Axis 3: Motif Development (Mel+Chroma Audio SSM vs pure-pattern Map SSM)
# ---------------------------------------------------------------------------

def _score_motif_development(
    data: dict[str, Any],
    clock: BeatClock,
    features: dict[str, Any],
) -> dict[str, Any]:
    notes = sorted(
        data.get("colorNotes", []) or [],
        key=lambda n: (float(n["b"]), int(n["c"]), int(n["x"]), int(n["y"])),
    )
    n_win = int(features["n_win"])
    sec_len = float(features["sec_len"])
    if n_win < 6 or len(notes) < 24:
        return _axis_result(
            None,
            {"sections": n_win, "notes": len(notes)},
            ["Not enough sections or notes for motif development assessment."],
        )

    # Pure pattern descriptors WITHOUT raw note count (density belongs in structure_dynamics)
    # 8 directions + 4 cols + 3 rows + 6 IOI buckets + 1 double ratio = 22 features
    desc = np.zeros((n_win, 22), dtype=float)
    sec_bigrams: list[set[tuple[int, ...]]] = [set() for _ in range(n_win)]

    by_b: dict[float, list[dict[str, Any]]] = {}
    for n in notes:
        by_b.setdefault(round(float(n["b"]), 4), []).append(n)

    prev_t: float | None = None
    for beat in sorted(by_b):
        t = clock.seconds(beat)
        w = int(t // sec_len)
        if not (0 <= w < n_win):
            continue
        grp = by_b[beat]
        if len(grp) >= 2:
            desc[w, 21] += 1.0
        for n in grp:
            d = int(n.get("d", 8))
            if 0 <= d < 8:
                desc[w, d] += 1.0
            x, y = int(n.get("x", 0)), int(n.get("y", 0))
            if 0 <= x < 4:
                desc[w, 8 + x] += 1.0
            if 0 <= y < 3:
                desc[w, 12 + y] += 1.0
        if prev_t is not None:
            gap = t - prev_t
            bkt = int(np.searchsorted([0.12, 0.25, 0.45, 0.75, 1.2], gap))
            desc[w, 15 + bkt] += 1.0
        prev_t = t

    active_w = np.zeros(n_win, dtype=bool)
    for w in range(n_win):
        n_w = float(desc[w, :8].sum())
        if n_w >= 3.0:
            active_w[w] = True
            desc[w, :8] /= n_w
            desc[w, 8:12] /= max(1.0, float(desc[w, 8:12].sum()))
            desc[w, 12:15] /= max(1.0, float(desc[w, 12:15].sum()))
            desc[w, 15:21] /= max(1.0, float(desc[w, 15:21].sum()))
            desc[w, 21] /= max(1.0, n_w)

    for a, b in zip(notes, notes[1:]):
        w = int(clock.seconds(a["b"]) // sec_len)
        if 0 <= w < n_win:
            sec_bigrams[w].add(
                (int(a["c"]), int(a["x"]), int(a["y"]), int(a["d"]),
                 int(b["c"]), int(b["x"]), int(b["y"]), int(b["d"]))
            )

    idx_act = np.where(active_w)[0]
    k = len(idx_act)
    if k < 6:
        return _axis_result(
            None,
            {"active_sections": int(k)},
            ["Too few mapped sections for self-similarity motif analysis."],
        )

    audio_sub = features["audio_ssm"][np.ix_(idx_act, idx_act)]
    d_sub = desc[idx_act]
    dz = d_sub - d_sub.mean(axis=0)
    dz /= np.maximum(d_sub.std(axis=0), 1e-6)
    dn = dz / np.maximum(np.linalg.norm(dz, axis=1, keepdims=True), 1e-6)
    m_desc = np.clip(dn @ dn.T, -1.0, 1.0)

    m_jacc = np.zeros((k, k), dtype=float)
    for i in range(k):
        s1 = sec_bigrams[idx_act[i]]
        for j in range(i, k):
            s2 = sec_bigrams[idx_act[j]]
            val = len(s1 & s2) / max(1, len(s1 | s2))
            m_jacc[i, j] = m_jacc[j, i] = val

    # Evaluate non-adjacent section pairs (|i - j| >= 2)
    tri_i, tri_j = np.where(np.triu(np.ones((k, k)), k=2) > 0)
    a_pairs = audio_sub[tri_i, tri_j]
    m_comb = 0.65 * m_desc + 0.35 * (2.0 * m_jacc - 1.0)
    m_pairs = m_comb[tri_i, tri_j]

    # 1. Permutation-calibrated SSM correlation
    if float(np.std(a_pairs)) < 1e-6 or float(np.std(m_pairs)) < 1e-6:
        ssm_corr, null_mean, ssm_support = 0.0, 0.0, 0.0
    else:
        ssm_corr = float(np.corrcoef(a_pairs, m_pairs)[0, 1])
        rng = np.random.default_rng(int(PARAMETERS["seed_timing"]))
        null_corrs = []
        for _ in range(int(PARAMETERS["motif_null_shuffles"])):
            perm = rng.permutation(k)
            mp = m_comb[np.ix_(perm, perm)]
            null_corrs.append(float(np.corrcoef(a_pairs, mp[tri_i, tri_j])[0, 1]))
        null_mean = float(np.mean(null_corrs))
        null_std = float(np.std(null_corrs))
        lift = _clip((ssm_corr - null_mean) / max(0.05, 0.65 - null_mean))
        z_sup = _clip((ssm_corr - null_mean) / max(1e-6, 6.0 * null_std))
        ssm_support = 0.55 * lift + 0.45 * z_sup

    # 2. Audio-conditioned motif contrast:
    #    - Similar music -> reuse motifs (penalizes BeatSage random chaos)
    #    - Different music -> evolve motifs (penalizes copy-paste template loops)
    q75 = float(np.quantile(a_pairs, 0.75))
    q25 = float(np.quantile(a_pairs, 0.25))
    jacc_vals = m_jacc[tri_i, tri_j]
    jacc_sim = float(np.mean(jacc_vals[a_pairs >= q75])) if np.any(a_pairs >= q75) else 0.0
    jacc_diff = float(np.mean(jacc_vals[a_pairs <= q25])) if np.any(a_pairs <= q25) else 0.0

    motif_recall = _clip(jacc_sim / 0.42)
    anti_copy_paste = _clip(1.0 - max(0.0, jacc_diff - 0.14) / 0.30)
    contrast_lift = _clip(0.25 + (jacc_sim - jacc_diff) / 0.22)

    # 3. Global 6-gram loop slop guard
    seq = [(int(n["c"]), int(n["x"]), int(n["y"]), int(n["d"])) for n in notes]
    ng6 = Counter(tuple(seq[i : i + 6]) for i in range(len(seq) - 5))
    top5_share = sum(cnt for _, cnt in ng6.most_common(5)) / max(1, len(seq) - 5)
    uniq6 = len(ng6) / max(1, len(seq) - 5)
    loop_guard = _clip(1.0 - max(0.0, top5_share - 0.15) / 0.32)

    raw_score = (
        0.45 * ssm_support
        + 0.25 * contrast_lift
        + 0.15 * motif_recall
        + 0.15 * anti_copy_paste
    ) * (0.50 + 0.50 * loop_guard)
    score = _clip(raw_score) ** float(PARAMETERS["gamma_motif"])

    evidence = {
        "active_sections": int(k),
        "ssm_correlation": round(ssm_corr, 4),
        "ssm_null_mean": round(null_mean, 4),
        "ssm_support": round(ssm_support, 4),
        "bigram_jaccard_similar_audio": round(jacc_sim, 4),
        "bigram_jaccard_different_audio": round(jacc_diff, 4),
        "contrast_lift": round(contrast_lift, 4),
        "top5_6gram_share": round(top5_share, 4),
        "unique_6gram_fraction": round(uniq6, 4),
        "loop_guard": round(loop_guard, 4),
    }
    return _axis_result(
        raw_score,
        evidence,
        [
            "Compares 4-second Mel+Chroma audio self-similarity against density-free choreographic self-similarity.",
            "Penalizes both random onset scatter (no recurring themes) and rigid copy-paste loops across contrasting sections.",
        ],
    )


# ---------------------------------------------------------------------------
# Axis 4: Structure & Dynamics (replaces v6's capped 62.5 axis + density_resp)
# ---------------------------------------------------------------------------

def _score_structure_dynamics(
    hits: list[dict[str, Any]],
    clock: BeatClock,
    features: dict[str, Any],
) -> dict[str, Any]:
    n_win = int(features["n_win"])
    if n_win < 4 or not hits:
        return _axis_result(
            None,
            {"sections": n_win, "hits": len(hits)},
            ["Not enough audio sections or hits for macro-structure analysis."],
        )

    dur = features["duration"]
    edges = features["edges"]
    note_t = np.asarray([clock.seconds(n["b"]) for n in hits], dtype=float)
    in_bounds = note_t[(note_t >= 0.0) & (note_t < dur)]
    counts, _ = np.histogram(in_bounds, edges)
    counts = counts[:n_win].astype(float)

    levels = features["levels"][:n_win]
    atks = features["sec_attacks"][:n_win]
    audible = features["audible"][:n_win]

    # 1. Permutation-calibrated correlation with energy and onset density
    rng = np.random.default_rng(int(PARAMETERS["seed_density"]))
    supports: list[float] = []
    corrs: dict[str, float | None] = {}
    for label, sig in (("level_dbfs", levels), ("onset_count", atks)):
        if float(np.std(sig)) < 1e-6:
            corrs[label] = None
            supports.append(1.0 if float(np.std(counts)) < 1e-6 else 0.5)
        elif float(np.std(counts)) < 1e-6:
            corrs[label] = 0.0
            supports.append(0.0)
        else:
            c = float(np.corrcoef(sig, counts)[0, 1])
            null = [
                float(np.corrcoef(sig, rng.permutation(counts))[0, 1])
                for _ in range(int(PARAMETERS["density_null_shuffles"]))
            ]
            c0 = float(np.mean(null))
            corrs[label] = round(c, 4)
            supports.append(_clip((c - c0) / max(1e-6, 1.0 - c0)))
    corr_score = float(np.mean(supports))

    # 2. Relative breathing & rest discipline (fixes v6's 62.5 loud-master ceiling!)
    q20 = float(np.quantile(levels, 0.20))
    q60 = float(np.quantile(levels, 0.60))
    quiet_mask = levels <= q20
    loud_mask = levels >= q60
    mean_quiet = float(np.mean(counts[quiet_mask])) if quiet_mask.any() else 0.0
    mean_loud = float(np.mean(counts[loud_mask])) if loud_mask.any() else 1.0
    ql_ratio = mean_quiet / max(1e-6, mean_loud)
    breathing = _clip(1.0 - max(0.0, ql_ratio - 0.35) / 0.60)

    silent_note_frac = 0.0
    if (~audible).any() and float(counts.sum()) > 0:
        silent_note_frac = float(counts[~audible].sum() / counts.sum())
        breathing *= _clip(1.0 - 2.0 * silent_note_frac)

    # 3. Active audible window coverage
    n_aud = int(audible.sum())
    empty_aud = int(np.sum(audible & (counts <= 0)))
    coverage = float(np.mean(counts[audible] > 0)) if n_aud > 0 else 0.0

    # 4. Musical section-boundary responsiveness (Mel+Chroma novelty peaks)
    nov = features["audio_novelty"]
    map_delta = np.abs(np.diff(counts))
    if len(nov) >= 4 and float(np.std(map_delta)) > 1e-6:
        top_b = nov >= float(np.quantile(nov, 0.80))
        rest_b = ~top_b
        b_ratio = float(np.mean(map_delta[top_b])) / max(
            1e-6, float(np.mean(map_delta[rest_b]))
        )
        boundary_resp = _clip((b_ratio - 0.85) / 1.35)
    else:
        b_ratio = 1.0
        boundary_resp = 0.15

    # Pure chance-corrected correlation (removed +0.25 floor) + convex headroom
    raw_score = (
        0.45 * corr_score
        + 0.25 * breathing
        + 0.10 * coverage
        + 0.20 * boundary_resp
    )
    score = _clip(raw_score) ** float(PARAMETERS["gamma_structure"])

    actual_nps = len(in_bounds) / max(1e-6, dur)
    out_of_audio = int(np.sum((note_t < 0.0) | (note_t >= dur)))

    evidence = {
        "sections": n_win,
        "actual_nps": round(actual_nps, 3),
        "notes_outside_audio": out_of_audio,
        "audible_windows": n_aud,
        "empty_audible_windows": empty_aud,
        "audible_coverage_fraction": round(coverage, 4),
        "correlations": corrs,
        "mean_chance_corrected_support": round(corr_score, 4),
        "quiet20_to_loud40_density_ratio": round(ql_ratio, 4),
        "silent_window_note_fraction": round(silent_note_frac, 4),
        "breathing_score": round(breathing, 4),
        "boundary_change_ratio": round(b_ratio, 3),
        "boundary_responsiveness": round(boundary_resp, 4),
    }
    return _axis_result(
        score,
        evidence,
        [
            "Uses relative dynamic contrast (quietest 20% vs loudest 40%) plus hard silence checks so loudly mastered tracks are not artificially capped.",
            "Target NPS compliance is reported separately and does not distort this axis.",
        ],
    )


# ---------------------------------------------------------------------------
# Axis 5: Readability (vision blocks, real V3 wall collisions, NJS/HJD sanity)
# ---------------------------------------------------------------------------

def _score_readability(
    data: dict[str, Any],
    hits: list[dict[str, Any]],
    clock: BeatClock,
    profile: dict[str, Any],
    features: dict[str, Any],
) -> dict[str, Any]:
    if not hits:
        return _axis_result(None, {}, ["No playable hits for readability check."])

    njs = profile.get("_noteJumpMovementSpeed", profile.get("noteJumpMovementSpeed"))
    offset = profile.get("_noteJumpStartBeatOffset", profile.get("noteJumpStartBeatOffset", 0.0))
    if not _finite(njs) or float(njs) <= 0:
        return _axis_result(None, {"njs": njs}, ["Missing or invalid Note Jump Speed (NJS)."])
    njs_f = float(njs)
    off_f = float(offset or 0.0)
    if not math.isfinite(off_f):
        return _axis_result(None, {}, ["Non-finite spawn beat offset."])

    color_notes = data.get("colorNotes", []) or []
    seen = Counter(
        (round(float(n["b"]), 4), int(n["x"]), int(n["y"]))
        for n in color_notes
        if not _geometry_is_unknown(n)
    )
    duplicates = sum(cnt - 1 for cnt in seen.values() if cnt > 1)

    times_sorted = np.sort(np.asarray([clock.seconds(n["b"]) for n in hits], dtype=float))
    jumps: list[float] = []
    vision_blocks = 0
    for note in hits:
        beat_sec = 60.0 / clock.bpm_at(float(note["b"]))
        half_beats = 4.0
        while njs_f * beat_sec * half_beats > 18.0:
            half_beats /= 2.0
        hjd_sec = max(1.0, half_beats + off_f) * beat_sec
        jumps.append(hjd_sec)
        if int(note["x"]) in (1, 2) and int(note["y"]) == 1:
            t = clock.seconds(note["b"])
            if (
                np.searchsorted(times_sorted, t + hjd_sec)
                - np.searchsorted(times_sorted, t, side="right")
                > 0
            ):
                vision_blocks += 1

    # Reaction time sanity (comfort zone 0.40s .. 1.15s)
    med_hjd = float(np.median(jumps)) if jumps else 0.65
    if med_hjd < 0.45:
        rt_pen = _clip((0.45 - med_hjd) / 0.20) * 0.28
    elif med_hjd > 0.95:
        rt_pen = _clip((med_hjd - 0.95) / 0.55) * 0.20
    else:
        rt_pen = 0.0

    # True V3 wall-note collision check (respects actual wall duration d >= 0)
    obstacles = data.get("obstacles", []) or []
    wall_collisions = 0
    for n in color_notes:
        if _geometry_is_unknown(n):
            continue
        nb, nx, ny = float(n["b"]), int(n["x"]), int(n["y"])
        for o in obstacles:
            if _geometry_is_unknown(o):
                continue
            ob = float(o.get("b", 0.0))
            od = max(0.0, float(o.get("d", 0.0)))
            ox, oy = int(o.get("x", 0)), int(o.get("y", 0))
            ow, oh = int(o.get("w", 1)), int(o.get("h", 5))
            if (ob - 0.1 <= nb <= ob + od + 0.1) and (ox <= nx < ox + ow) and (oy <= ny < oy + oh):
                wall_collisions += 1
                break

    # Bomb overlap check
    bombs = {
        (round(float(b["b"]), 4), int(b["x"]), int(b["y"]))
        for b in (data.get("bombNotes", []) or [])
    }
    bomb_overlaps = sum(
        1
        for n in color_notes
        if (round(float(n["b"]), 4), int(n["x"]), int(n["y"])) in bombs
    )

    dur = features["duration"]
    counts, _ = np.histogram(times_sorted, np.arange(0.0, dur + 2.0, 2.0))
    spikes = sum(b > max(8, 3 * a) for a, b in zip(counts, counts[1:]))

    n_tot = max(1, len(hits))
    penalties = (
        1.40 * (vision_blocks / n_tot)
        + 1.20 * (duplicates / n_tot)
        + 1.80 * (wall_collisions / n_tot)
        + 1.80 * (bomb_overlaps / n_tot)
        + 0.20 * (spikes / max(1, len(counts) - 1))
        + rt_pen
    )

    evidence = {
        "njs": njs_f,
        "offset_beats": off_f,
        "median_half_jump_seconds": round(med_hjd, 3),
        "vision_block_candidates": vision_blocks,
        "duplicate_cells": duplicates,
        "wall_note_collisions": wall_collisions,
        "bomb_note_overlaps": bomb_overlaps,
        "density_spikes": int(spikes),
        "reaction_time_penalty": round(rt_pen, 4),
    }
    return _axis_result(
        _clip(1.0 - penalties) ** float(PARAMETERS["gamma_readability"]),
        evidence,
        [
            "Conservative face-note occlusion and wall-overlap checks; does not render 3D HMD sightlines.",
        ],
    )


# ---------------------------------------------------------------------------
# Axis 6: Presentation & Staging (lighting choreography, palette, V3 craft)
# ---------------------------------------------------------------------------

def _extract_palette(
    info: dict[str, Any],
    profile: dict[str, Any],
    extra_colors: dict[str, Any] | None = None,
) -> dict[str, np.ndarray | None]:
    """Extract normalized 0..1 RGB vectors for sabers, scene, and boost colors."""
    def _rgb_dict(val: Any) -> np.ndarray | None:
        if isinstance(val, dict) and all(_finite(val.get(k)) for k in ("r", "g", "b")):
            arr = np.array([float(val["r"]), float(val["g"]), float(val["b"])], dtype=float)
            if float(arr.max()) > 1.0:
                arr /= 255.0
            return np.clip(arr, 0.0, 1.0)
        if isinstance(val, (list, tuple)) and len(val) >= 3 and all(_finite(x) for x in val[:3]):
            arr = np.array([float(val[0]), float(val[1]), float(val[2])], dtype=float)
            if float(arr.max()) > 1.0:
                arr /= 255.0
            return np.clip(arr, 0.0, 1.0)
        return None

    idx = profile.get("_beatmapColorSchemeIdx", profile.get("beatmapColorSchemeIdx", -1))
    schemes = info.get("colorSchemes", []) or []
    scheme: dict[str, Any] = {}
    if isinstance(idx, int) and 0 <= idx < len(schemes):
        wrapper = schemes[idx]
        if isinstance(wrapper, dict) and wrapper.get("useOverride", True):
            scheme = wrapper.get("colorScheme", wrapper)
    elif schemes and isinstance(schemes[0], dict):
        scheme = schemes[0].get("colorScheme", schemes[0])

    custom = profile.get("_customData", profile.get("customData", {})) or {}
    extra = extra_colors or {}
    saber_ext = extra.get("saber_colors.json") or {}
    scene_ext = extra.get("scene_colors.json") or {}

    return {
        "saber_left": _rgb_dict(custom.get("_colorLeft") or scheme.get("saberAColor") or saber_ext.get("left")),
        "saber_right": _rgb_dict(custom.get("_colorRight") or scheme.get("saberBColor") or saber_ext.get("right")),
        "scene_left": _rgb_dict(custom.get("_envColorLeft") or scheme.get("environmentColor0") or scene_ext.get("left")),
        "scene_right": _rgb_dict(custom.get("_envColorRight") or scheme.get("environmentColor1") or scene_ext.get("right")),
        "boost_left": _rgb_dict(custom.get("_envColorLeftBoost") or scheme.get("environmentColor0Boost") or scene_ext.get("leftBoost")),
        "boost_right": _rgb_dict(custom.get("_envColorRightBoost") or scheme.get("environmentColor1Boost") or scene_ext.get("rightBoost")),
    }


def _extract_v3_eventbox_events(data: dict[str, Any]) -> tuple[list[float], list[float], int]:
    """Extract timestamps, brightness proxies, and group count from V3 EventBoxGroups."""
    times_b: list[float] = []
    brights: list[float] = []
    groups = data.get("lightColorEventBoxGroups", []) or []
    for grp in groups:
        if not isinstance(grp, dict):
            continue
        base_b = float(grp.get("b", 0.0))
        for box in grp.get("e", []) or []:
            if not isinstance(box, dict):
                continue
            for ev in box.get("e", box.get("l", [])) or []:
                if not isinstance(ev, dict):
                    continue
                times_b.append(base_b + float(ev.get("b", 0.0)))
                brights.append(float(ev.get("s", ev.get("f", 1.0))))
    rot_cnt = len(data.get("lightRotationEventBoxGroups", []) or [])
    trans_cnt = len(data.get("lightTranslationEventBoxGroups", []) or [])
    return times_b, brights, len(groups) + rot_cnt + trans_cnt


def _score_presentation_staging(
    data: dict[str, Any],
    info: dict[str, Any],
    profile: dict[str, Any],
    clock: BeatClock,
    features: dict[str, Any],
    extra_colors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict lightshow & staging axis (30% of v7.1) with true pro-human headroom.

    Vanilla V2 basic lightshows top out around ~50-60 even when well-authored,
    reserving 75-95+ for high-resolution multi-channel shows with strong dynamic
    dark/bright contrast, kinetic modulation, and V3 EventBox / Chroma depth.
    """
    dur = features["duration"]
    n_win = int(features["n_win"])
    edges = features["edges"]
    levels = features["levels"][:n_win]
    nov = features["audio_novelty"]
    tol_l = float(PARAMETERS["light_tolerance_seconds"])

    events = data.get("basicBeatmapEvents", []) or []
    light_evs = sorted(
        [e for e in events if e.get("et") in (0, 1, 2, 3, 4)],
        key=lambda e: float(e["b"]),
    )
    box_beats, box_brights, box_groups = _extract_v3_eventbox_events(data)
    custom_events = (data.get("customData") or {}).get(
        "customEvents", (data.get("customData") or {}).get("_customEvents", [])
    ) or []
    chroma_light_evs = [
        e for e in events if isinstance(e.get("customData"), dict)
        and any(k in e["customData"] for k in ("color", "_color", "lightGradient", "_lightGradient", "easing", "_easing"))
    ]

    # Helper: chance-corrected 50ms alignment of lighting timestamps to audio onsets
    def _chance_corrected_light_align(ev_times: np.ndarray) -> tuple[float, float, float]:
        if len(ev_times) < 4 or len(features["atk_times"]) < 8:
            return 0.0, 0.0, 0.0
        atks = features["atk_times"]
        d_ev = _distances(ev_times, atks)
        assert d_ev is not None
        p50 = float(np.mean(d_ev <= tol_l))
        rng = np.random.default_rng(int(PARAMETERS["seed_timing"]) + 7)
        shifts = rng.uniform(0.25, max(0.251, dur - 0.25), 48)
        null_p50 = float(
            np.mean([np.mean(_distances(np.sort((ev_times + s) % dur), atks) <= tol_l) for s in shifts])
        )
        excess = _clip((p50 - null_p50) / max(1e-6, 1.0 - null_p50))
        return p50, null_p50, excess

    mode_used = "none"
    ev_corr = 0.0
    ev_align_50 = 0.0
    ev_align_excess = 0.0
    contrast_range = 0.0
    lr_indep = 0.0
    f_std = 0.0
    rate_per_min = 0.0
    align_score = 0.0
    dyn_score = 0.0
    choreo_score = 0.0
    expr_score = 0.0

    # 1-4. Standard V2/V3 lighting analysis
    if light_evs:
        mode_used = "standard_v2_v3"
        grid = np.arange(0.0, dur, 0.2)
        ch_bright = np.zeros(5, dtype=float)
        show_curve = np.zeros(len(grid), dtype=float)
        ptr = 0
        for g_idx, t in enumerate(grid):
            while ptr < len(light_evs) and clock.seconds(light_evs[ptr]["b"]) <= t:
                e = light_evs[ptr]
                et = int(e["et"])
                val = int(e.get("i", 0))
                fv = float(e.get("f", 1.0))
                if val == 0:
                    ch_bright[et] = 0.0
                elif val in (1, 5):
                    ch_bright[et] = 0.70 * fv
                elif val in (2, 6):
                    ch_bright[et] = 1.00 * fv
                elif val in (3, 7):
                    ch_bright[et] = 0.45 * fv
                else:
                    ch_bright[et] = 0.50 * fv
                ptr += 1
            show_curve[g_idx] = float(ch_bright.mean())

        ev_sec_all = np.asarray([clock.seconds(e["b"]) for e in light_evs], dtype=float)
        ev_t = np.unique(ev_sec_all[(ev_sec_all >= 0.0) & (ev_sec_all < dur)])
        win_ev_rate = np.histogram(ev_sec_all, edges)[0][:n_win].astype(float)

        # (a) Chance-corrected 50ms alignment + section-boundary lighting accents
        ev_align_50, _, ev_align_excess = _chance_corrected_light_align(ev_t)
        if len(nov) >= 4 and float(np.std(win_ev_rate)) > 1e-6:
            rate_delta = np.abs(np.diff(win_ev_rate))
            top_n = nov >= float(np.quantile(nov, 0.80))
            b_l_ratio = float(np.mean(rate_delta[top_n])) / max(1e-6, float(np.mean(rate_delta[~top_n])))
            b_l_score = _clip((b_l_ratio - 0.90) / 1.40)
        else:
            b_l_score = 0.0
        align_score = 0.65 * ev_align_excess + 0.35 * b_l_score

        # (b) Dynamic energy tracking & real dark-to-bright contrast (no +0.35 floor!)
        win_light = np.array(
            [
                float(show_curve[(grid >= edges[w]) & (grid < edges[w + 1])].mean())
                if np.any((grid >= edges[w]) & (grid < edges[w + 1]))
                else 0.0
                for w in range(n_win)
            ],
            dtype=float,
        )
        c_bright = (
            float(np.corrcoef(win_light, levels)[0, 1])
            if n_win >= 4 and float(np.std(win_light)) > 1e-6 and float(np.std(levels)) > 1e-6
            else 0.0
        )
        c_rate = (
            float(np.corrcoef(win_ev_rate, levels)[0, 1])
            if n_win >= 4 and float(np.std(win_ev_rate)) > 1e-6 and float(np.std(levels)) > 1e-6
            else 0.0
        )
        ev_corr = max(0.0, 0.5 * c_bright + 0.5 * c_rate)
        energy_track = _clip(ev_corr / 0.75)
        contrast_range = _clip(
            (float(np.quantile(show_curve, 0.90)) - float(np.quantile(show_curve, 0.10))) / 0.70
        ) if len(show_curve) >= 10 else 0.0
        cov_guard = _clip(float(np.mean(show_curve > 0.05)) / 0.35) if len(show_curve) else 0.0
        dyn_score = cov_guard * (0.55 * energy_track + 0.45 * contrast_range)
        if len(light_evs) <= 4:
            dyn_score = min(dyn_score, 0.12)

        # (c) Multi-channel & high-resolution temporal choreography (140 ts/min pro ceiling)
        ev_by_b: dict[float, list[dict[str, Any]]] = {}
        for e in light_evs:
            ev_by_b.setdefault(round(float(e["b"]), 3), []).append(e)
        rate_per_min = len(ev_by_b) / max(1e-6, dur / 60.0)
        rate_score = _clip(rate_per_min / 140.0)

        ch_counts = Counter(int(e["et"]) for e in light_evs)
        ch_probs = np.array(list(ch_counts.values()), dtype=float)
        ch_probs /= max(1.0, ch_probs.sum())
        ch_entropy = float(-np.sum(ch_probs * np.log2(ch_probs))) / math.log2(5.0)

        mean_ch = float(np.mean([len(v) for v in ev_by_b.values()]))
        ch_sep = _clip(1.0 - max(0.0, mean_ch - 1.8) / 2.6)

        lr_tot = lr_asym = 0
        for es in ev_by_b.values():
            e2 = [int(e.get("i", 0)) for e in es if int(e["et"]) == 2]
            e3 = [int(e.get("i", 0)) for e in es if int(e["et"]) == 3]
            if e2 or e3:
                lr_tot += 1
                if e2 != e3:
                    lr_asym += 1
        lr_indep = lr_asym / max(1, lr_tot)

        raw_beats = [float(e["b"]) for e in events]
        ordered_ok = 1.0 if sum(b < a for a, b in zip(raw_beats, raw_beats[1:])) == 0 else 0.80
        choreo_score = (
            0.45 * rate_score
            + 0.35 * (ch_sep * ch_entropy)
            + 0.20 * (0.20 + 0.80 * lr_indep)
        ) * ordered_ok

        # (d) Continuous kinetic & expressive modulation (no binary presence giveaways!)
        f_vals = [float(e.get("f", 1.0)) for e in light_evs]
        f_std = float(np.std(f_vals)) if f_vals else 0.0
        f_dyn = _clip(f_std / 0.22)

        fam_counts = Counter(
            0 if int(e.get("i", 0)) == 0
            else (1 if int(e.get("i", 0)) in (1, 5) else (2 if int(e.get("i", 0)) in (2, 6) else 3))
            for e in light_evs
        )
        fam_p = np.array(list(fam_counts.values()), dtype=float)
        fam_p /= max(1.0, fam_p.sum())
        val_entropy = float(-np.sum(fam_p * np.log2(fam_p))) / math.log2(4.0)

        dur_min = max(1e-6, dur / 60.0)
        ring_spins = sum(1 for e in events if e.get("et") == 8)
        ring_zooms = sum(1 for e in events if e.get("et") == 9)
        ring_kinetic = 0.60 * _clip((ring_spins / dur_min) / 20.0) + 0.40 * _clip((ring_zooms / dur_min) / 6.0)

        laser_evs = [e for e in events if e.get("et") in (12, 13)]
        laser_speeds = {int(e.get("i", 0)) for e in laser_evs}
        laser_kinetic = _clip((len(laser_evs) / dur_min) / 15.0) * _clip(len(laser_speeds) / 5.0)

        boost_switches = sum(1 for e in events if e.get("et") == 5)
        boost_kinetic = _clip(boost_switches / 6.0)

        expr_score = (
            0.30 * f_dyn
            + 0.20 * val_entropy
            + 0.20 * ring_kinetic
            + 0.15 * laser_kinetic
            + 0.15 * boost_kinetic
        )

    elif box_beats or custom_events:
        mode_used = "v3_eventbox_or_custom"
        ev_sec = np.unique(
            np.asarray(
                [clock.seconds(b) for b in box_beats]
                + [clock.seconds(float(c.get("b", c.get("_time", 0.0)))) for c in custom_events if isinstance(c, dict)],
                dtype=float,
            )
        )
        ev_sec = ev_sec[(ev_sec >= 0.0) & (ev_sec < dur)]
        ev_align_50, _, ev_align_excess = _chance_corrected_light_align(ev_sec)
        win_rate = np.histogram(ev_sec, edges)[0][:n_win].astype(float)
        ev_corr = (
            max(0.0, float(np.corrcoef(win_rate, levels)[0, 1]))
            if n_win >= 4 and float(np.std(win_rate)) > 1e-6 and float(np.std(levels)) > 1e-6
            else 0.0
        )
        rate_per_min = len(ev_sec) / max(1e-6, dur / 60.0)
        f_std = float(np.std(box_brights)) if box_brights else 0.0
        align_score = ev_align_excess
        dyn_score = _clip(ev_corr / 0.75)
        choreo_score = _clip(rate_per_min / 120.0)
        expr_score = _clip(0.35 * _clip(f_std / 0.22) + 0.65 * _clip(box_groups / 24.0))

    # (e) Advanced lighting headroom: V3 EventBoxGroups & Chroma RGB/easing depth (16%)
    # Basic V2-only lightshows score 0.0 here, preserving ~35-45 pts of ceiling for
    # modern V3 EventBox / Chroma pro lightshows without rewarding unaligned spam.
    dur_min = max(1e-6, dur / 60.0)
    box_types = sum(
        1
        for k in ("lightColorEventBoxGroups", "lightRotationEventBoxGroups", "lightTranslationEventBoxGroups")
        if data.get(k)
    )
    v3_box_depth = 0.55 * _clip((len(box_beats) / dur_min) / 80.0) + 0.45 * (box_types / 3.0)
    chroma_depth = _clip(((len(chroma_light_evs) + len(custom_events)) / dur_min) / 60.0)
    adv_raw = max(v3_box_depth, chroma_depth)
    # Require genuine musical alignment so dummy/random EventBox/Chroma spam earns near zero
    adv_lighting_score = adv_raw * (0.25 + 0.75 * max(ev_align_excess, _clip(ev_corr / 0.65)))

    # (f) Palette architecture & musically justified V3 staging (10%)
    pal = _extract_palette(info, profile, extra_colors)
    sL, sR = pal["saber_left"], pal["saber_right"]
    eL, eR = pal["scene_left"], pal["scene_right"]
    bL, bR = pal["boost_left"], pal["boost_right"]

    if all(v is not None for v in (sL, sR, eL, eR)):
        assert sL is not None and sR is not None and eL is not None and eR is not None
        s_contrast = _clip(float(np.linalg.norm(sL - sR)) / 0.70)
        se_sep = _clip(
            0.5 * (float(np.linalg.norm(sL - eL)) + float(np.linalg.norm(sR - eR))) / 0.22
        )
        if bL is not None and bR is not None:
            b_sep = _clip(
                0.5 * (float(np.linalg.norm(bL - eL)) + float(np.linalg.norm(bR - eR))) / 0.35
            )
            boost_used = any(e.get("et") == 5 and int(e.get("i", 0)) == 1 for e in events)
            b_credit = b_sep * (1.0 if boost_used else 0.20)
        else:
            b_credit = 0.0
        palette_score = 0.35 * s_contrast + 0.35 * se_sep + 0.30 * b_credit
    else:
        palette_score = 0.10

    arcs = data.get("sliders", []) or []
    chains = data.get("burstSliders", []) or []
    obstacles = data.get("obstacles", []) or []

    if arcs:
        ft = features["frame_times"]
        fh = features["frame_harm"]
        arc_hr: list[float] = []
        for arc in arcs:
            t0 = clock.seconds(float(arc["b"]))
            t1 = clock.seconds(float(arc["tb"]))
            mask = (ft >= t0) & (ft <= t1)
            if mask.any():
                arc_hr.append(float(np.mean(fh[mask])))
        mean_hr = float(np.mean(fh))
        arc_score = (
            _clip(0.45 + (float(np.mean(arc_hr)) - mean_hr) * 2.2)
            if arc_hr
            else 0.30
        )
    else:
        arc_score = 0.15

    if chains:
        env = features["env_comb"]
        fs_e = features["sr_proc"] / float(features["hop"])
        c_idx = [
            int(np.clip(round(clock.seconds(float(c["b"])) * fs_e), 0, len(env) - 1))
            for c in chains
        ]
        c_val = float(
            np.mean([env[max(0, i - 3) : min(len(env), i + 4)].max() for i in c_idx])
        )
        chain_score = _clip(c_val / max(1e-6, float(np.quantile(env, 0.85))))
    else:
        chain_score = 0.15

    # Reward walls when their entrances align with musical novelty boundaries (not binary presence!)
    if obstacles and len(nov) >= 4:
        obs_t = np.asarray([clock.seconds(float(o["b"])) for o in obstacles], dtype=float)
        obs_w = np.clip((obs_t // float(features["sec_len"])).astype(int), 0, len(nov) - 1)
        top_nov_thresh = float(np.quantile(nov, 0.70))
        wall_align = float(np.mean(nov[obs_w] >= top_nov_thresh))
        wall_score = _clip(0.25 + 0.75 * wall_align)
    else:
        wall_score = 0.15

    staging_score = 0.40 * arc_score + 0.30 * chain_score + 0.30 * wall_score

    raw_score = (
        0.20 * align_score
        + 0.20 * dyn_score
        + 0.18 * choreo_score
        + 0.16 * expr_score
        + 0.16 * adv_lighting_score
        + 0.05 * palette_score
        + 0.05 * staging_score
    )
    score = _clip(raw_score) ** float(PARAMETERS["gamma_presentation"])

    evidence = {
        "lighting_mode": mode_used,
        "standard_light_events": len(light_evs),
        "v3_eventbox_groups": box_groups,
        "chroma_or_custom_events": len(chroma_light_evs) + len(custom_events),
        "timestamps_per_minute": round(rate_per_min, 1),
        "light_energy_correlation": round(ev_corr, 4),
        "light_brightness_contrast_p90_p10": round(contrast_range, 4),
        "light_attack_alignment_50ms": round(ev_align_50, 4),
        "light_attack_excess_50ms": round(ev_align_excess, 4),
        "lr_laser_independence": round(lr_indep, 4),
        "brightness_f_std": round(f_std, 4),
        "align_score": round(align_score, 4),
        "dynamic_score": round(dyn_score, 4),
        "choreography_score": round(choreo_score, 4),
        "expressive_vocab_score": round(expr_score, 4),
        "advanced_v3_chroma_score": round(adv_lighting_score, 4),
        "palette_score": round(palette_score, 4),
        "staging_score": round(staging_score, 4),
        "v3_elements": {"arcs": len(arcs), "chains": len(chains), "obstacles": len(obstacles)},
    }
    return _axis_result(
        score,
        evidence,
        [
            "Pro-headroom calibration: vanilla V2 basic shows top out around ~55-60; 75-95+ requires high-density multi-channel contrast and V3 EventBox / Chroma mastery.",
            "Thematic aesthetic fit with cover art still requires human visual review.",
        ],
    )


def _compute_caps(axes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    caps: list[dict[str, Any]] = []

    flow_ev = (axes.get("choreography_flow") or {}).get("evidence") or {}
    assessed = int(flow_ev.get("assessed") or 0)
    fast_breaks = int(flow_ev.get("fast_parity_breaks") or 0)
    if assessed >= 8 and fast_breaks / assessed >= float(PARAMETERS["pervasive_parity_break_ratio"]):
        caps.append(
            {
                "code": "pervasive_fast_parity_breaks",
                "maximum": float(PARAMETERS["cap_max_fast_parity_breaks"]),
                "assessed": assessed,
                "fast_parity_breaks": fast_breaks,
                "reason": "large share of transitions violate FH/BH hand parity at fast gaps",
            }
        )

    str_ev = (axes.get("structure_dynamics") or {}).get("evidence") or {}
    aud = int(str_ev.get("audible_windows") or 0)
    empty = str_ev.get("empty_audible_windows")
    if aud > 0 and empty is not None and empty / aud >= float(PARAMETERS["major_unmapped_ratio"]):
        caps.append(
            {
                "code": "major_unmapped_audible_sections",
                "maximum": float(PARAMETERS["cap_max_major_unmapped"]),
                "audible_windows": aud,
                "empty_audible_windows": int(empty),
                "reason": "at least half of audible track sections are left unmapped",
            }
        )
    return caps


def _apply_caps(score: float | None, caps: list[dict[str, Any]]) -> float | None:
    if score is None:
        return None
    maxima = [float(c["maximum"]) for c in caps if c.get("maximum") is not None]
    return min(score, *maxima) if maxima else score


# ---------------------------------------------------------------------------
# Synthetic Slop Baselines (for track-bias normalization & anti-slop audits)
# ---------------------------------------------------------------------------

def generate_beatsage_slop(
    features: dict[str, Any], bpm: float, target_nps: float = 3.2
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate a synthetic BeatSage-like onset-snapped random-parity baseline."""
    rng = np.random.default_rng(42)
    atks = features["atk_times"]
    strengths = features["atk_strengths"]
    n_target = int(target_nps * features["duration"])
    if len(atks) > n_target > 0:
        chosen = atks[np.sort(np.argsort(strengths)[-n_target:])]
    else:
        chosen = atks

    filtered: list[float] = []
    for t in chosen:
        if not filtered or float(t) - filtered[-1] >= 0.16:
            filtered.append(float(t))

    notes: list[dict[str, Any]] = []
    state = {0: 0, 1: 0}
    for idx, t in enumerate(filtered):
        c = idx % 2
        d = int(rng.choice([1, 6, 7])) if state[c] == 0 else int(rng.choice([0, 4, 5]))
        state[c] ^= 1
        x = int(rng.choice([0, 1])) if c == 0 else int(rng.choice([2, 3]))
        y = int(rng.choice([0, 1, 2]))
        notes.append({"b": round(t * bpm / 60.0, 3), "x": x, "y": y, "c": c, "d": d, "a": 0})

    max_b = int(features["duration"] * bpm / 60.0)
    evs = [
        {"b": float(b), "et": et, "i": 2 if (b // 4) % 2 == 0 else 6, "f": 1.0}
        for b in range(0, max_b, 4)
        for et in range(5)
    ]
    info = {
        "beatsPerMinute": bpm,
        "colorSchemes": [
            {
                "useOverride": True,
                "colorScheme": {
                    "saberAColor": {"r": 0.9, "g": 0.2, "b": 0.2},
                    "saberBColor": {"r": 0.2, "g": 0.4, "b": 0.9},
                    "environmentColor0": {"r": 0.9, "g": 0.2, "b": 0.2},
                    "environmentColor1": {"r": 0.2, "g": 0.4, "b": 0.9},
                    "environmentColor0Boost": {"r": 0.9, "g": 0.2, "b": 0.2},
                    "environmentColor1Boost": {"r": 0.2, "g": 0.4, "b": 0.9},
                },
            }
        ],
        "difficultyBeatmapSets": [
            {
                "_beatmapCharacteristicName": "Standard",
                "_difficultyBeatmaps": [
                    {
                        "_beatmapFilename": "ExpertPlus.dat",
                        "_noteJumpMovementSpeed": 16,
                        "_noteJumpStartBeatOffset": 0,
                    }
                ],
            }
        ],
    }
    dat = {
        "version": "3.0.0",
        "colorNotes": notes,
        "bombNotes": [],
        "obstacles": [],
        "sliders": [],
        "burstSliders": [],
        "basicBeatmapEvents": evs,
    }
    return dat, info


def generate_metronome_slop(
    features: dict[str, Any], bpm: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate a synthetic rigid 8-note L-R-L-R loop baseline."""
    loop = [
        (0, 1, 0, 1), (1, 2, 0, 1), (0, 1, 2, 0), (1, 2, 2, 0),
        (0, 0, 1, 6), (1, 3, 1, 7), (0, 0, 2, 4), (1, 3, 2, 5),
    ]
    max_b = int(features["duration"] * bpm / 60.0)
    step = 0.5 if bpm < 120.0 else 1.0
    notes: list[dict[str, Any]] = []
    b = 4.0
    idx = 0
    while b < max_b - 4:
        c, x, y, d = loop[idx % len(loop)]
        notes.append({"b": b, "x": x, "y": y, "c": c, "d": d, "a": 0})
        b += step
        idx += 1
    evs = [
        {"b": float(b), "et": et, "i": 2, "f": 1.0}
        for b in range(0, max_b, 8)
        for et in range(5)
    ]
    _, info = generate_beatsage_slop(features, bpm)
    dat = {
        "version": "3.0.0",
        "colorNotes": notes,
        "bombNotes": [],
        "obstacles": [],
        "sliders": [],
        "burstSliders": [],
        "basicBeatmapEvents": evs,
    }
    return dat, info


# ---------------------------------------------------------------------------
# Main package assessment API (drop-in compatible with BeatBench)
# ---------------------------------------------------------------------------

def _find_profile(info: dict[str, Any], diff_name: str) -> dict[str, Any]:
    for group in info.get("difficultyBeatmapSets", []) or []:
        for entry in group.get("_difficultyBeatmaps", group.get("difficultyBeatmaps", [])) or []:
            fname = entry.get("_beatmapFilename", entry.get("beatmapFilename"))
            if fname == diff_name:
                return entry
    return {}


def _assess_single_difficulty(
    data: dict[str, Any],
    info: dict[str, Any],
    profile: dict[str, Any],
    features: dict[str, Any] | None,
    target_nps: float | None = None,
    extra_colors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = normalize_beatmap(data)
    bpm = float(info.get("beatsPerMinute", info.get("_beatsPerMinute", 0)) or 0)
    try:
        clock = BeatClock(bpm, data.get("bpmEvents", []))
    except (TypeError, ValueError, KeyError) as exc:
        return {"experimental_score": None, "gameplay_score": None, "reason": str(exc)}

    hits = discrete_hits(data)
    axes: dict[str, dict[str, Any]] = {
        "choreography_flow": _score_choreography_flow(data, hits, clock),
    }

    if features is not None:
        axes["musicality"] = _score_musicality(data, hits, clock, features)
        axes["motif_development"] = _score_motif_development(data, clock, features)
        axes["structure_dynamics"] = _score_structure_dynamics(hits, clock, features)
        axes["readability"] = _score_readability(data, hits, clock, profile, features)
        axes["presentation_staging"] = _score_presentation_staging(
            data, info, profile, clock, features, extra_colors=extra_colors
        )
    else:
        for key in (
            "musicality",
            "motif_development",
            "structure_dynamics",
            "readability",
            "presentation_staging",
        ):
            axes[key] = _axis_result(
                None, {}, ["Audio unavailable; no weight renormalization."]
            )

    raw_full = geometric_score(axes, WEIGHTS)
    raw_play = geometric_score(axes, GAMEPLAY_WEIGHTS)
    caps = _compute_caps(axes)
    capped_full = _apply_caps(raw_full, caps)
    capped_play = _apply_caps(raw_play, caps)

    actual_nps = (axes.get("structure_dynamics") or {}).get("evidence", {}).get("actual_nps")
    within_tol = (
        None
        if target_nps is None or actual_nps is None
        else abs(float(actual_nps) - float(target_nps))
        <= float(target_nps) * float(PARAMETERS["density_tolerance"])
    )

    return {
        "axes": axes,
        "base_geometric_score": round(raw_full, 2) if raw_full is not None else None,
        "experimental_score": round(capped_full, 2) if capped_full is not None else None,
        "experimental_score_100": round(capped_full, 2) if capped_full is not None else None,
        "gameplay_score": round(capped_play, 2) if capped_play is not None else None,
        "caps": caps,
        "requirements": {
            "target_nps": target_nps,
            "actual_nps": actual_nps,
            "within_density_tolerance": within_tol,
        },
        "unrated_axes": [k for k, v in axes.items() if v.get("score") is None],
    }


def assess_package_v7(
    pkg: Any,
    diagnostics: dict[str, Any] | None = None,
    target_nps: float | None = None,
    extra_colors: dict[str, Any] | None = None,
    with_slop_baseline: bool = False,
) -> dict[str, Any]:
    """Evaluate a BeatBench GeneratedPackage with experimental-v7.0.

    ``diagnostics`` is accepted for drop-in signature compatibility with v6's
    ``assess_package(pkg, diagnostics, target_nps)``.
    """
    del diagnostics
    features: dict[str, Any] | None = None
    audio_error: str | None = None
    if getattr(pkg, "audio_path", None) is not None:
        try:
            path = Path(pkg.audio_path).resolve()
            st = path.stat()
            features = _extract_audio_features(str(path), st.st_size, st.st_mtime_ns)
        except Exception as exc:
            audio_error = f"{type(exc).__name__}: {exc}"

    raw_info = dict(pkg.info)
    info = {k[1:] if k.startswith("_") else k: v for k, v in raw_info.items()}

    reviews: dict[str, dict[str, Any]] = {}
    for diff_name, diff_data in pkg.difficulties.items():
        profile = _find_profile(info, diff_name)
        reviews[diff_name] = _assess_single_difficulty(
            diff_data,
            info,
            profile,
            features,
            target_nps=target_nps,
            extra_colors=extra_colors,
        )

    full_vals = [r.get("experimental_score_100") for r in reviews.values()]
    play_vals = [r.get("gameplay_score") for r in reviews.values()]
    overall_full = (
        min(full_vals) if full_vals and all(v is not None for v in full_vals) else None
    )
    overall_play = (
        min(play_vals) if play_vals and all(v is not None for v in play_vals) else None
    )

    slop_baselines: dict[str, Any] | None = None
    if with_slop_baseline and features is not None:
        bpm = float(info.get("beatsPerMinute", 120.0) or 120.0)
        bs_dat, bs_info = generate_beatsage_slop(features, bpm, target_nps or 3.2)
        ml_dat, ml_info = generate_metronome_slop(features, bpm)
        bs_res = _assess_single_difficulty(
            bs_dat, bs_info, _find_profile(bs_info, "ExpertPlus.dat"), features
        )
        ml_res = _assess_single_difficulty(
            ml_dat, ml_info, _find_profile(ml_info, "ExpertPlus.dat"), features
        )
        bs_score = bs_res.get("experimental_score_100")
        ml_score = ml_res.get("experimental_score_100")
        max_slop = max(
            [s for s in (bs_score, ml_score) if s is not None], default=None
        )
        slop_baselines = {
            "beatsage_slop_score": bs_score,
            "metronome_slop_score": ml_score,
            "v7_over_best_slop": (
                round(overall_full - max_slop, 2)
                if overall_full is not None and max_slop is not None
                else None
            ),
        }

    return {
        "version": VERSION,
        "score_kind": "uncalibrated_machine_proxy_0_100",
        "calibration_status": "awaiting_blind_player_ratings",
        "quality_score": None,
        "experimental_score": overall_full,
        "gameplay_score": overall_play,
        "slop_baselines": slop_baselines,
        "audio_error": audio_error,
        "audio_decoded_seconds": round(features["duration"], 3) if features else None,
        "audio_truncated": bool(features["truncated"]) if features else None,
        "difficulty_policy": "minimum; each difficulty is also reported",
        "difficulty_assessments": reviews,
        "weights": WEIGHTS,
        "gameplay_weights": GAMEPLAY_WEIGHTS,
        "parameters": PARAMETERS,
        "code_sha256": CODE_SHA256,
        "interpretation": (
            "BeatBench experimental-v7.0 uncalibrated offline proxy on 0-100. "
            "Combines HPSS multi-layer musicality, true FH/BH parity & row ergonomics, "
            "Mel+Chroma SSM motif development, relative dynamic breathing, readability, "
            "and authored lighting/staging. Both full and gameplay-only scores are reported."
        ),
    }


# ---------------------------------------------------------------------------
# Standalone ZIP / Directory loader & CLI runner
# ---------------------------------------------------------------------------

class _SimplePackage:
    """Minimal duck-typed substitute for beatbench.types.GeneratedPackage."""

    def __init__(
        self,
        info: dict[str, Any],
        difficulties: dict[str, dict[str, Any]],
        audio_path: Path,
    ):
        self.info = info
        self.difficulties = difficulties
        self.audio_path = audio_path


def _safe_ref(root: Path, filename: str) -> Path:
    rel = PurePosixPath(filename.replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts or ":" in filename:
        raise ValueError(f"Unsafe map file reference: {filename!r}")
    target = root.joinpath(*rel.parts).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise FileNotFoundError(f"Missing referenced file: {filename!r}")
    return target


def _load_from_info(info_path: Path) -> tuple[_SimplePackage, dict[str, Any]]:
    raw = json.loads(info_path.read_text(encoding="utf-8-sig"))
    info = {k[1:] if k.startswith("_") else k: v for k, v in raw.items()}
    root = info_path.parent
    audio_path = _safe_ref(root, info["songFilename"])

    difficulties: dict[str, dict[str, Any]] = {}
    for group in info.get("difficultyBeatmapSets", []) or []:
        char = group.get("_beatmapCharacteristicName", group.get("beatmapCharacteristicName"))
        if char != "Standard":
            continue
        for entry in group.get("_difficultyBeatmaps", group.get("difficultyBeatmaps", [])) or []:
            fname = entry.get("_beatmapFilename", entry.get("beatmapFilename"))
            if not fname:
                continue
            dpath = _safe_ref(root, fname)
            difficulties[fname] = normalize_beatmap(
                json.loads(dpath.read_text(encoding="utf-8-sig"))
            )
    if not difficulties:
        raise ValueError("No supported Standard difficulties found")

    extra_colors: dict[str, Any] = {}
    for color_file in ("saber_colors.json", "scene_colors.json"):
        cp = root / color_file
        if cp.is_file():
            try:
                extra_colors[color_file] = json.loads(cp.read_text(encoding="utf-8-sig"))
            except Exception:
                pass

    return _SimplePackage(info, difficulties, audio_path), extra_colors


def assess_source_v7(
    source: Path,
    target_nps: float | None = None,
    with_slop_baseline: bool = False,
) -> dict[str, Any]:
    """Load a map ZIP, map directory, or Info.dat and run experimental-v7.0."""
    source = source.resolve()
    if source.is_file() and source.name.lower() == "info.dat":
        pkg, extra = _load_from_info(source)
        res = assess_package_v7(
            pkg, target_nps=target_nps, extra_colors=extra, with_slop_baseline=with_slop_baseline
        )
        res["song"] = pkg.info.get("songName")
        res["mapper"] = pkg.info.get("levelAuthorName")
        res["source"] = str(source)
        return res

    if source.is_dir():
        infos = [p for p in source.iterdir() if p.is_file() and p.name.lower() == "info.dat"]
        if infos:
            return assess_source_v7(
                infos[0], target_nps=target_nps, with_slop_baseline=with_slop_baseline
            )
        raise ValueError(f"Directory does not contain Info.dat: {source}")

    if source.suffix.lower() != ".zip":
        raise ValueError(f"Expected a .zip, Info.dat, or map directory: {source}")

    with tempfile.TemporaryDirectory(prefix="beatbench-v7-") as tmp:
        root = Path(tmp).resolve()
        with zipfile.ZipFile(source) as zf:
            members = zf.infolist()
            if len(members) > 10000 or sum(m.file_size for m in members) > 512 * 1024 ** 2:
                raise ValueError("Archive exceeds safety limits")
            for m in members:
                rel = PurePosixPath(m.filename.replace("\\", "/"))
                if rel.is_absolute() or ".." in rel.parts or ":" in m.filename:
                    raise ValueError(f"Unsafe archive entry: {m.filename!r}")
                target = root.joinpath(*rel.parts).resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"Archive path escape: {m.filename!r}")
                if m.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(m) as src, target.open("wb") as dst:
                        while chunk := src.read(1024 * 1024):
                            dst.write(chunk)

        infos = [p for p in root.rglob("*") if p.is_file() and p.name.lower() == "info.dat"]
        if len(infos) != 1:
            raise ValueError(f"Archive must contain exactly one Info.dat (found {len(infos)})")
        pkg, extra = _load_from_info(infos[0])
        res = assess_package_v7(
            pkg, target_nps=target_nps, extra_colors=extra, with_slop_baseline=with_slop_baseline
        )
        res["song"] = pkg.info.get("songName")
        res["mapper"] = pkg.info.get("levelAuthorName")
        res["source"] = str(source)
        return res


def _discover_targets(inputs: list[str], include_v2: bool) -> list[Path]:
    targets: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            targets.append(p)
        elif p.is_dir():
            if any(c.is_file() and c.name.lower() == "info.dat" for c in p.iterdir()):
                targets.append(p)
            else:
                zips = sorted(p.rglob("*.zip"))
                for z in zips:
                    if not include_v2 and z.stem.endswith("-v2"):
                        continue
                    targets.append(z)
    return targets


def _flatten_row(source: Path, result: dict[str, Any]) -> dict[str, Any]:
    diffs = result.get("difficulty_assessments") or {}
    # Pick lowest-scoring difficulty (matching minimum policy) for per-axis summary
    chosen: dict[str, Any] = {}
    if diffs:
        chosen = min(
            diffs.values(),
            key=lambda d: (
                d.get("experimental_score_100") is None,
                d.get("experimental_score_100") if d.get("experimental_score_100") is not None else 0.0,
            ),
        )
    axes = chosen.get("axes") or {}
    slop = result.get("slop_baselines") or {}
    phase = ((axes.get("musicality") or {}).get("evidence") or {}).get("tempo_and_phase") or {}
    return {
        "source": str(source),
        "song": result.get("song") or source.stem,
        "mapper": result.get("mapper") or "",
        "v7_full": result.get("experimental_score"),
        "v7_gameplay": result.get("gameplay_score"),
        "musicality": (axes.get("musicality") or {}).get("score"),
        "choreography_flow": (axes.get("choreography_flow") or {}).get("score"),
        "motif_development": (axes.get("motif_development") or {}).get("score"),
        "structure_dynamics": (axes.get("structure_dynamics") or {}).get("score"),
        "readability": (axes.get("readability") or {}).get("score"),
        "presentation_staging": (axes.get("presentation_staging") or {}).get("score"),
        "v7_over_slop": slop.get("v7_over_best_slop"),
        "bpm_err_pct": phase.get("nearest_harmonic_bpm_error_pct"),
        "phase_ms": phase.get("best_phase_offset_ms"),
        "caps": ",".join(c["code"] for c in (chosen.get("caps") or [])),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run BeatBench experimental-v7.0 scoring on map ZIPs or folders."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Map ZIPs, Info.dat files, map folders, or root directories containing ZIPs.",
    )
    parser.add_argument("--target-nps", type=float, default=None, help="Optional target NPS.")
    parser.add_argument(
        "--with-slop-baseline",
        action="store_true",
        help="Also score synthetic BeatSage & Metronome baselines on each track.",
    )
    parser.add_argument(
        "--include-v2",
        action="store_true",
        help="Include *-v2.zip archives when scanning directories recursively.",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional output CSV path.")
    parser.add_argument("--json", type=Path, default=None, help="Optional full JSON report path.")
    args = parser.parse_args(argv)

    targets = _discover_targets(args.paths, include_v2=args.include_v2)
    if not targets:
        print("No map ZIPs or directories found.", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    full_reports: list[dict[str, Any]] = []
    for target in targets:
        try:
            res = assess_source_v7(
                target,
                target_nps=args.target_nps,
                with_slop_baseline=args.with_slop_baseline,
            )
            full_reports.append(res)
            rows.append(_flatten_row(target, res))
        except Exception as exc:
            print(f"[ERROR] {target}: {type(exc).__name__}: {exc}", file=sys.stderr)

    rows.sort(
        key=lambda r: (r["v7_full"] is not None, r["v7_full"] if r["v7_full"] is not None else -1.0),
        reverse=True,
    )

    # Pretty console table
    header = (
        f"{'Song':22s} | {'v7':>6s} | {'Play':>6s} | {'Mus':>5s} | {'Flow':>5s} | "
        f"{'Motif':>5s} | {'Struc':>5s} | {'Read':>5s} | {'Stage':>5s} | {'+Slop':>6s} | {'Phase':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        fmt = lambda v, w=5: f"{v:{w}.1f}" if isinstance(v, (int, float)) else f"{'—':>{w}s}"
        fmt2 = lambda v, w=6: f"{v:{w}.2f}" if isinstance(v, (int, float)) else f"{'—':>{w}s}"
        print(
            f"{str(r['song'])[:22]:22s} | {fmt2(r['v7_full'])} | {fmt2(r['v7_gameplay'])} | "
            f"{fmt(r['musicality'])} | {fmt(r['choreography_flow'])} | "
            f"{fmt(r['motif_development'])} | {fmt(r['structure_dynamics'])} | "
            f"{fmt(r['readability'])} | {fmt(r['presentation_staging'])} | "
            f"{fmt(r['v7_over_slop'], 6)} | {fmt(r['phase_ms'], 6)}"
        )

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved CSV summary to {args.csv}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(full_reports, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Saved full JSON diagnostics to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())