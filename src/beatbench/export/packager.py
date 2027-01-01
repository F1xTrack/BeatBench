"""Zip packaging of a GeneratedPackage into an uploadable BeatSaber map."""
from __future__ import annotations

import copy
import json
import re
import zipfile
from pathlib import Path

from ..types import GeneratedPackage

_ILLEGAL_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

# Official base-game environments. The info prompt asks the model to pick one of
# these for the track instead of defaulting to DefaultEnvironment.
BASE_GAME_ENVIRONMENTS = frozenset({
    "DefaultEnvironment", "TriangleEnvironment", "NiceEnvironment",
    "BigMirrorEnvironment", "DragonsEnvironment", "KaleidoscopeEnvironment",
    "InterscopeEnvironment", "SkrillexEnvironment", "BillieEnvironment",
    "HalloweenEnvironment", "GagaEnvironment", "WeaveEnvironment",
    "PyroEnvironment", "EDMEnvironment", "TheSecondEnvironment",
    "LizzoEnvironment", "TheWeekndEnvironment", "RockMixtapeEnvironment",
    "Dragons2Environment", "PanicEnvironment", "BTSEnvironment",
    "KpopEnvironment", "ColliderEnvironment", "BritneyEnvironment",
    "MonstercatEnvironment", "Monstercat2Environment", "CrabRaveEnvironment",
    "GlassDesertEnvironment",
})


def resolve_environment(info: dict, fallback: str = "DefaultEnvironment") -> str:
    """Return the model's environment choice, ignoring empty/placeholder values.

    The info prompt uses an angle-bracket placeholder, so a model that copies the
    skeleton verbatim must not leak "<...>" into Info.dat. Unknown or non-base-game
    names fall back too, because they would not load in the base game.
    """
    raw = info.get("environmentName")
    if isinstance(raw, str):
        name = raw.strip()
        if name and not (name.startswith("<") and name.endswith(">")):
            for known in BASE_GAME_ENVIRONMENTS:
                if known.casefold() == name.casefold():
                    return known
    return fallback


def sanitize_folder(name: str) -> str:
    cleaned = _ILLEGAL_CHARS.sub("_", name).rstrip(". ")
    return cleaned or "_"


def _valid_saber_colors(value) -> bool:
    return (isinstance(value, dict)
            and isinstance(value.get("left"), list)
            and isinstance(value.get("right"), list))


def _game_info(info: dict) -> dict:
    """Serialize the trial's internal Info convention as Beat Saber Info 2.2."""
    defaults = {"songSubName": "", "levelAuthorName": "", "shuffle": 0, "shufflePeriod": 0.5,
                "previewStartTime": 0, "previewDuration": 10, "songTimeOffset": 0}
    return {"_" + key.removeprefix("_"): value for key, value in (defaults | info).items()}


def build_zip(pkg: GeneratedPackage, out_dir: Path, stem: str, *, scene_bundle: Path | None = None,
              game_info: bool = False) -> Path:
    folder = sanitize_folder(
        f"{pkg.info.get('songAuthorName') or 'Unknown Artist'}"
        f" - {pkg.info['songName']}")
    info = copy.deepcopy(pkg.info)
    info["environmentName"] = resolve_environment(info)
    saber_colors = info.pop("saberColors", None)
    scene_colors = info.pop("sceneColors", None)
    zip_path = out_dir / f"{stem}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{folder}/Info.dat", json.dumps(_game_info(info) if game_info else info))
        if scene_bundle is not None:
            z.write(scene_bundle, f"{folder}/bundleWindows2021.vivify")
        if _valid_saber_colors(saber_colors):
            z.writestr(
                f"{folder}/saber_colors.json",
                json.dumps({"left": saber_colors["left"],
                            "right": saber_colors["right"]}))
        if _valid_saber_colors(scene_colors):
            z.writestr(f"{folder}/scene_colors.json", json.dumps(scene_colors))
        for name, dat in pkg.difficulties.items():
            z.writestr(f"{folder}/{name}", json.dumps(dat))
        z.write(pkg.audio_path,
                f"{folder}/{pkg.info.get('songFilename') or 'song.ogg'}")
        if pkg.cover_path:
            z.write(pkg.cover_path, f"{folder}/{pkg.info['coverImageFilename']}")
    return zip_path
