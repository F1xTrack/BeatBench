"""Agent scene briefs and evidence. No model-supplied Unity code runs on the host."""
from dataclasses import dataclass
import json
from pathlib import Path

from ..types import GeneratedPackage
from .representations import sha256

BRIEFS = {
    "none": "",
    "lite": "Keep the original venue. Add just a couple of thematic accents that respond to the music.",
    "medium": "Replace the stock scenery with a custom stage. Keep the familiar Beat Saber lane, scale and visual language.",
    "high": "Build an immersive world around the player. Give it depth, landmarks and transitions between distinct places that follow the song.",
}
BUNDLE = "bundleWindows2021.vivify"


@dataclass(frozen=True)
class ScenePack:
    bundle: Path
    digest: str
    crc: int
    prefabs: tuple[str, ...]
    names: tuple[str, ...]


def load_pack(path: Path) -> ScenePack:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("bundle_file") != BUNDLE:
        raise ValueError("Expected a Windows2021 Vivify manifest")
    bundle = path.parent / BUNDLE
    if not bundle.is_file():
        bundle = path.parent / "bundle-output" / BUNDLE
    if not bundle.stat().st_size or sha256(bundle) != data.get("bundle_sha256"):
        raise ValueError("Bundle SHA-256 mismatch")
    crc = data.get("bundle_crc")
    if type(crc) is not int or not 0 <= crc <= 0xffffffff:
        raise ValueError("Missing Unity CRC")
    assets = [a for a in data.get("assets", []) if isinstance(a, dict)
              and isinstance(a.get("vivify_asset_path"), str)]
    prefabs = tuple(a["vivify_asset_path"] for a in assets)
    names = tuple(Path(a.get("source_model_path") or a["vivify_asset_path"]).stem for a in assets)
    if not prefabs or not all(p.endswith(".prefab") and ".." not in p for p in prefabs):
        raise ValueError("Missing or invalid prefab paths")
    return ScenePack(bundle, data["bundle_sha256"], crc, prefabs, names)


def instructions(mode: str, pack: ScenePack | None) -> str:
    if mode == "none":
        return ""
    assets = ("Use only these InstantiatePrefab assets (path: description): "
              + json.dumps(dict(zip(pack.prefabs, pack.names)))
              if pack else "No prefab bundle is provided. Use bundle-free effects and scene geometry.")
    return (
        f"\n{mode.title()} Vivify: {BRIEFS[mode]} Keep notes visible and comfortable to read. "
        'Declare "Vivify" in the difficulty entry’s _customData._requirements. '
        'Use real Vivify events in difficulty.customData.customEvents. ' + assets
    )


def scene_evidence(pkg: GeneratedPackage, mode: str, pack: ScenePack | None) -> dict:
    group, = pkg.info["difficultyBeatmapSets"]
    profile, = group["_difficultyBeatmaps"]
    requirements = profile.get("_customData", {}).get("_requirements", [])
    declared = isinstance(requirements, list) and "Vivify" in requirements
    data, = pkg.difficulties.values()
    events = data.get("customData", {}).get("customEvents", [])
    if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
        raise ValueError("Malformed custom events")
    prefabs = [e["d"].get("asset") for e in events if e.get("t") == "InstantiatePrefab"]
    if any(not pack or path not in pack.prefabs for path in prefabs):
        raise ValueError("Unresolved Vivify asset reference")
    if prefabs:
        pkg.info.setdefault("_customData", {})["_assetBundle"] = {"_windows2021": pack.crc}
    settings = sum(e.get("t") == "SetRenderingSettings" and isinstance(e.get("d"), dict)
                   and any(e["d"].get(k) for k in ("renderSettings", "qualitySettings", "xrSettings"))
                   for e in events)
    if mode == "none":
        status = "unprompted" if declared or settings or prefabs else "not_requested"
    else:
        status = "needs_playtest" if declared and (settings or prefabs) else "missing"
    return {"status": status, "declared": declared, "settings_events": settings,
            "prefab_instances": len(prefabs), "distinct_prefabs": len(set(prefabs))}
