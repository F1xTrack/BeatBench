"""Build original modular scenery with the optional BeatForge Unity bridge."""
import argparse
import hashlib
import math
from pathlib import Path
import zipfile


def mesh(parts):
    """Join tapered, closed polygon prisms (center, radii, height, sides)."""
    lines = []
    start = 1
    for x, y, z, bottom, top, height, n in parts:
        for dy, radius in [(0, bottom), (height, top)]:
            for i in range(n):
                angle = math.tau * i / n
                lines.append(f"v {x + radius * math.cos(angle):.6f} {y + dy:.6f} "
                             f"{z + radius * math.sin(angle):.6f}")
        for i in range(n):
            a, b = start + i, start + (i + 1) % n
            lines.append(f"f {a} {a+n} {b+n} {b}")
        lines.append("f " + " ".join(str(start + i) for i in range(n)))
        lines.append("f " + " ".join(str(start + n + i) for i in reversed(range(n))))
        start += 2 * n
    return "\n".join(lines) + "\n"


def write_models(directory: Path) -> list[Path]:
    scenery = {
        "spire": [(0, 0, 0, .6, .32, 3, 6), (0, 3, 0, .32, .01, 1, 6)],
        "floating-island": [(0, -2, 0, .12, 2, 2, 9), (0, 0, 0, 2, 1.8, .2, 9)],
        "lantern": [(0, 0, 0, .12, .5, .55, 5), (0, .55, 0, .5, .12, .55, 5)],
        "stepped-platform": [(0, i * .3, 0, 2-i*.35, 2-i*.35, .3, 8) for i in range(4)],
        "skyline": [(i-3, 0, i % 2, .65, .60, h, 4)
                    for i, h in enumerate([2, 5, 3, 8, 4, 6, 2])],
        "crystal-grove": [(math.sin(i*2.4), 0, math.cos(i*2.4), .36, .01, 1+i*.21, 5)
                          for i in range(8)],
    }
    directory.mkdir(exist_ok=True, parents=True)
    paths = []
    for name, parts in scenery.items():
        path = directory / (name + ".zip")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(zipfile.ZipInfo(name + ".obj"), mesh(parts))
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--unity", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    args = parser.parse_args()
    from beatforge.vivify_bundle import VivifyModelInput, build_vivify_bundles
    sources = write_models(args.directory / "sources")
    models = [VivifyModelInput(hashlib.sha256(p.read_bytes()).hexdigest()[:20], p) for p in sources]
    manifest = build_vivify_bundles(models, unity_editor=args.unity, template_source=args.template,
                                    workspace=args.directory / "build")
    print(manifest["bundle_sha256"], manifest["bundle_size_bytes"], "bytes")


if __name__ == "__main__":
    main()
