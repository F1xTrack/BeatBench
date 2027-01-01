"""Publishable fields only. Keep failed attempts alongside matching rated runs."""
from collections import Counter, defaultdict
from html import escape
import json
import math
from pathlib import Path
from statistics import median

from .trials import CLIENTS


def _condition(run):
    fields = ("protocol", "track", "client", "model", "provider_host", "signal", "difficulty",
              "prompt_style", "vivify", "bundle_sha256", "timeout_s", "scorer", "brief_sha256",
              "scorer_sha256", "baseline_sha256", "egress")
    keys = {k: run.get(k) for k in fields}
    isolation = run.get("sandbox", {}).get("isolation", {})
    for key in ("image_id", "proxy_image_id"):
        keys[key] = isolation.get(key)
    for name in ("song.ogg", "cover.png", "prompt.txt"):
        keys[name.split(".")[0] + "_sha256"] = run["input_sha256"][name]
    return keys


def summarize(root: Path) -> dict:
    groups = defaultdict(list)
    seen = set()
    for path in sorted(root.glob("*/*/trial.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["status"] == "preview":
            continue
        if (run["id"] in seen or run["protocol"] != "three-tracks-v1"
                or run["client"] not in CLIENTS.get(run["track"], ())
                or run["status"] not in ("running", "ok", "invalid", "failed", "unrated")):
            raise ValueError(f"Unknown or duplicate trial: {path}")
        seen.add(run["id"])
        if run["status"] == "ok":
            value = run.get("score")
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"Invalid score: {path}")
        groups[tuple(_condition(run).items())].append(run)
    rows = []
    for condition, runs in groups.items():
        scores = [r["score"] for r in runs if r["status"] == "ok"]
        rows.append({
            **dict(condition), "attempts": len(runs), "rated": len(scores),
            "median_score": median(scores) if scores else None,
            "statuses": dict(Counter(r["status"] for r in runs)),
            "scene_statuses": dict(Counter(r.get("scene", {}).get("status", "unknown") for r in runs)),
            "trial_ids": [r["id"] for r in runs],
        })
    return {"format": "beatbench-summary-v1", "groups": rows}


TRACKS = {"one-shot-api": "One-shot API", "native-cli": "Native CLI",
          "opencode-variation": "OpenCode Variation"}


def _entry(row):
    score = row["median_score"]
    display = "Unrated" if score is None else f"{score:.2f}"
    participant = " · ".join(str(row[k]) for k in ("client", "provider_host") if row[k])

    def counts(key):
        return escape(", ".join(f"{k}: {v}" for k, v in sorted(row[key].items())))

    scene = counts("scene_statuses") if row["vivify"] is not None else "—"
    return (f'<tr><th scope="row">{escape(row["model"])}<small>{escape(participant)}</small></th>'
            f'<td><b>{display}</b></td><td>{row["rated"]} / {row["attempts"]}</td>'
            f'<td>{counts("statuses")}</td><td>{scene}</td></tr>')


def render_board(report):
    """One table per exact task. All user-controlled text is HTML-escaped."""
    boards = {track: defaultdict(list) for track in TRACKS}
    variable = {"client", "model", "provider_host", "attempts", "rated", "median_score",
                "statuses", "scene_statuses", "trial_ids"}
    for row in report["groups"]:
        condition = tuple((k, v) for k, v in row.items() if k not in variable)
        boards[row["track"]][condition].append(row)
    parts = []
    for track, tables in boards.items():
        parts.append(f'<section id="{track}"><h2>{TRACKS[track]}</h2>')
        if not tables:
            parts.append('<p>No attempts published.</p>')
        for condition, rows in tables.items():
            spec = dict(condition)
            mode = {"none": "No Vivify", None: "Single request"}.get(
                spec["vivify"], f'{str(spec["vivify"]).title()} Vivify')
            access = f' · {spec["egress"]}' if spec["egress"] else ""
            label = (f'{mode} · {spec["prompt_style"]}{access} · {spec["difficulty"]} · '
                     f'{spec["timeout_s"]}s · {spec["scorer"]} · audio {spec["song_sha256"][:12]}')
            parts.append(f'<article><h3>{escape(label)}</h3><div><table><thead><tr>'
                         '<th>Model / client</th><th>Median</th><th>Rated / total</th>'
                         '<th>Attempts</th><th>Scene evidence</th></tr></thead><tbody>')
            rows.sort(key=lambda r: (r["median_score"] is None, -(r["median_score"] or 0), r["model"]))
            parts.extend(_entry(row) for row in rows)
            detail = escape(json.dumps(spec, indent=2))
            parts.append('</tbody></table></div><details><summary>Conditions and hashes</summary>'
                         f'<pre>{detail}</pre></details></article>')
        parts.append('</section>')
    template = Path(__file__).with_name("leaderboard.html").read_text(encoding="utf-8")
    return template.replace("<!--TABLES-->", "\n".join(parts))
