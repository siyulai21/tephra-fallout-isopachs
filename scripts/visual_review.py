"""Collect full-grid findings before the atlas reduces them to bend counts."""

from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def findings(report):
    """Keep absolute flags at each level, even when both editions have the same count."""
    rows = {}
    screen = report["geological_screen"]
    for contour in report["contours"]:
        cm = contour["level_cm"]
        issues = []
        f = contour["footprint"]
        if f["status"] != "resolved":
            issues.append(f["status"])
        else:
            if not f["vent_inside"]:
                issues.append("vent outside")
            if f["detached"] or f["pockets"]:
                issues.append(dict(detached=f["detached"], pockets=f["pockets"]))
        for n, loop in enumerate(contour["loop_metrics"] or [], 1):
            for scale, turns in loop["by_scale"].items():
                for direction, key in (("inward", "inward_20"), ("outward", "outward_90")):
                    if turns[key]:
                        item = dict(loop=n, scale=scale, direction=direction, runs=turns[key],
                                    degrees=round(turns[f"max_{direction}_deg"], 2),
                                    **turns[f"{direction}_at"])
                        if direction == "inward":
                            item["deep_runs"] = turns["inward_45"]
                        issues.append(item)
        for key in ("repeated_oscillation_cm", "extreme_extension_cm", "review_lobes_cm"):
            issues.extend({key: pair} for pair in screen[key] if cm in pair)
        issues.extend(r for r in screen["measured_reversals"] if r["level_cm"] == cm)
        if issues:
            rows[f"{cm:g} cm"] = issues
    return rows


def collect(report, displayed):
    """Review the whole layer even if no quantitative threshold fires."""
    overview = dict(displayed_cm=list(displayed), peak=report["grid_peak"],
                    screen=report["geological_screen"]["disposition"])
    return {"map": overview, **findings(report)}


def _sheet(record):
    slug = record["slug"]
    paths = [ROOT / "data" / record["phases_file"], ROOT / f"docs/sections/{slug}.json",
             ROOT / f"docs/fits/{slug}.json", ROOT / f"docs/fits/{slug}.bin"]
    joint = ROOT / f"docs/phases/{slug}.json"
    if joint.exists():
        paths.append(joint)
    edition = sha256(b"".join(sha256(p.read_bytes()).digest() for p in paths)).hexdigest()
    return ROOT / "results" / "visual-review" / f"{slug}-{edition[:16]}.json"


def _digest(path, items):
    # Detect accidentally deleted findings or edits to the generated measurements.
    return sha256(json.dumps([path.name, items], sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(record, layers):
    path = _sheet(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    items = {f"{layer} / {name}": data for layer, rows in layers.items() for name, data in rows.items()}
    digest = _digest(path, items)
    if path.exists():
        if json.loads(path.read_bytes())["digest"] != digest:
            raise ValueError(f"Review criteria changed. Preserve the old sheet elsewhere before replacing {path}")
    else:
        reviews = {k: dict(finding=v, decision="", evidence="") for k, v in items.items()}
        path.write_text(json.dumps(dict(digest=digest, reviews=reviews), indent=2, allow_nan=False)
                        + "\n", encoding="utf-8")
    print(f"Visual review required for {len(layers)} maps. See {path.relative_to(ROOT)}")
    for layer, rows in layers.items():
        if len(rows) > 1:
            print(f"  {layer} — " + ", ".join(k for k in rows if k != "map"))
    print(f"Check with python -m scripts.publish_phases --check-review {record['slug']}")


def check(record):
    """Validate recorded decisions only. A person must evaluate the geological evidence."""
    path = _sheet(record)
    if not path.is_file():
        raise ValueError(f"No visual review for this edition at {path}")
    sheet = json.loads(path.read_bytes())
    rows = sheet["reviews"]
    if not rows or _digest(path, {k: v["finding"] for k, v in rows.items()}) != sheet["digest"]:
        raise ValueError(f"Visual review findings changed in {path}")
    pending = [key for key, row in rows.items()
               if row.get("decision") != "supported" or not isinstance(row.get("evidence"), str)
               or not row["evidence"].strip()]
    if pending:
        raise ValueError(f"{record['slug']} — pending or withheld visual review for {', '.join(pending)}")
    print(f"{record['slug']} — {len(rows)} visual decisions recorded")
