"""Keep calibrated phase sums, their observations and public pages on one edition."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from urllib.parse import quote

from src.empirical_isopach.joint_sps.evidence import POLICY
from src.empirical_isopach.joint_sps.fit import VOLUME_FACTOR
from src.empirical_isopach.thickness_area.terminal import SEGMENTED

ROOT = Path(__file__).resolve().parents[1]
ATLAS = "https://siyulai21.github.io/tephra-fallout-isopachs/"
NOTES = ROOT / "eruptions/phase-interpretations.json"
FILES = ROOT / "docs/phases"


SINGLES = ROOT / "docs/sections"


def load_single(record):
    """Verify that the published field targets this edition of the whole register."""
    slug = record["slug"]
    source = ROOT / "data" / record["phases_file"]
    raw = (SINGLES / (slug + ".json")).read_bytes()
    p = json.loads(raw)
    if (p.get("observation_model") != POLICY or p["method"] != SEGMENTED or p["slug"] != slug or
            p["sha256"] != sha256(source.read_bytes()).hexdigest() or
            p["stations"] != len(p["rows"]) or
            len({r["site_id"] for r in p["rows"]}) != len(p["rows"]) or
            not 0 <= p["tail_km3"] < p["km3"] or
            not isclose(p["quadrature_km3"], p["km3"], rel_tol=1.e-4)):
        raise ValueError(f"Stale or invalid single field for {slug}")
    p["digest"] = sha256(raw).hexdigest()
    return p


def publication_reference(record):
    return load_single(record)["km3"]


def load(record):
    slug = record["slug"]
    note = json.loads(NOTES.read_bytes()).get(slug)
    path = FILES / (slug + ".json")
    if not note and not path.exists():
        return None
    if not note or not path.is_file():
        raise ValueError(f"Missing joint map or interpretation for {slug}")
    raw = path.read_bytes()
    p = json.loads(raw)
    source = ROOT / "data" / record["phases_file"]
    if (p.get("observation_model") != POLICY or p["method"] != SEGMENTED or p["slug"] != slug
            or p["sha256"] != sha256(source.read_bytes()).hexdigest()):
        raise ValueError(f"Stale phase input or product for {slug}")
    principal = publication_reference(record)
    source = "catalogue" if principal is not None else "sections"
    expected_volume = principal if source == "catalogue" else p["section_reference_km3"]
    if (p["reference_source"] != source or p["reference_km3"] != expected_volume
            or p["prior_factor"] != (VOLUME_FACTOR if expected_volume is not None else None)):
        raise ValueError(f"Stale single-field volume prior for {slug}")
    components, layers = p["components"], p["layers"]
    if (p["component_order"] != list(components) or
            any(len(values) != len(components) or any(v < 0 for v in values)
                for values in p["fitted"].values()) or
            set(p["fitted"]) != {r["site_id"] for r in load_single(record)["rows"]}):
        raise ValueError(f"Missing or misaligned contributions for {slug}")
    named = set(components) - {"Unassigned"}
    if len({components[k]["owner"] for k in named}) < 1:
        raise ValueError(f"Too few named packages for {slug}")
    if "Unassigned" in components:
        cols = p["columns"]
        complete = {r[cols.index("SectionID")].strip() for r in p["readings"]
                    if r[cols.index("SectionCompleteness")] == "complete"}
        reach = p.get("reach", {})
        if (set(p.get("section_fit", {})) != complete or reach.get("sections") != len(complete)
                or not p["residual"].keys() <= complete
                or reach.get("status") not in {"updated", "retained", "stationary", "lost anchor"}):
            raise ValueError(f"Stale complete-section fit for {slug}")
    expected = {key: [key] for key in components}
    for k in named:
        owner = components[k]["owner"]
        if k != owner:
            expected.setdefault(owner, []).append(k)
    expected["Joint"] = list(components)
    if "Unassigned" in components:
        expected["Subtotal"] = list(named)
    if expected.keys() != layers.keys():
        raise ValueError(f"Missing or extra phase layer for {slug}")
    for key, ids in expected.items():
        layer = layers[key]
        if (sorted(ids) != sorted(layer["members"])
                or any(not isclose(layer[q], sum(components[k][q] for k in ids), rel_tol=1e-11)
                       for q in ("km3", "tail_km3"))):
            raise ValueError(f"Nonadditive joint result for {slug} {key}")
    p.update(note=note, digest=sha256(raw).hexdigest())
    return p


def metadata(p):
    return dict(sha256=p["sha256"], digest=p["digest"], note=p["note"], excess="Unassigned" in p["components"],
                packages=len({c["owner"] for k, c in p["components"].items() if k != "Unassigned"}))


def field_rows(p):
    for key, layer in p["layers"].items():
        c = p["components"].get(key)
        yield dict(eruption=p["slug"], layer=key, additive=bool(c), package=c["owner"] if c else None,
                   volume_km3=layer["km3"], tail_km3=layer["tail_km3"],
                   join_cm=c["anchor_cm"] if c else None, screen=c["screen"] if c else None,
                   estimator=SEGMENTED, included=" | ".join(layer["members"]),
                   excess_mapped="Unassigned" in p["components"], positive_locations=p["positives"],
                   complete_sections_for_reach=len(p.get("section_fit", {})),
                   reach_decision=p.get("reach", {}).get("status", "no map"),
                   joint_update=p["update"]["status"],
                   training_reference_km3=p["section_reference_km3"], prior_km3=p["reference_km3"],
                   prior_source=p["reference_source"], prior_factor=p["prior_factor"],
                   phase_sha256=p["sha256"],
                   product_sha256=p["digest"])


def case_section(p):
    if p is None:
        return ""
    root = ATLAS + "#" + p["slug"] + "/"
    fields = p["layers"]
    has = "Unassigned" in fields
    lines = ["### Joint SPS by phase", "",
             "The joint fit uses bed constraints as well as section totals and bounds. "
             "Add only individual components. Summed maps already include their members.", "",
             "| Interactive layer | Bulk km³ | Beyond the join |",
             "|---|---:|---:|"]
    for key in ["Joint", "Subtotal", *sorted(set(fields) - {"Joint", "Subtotal", "Unassigned"}), "Unassigned"]:
        if key not in fields:
            continue
        label = {"Joint": "Named sum + excess" if has else "Named subtotal",
                 "Subtotal": "Named subtotal", "Unassigned": "Unassigned excess",
                 "LPU": "Pooled LPU sum", "ELPU": "ELPU (inferred)", "NLPU": "NLPU (inferred)"}.get(key, key)
        f = fields[key]
        lines.append(f"| [{label}]({root}{quote(key, safe='')}) | {f['km3']:.4g} | {f['tail_km3']/f['km3']:.1%} |")
    reason = "No separate excess map is supported. A subtotal can omit fallout."
    if has:
        outcome = {
            "updated": "The fit adjusted the initial footprint.",
            "stationary": "The initial footprint was stationary.",
            "retained": "The proposed change did not improve the regularized joint fit.",
            "lost anchor": "The proposed footprint lost its supported contour.",
        }[p["reach"]["status"]]
        reason = (f"All {len(p['section_fit'])} complete sections constrained unassigned fallout. "
                  f"{len(p['residual'])} supplied positive differences for the initial shape. {outcome}")
    lines.extend(["", f"{reason} {p['note']}", ""])
    action = dict(geometry="adjusted reach and amounts", amount="adjusted amounts only")
    update = action.get(p["update"]["status"], "retained the initial fields")
    lines.extend([f"The joint section fit {update}. Select section totals on a phase map to see each contribution.", ""])
    conditional = [k for k, c in p["components"].items() if c["screen"] == "one-sided scenario"]
    if conditional:
        lines.extend(["**No resolved thin-side band.** These estimates depend on an assumed missing fraction "
                      "and model slope for " + ", ".join(conditional) + ".", ""])
    warnings = [k for k, c in p["components"].items() if c["screen"] == "model-slope"]
    if warnings:
        lines.extend(["Only one bracket constrains the extrapolation for " + ", ".join(warnings) + ".", ""])
    x, factor = p["reference_km3"], p["prior_factor"]
    if x:
        source = "the whole-section single field"
        lines.extend([f"The soft volume range is {x/factor:.4g}–{x*factor:.4g} km³, based on "
                      f"{source} ({x:.4g} km³). It applies once to the sum.", ""])
        if not x/factor <= fields["Joint"]["km3"] <= x*factor:
            lines.extend([f"**Extrapolation warning.** The sum is {fields['Joint']['km3']/x:.2f} times the "
                          "reference and falls outside this range.", ""])
    else:
        lines.extend(["No supported single-field reference. The joint fit has no volume penalty.", ""])
    lines.extend(["| Measured sections | Scored / eligible | Joint error | Single-field error |",
                  "|---|---:|---:|---:|"])
    for design, name in (("block", "Spatial blocks"), ("distal", "Outer quarter")):
        score = next((s for s in p["scores"] if (s["scope"], s["kind"], s["design"]) ==
                      ("section", "measured", design)), None)
        if score and score["available"]:
            lines.append(f"| {name} | {score['available']} / {score['eligible']} | "
                         f"{score['joint']:.3f} | {score['survey']:.3f} |")
        else:
            lines.append(f"| {name} | 0 / {score['eligible'] if score else 0} | — | — |")
    lines.extend(["", "Mean absolute log errors use matched withheld sections and refitted controls. "
                  "These exploratory scores cannot validate the individual contributions. "
                  "[Joint method](../../docs/methods/joint-sps.md) · "
                  "[Volumes](../../comparisons/joint-volumes.csv) · "
                  "[Prediction and coverage](../../comparisons/joint-scores.csv)", "", ""])
    return "\n".join(lines)

def single_fields(single, phases):
    """Separate the comparable sequence volume from a potentially incomplete named sum."""
    multi = phases and (metadata(phases)["packages"] > 1 or "Unassigned" in phases["components"])
    rows = single["rows"]
    return dict(principal_volume_km3=single["km3"], section_count=len(rows),
                complete_sections=sum(r["completeness"] == "complete" for r in rows),
                section_minima=sum(r["qualifier"] == "lower_limit" for r in rows),
                section_join_cm=single["anchor_cm"], section_tail_km3=single["tail_km3"],
                section_sha256=single["sha256"], section_digest=single["digest"],
                opening_view="Joint" if multi else "Single",
                joint_km3=phases["layers"]["Joint"]["km3"] if phases else None)


def single_page(single, row):
    root = ATLAS + "#" + single["slug"] + "/"
    logs = "log" if row["complete_sections"] == 1 else "logs"
    bounds = "bound" if row["section_minima"] == 1 else "bounds"
    lines = [f"[Whole-section single field]({root}Single) · **{single['km3']:.4g} km³** · "
             f"{row['section_count']} sections, including {row['complete_sections']} complete {logs} and "
             f"{row['section_minima']} lower {bounds}. "
             f"The segmented exponential beyond {single['anchor_cm']:.3g} cm contributes "
             f"{single['tail_km3']/single['km3']:.1%}.", "",
             "The [section model](../../docs/methods/section-evidence.md) combines disjoint beds at each log. "
             "A partial exposure supplies a minimum. The fit allows missing thickness to vary by site.", ""]
    if row["section_minima"] == row["section_count"]:
        lines.extend(["**Only minima are available.** The data cannot identify a unique deposit volume.", ""])
    elif row["section_minima"] and sum(r["qualifier"] in {"measurement", "interval"} for r in single["rows"]) < 8:
        lines.extend(["**Few bounded sections.** Fewer than eight measurements or intervals constrain "
                      "the sequence. Volume is sensitive to assumptions about missing thickness.", ""])
    if single["screen"] == "one-sided scenario":
        lines.extend(["**No resolved thin-side band.** Volume depends on the assumed missing fraction "
                      "and model slope.", ""])
    if single["unbounded"]:
        count = len(single["unbounded"])
        subject = "1 section supplies" if count == 1 else f"{count} sections supply"
        lines.extend([f"{subject} no usable sequence bound.", ""])
    if single["enclosed"] < .9 * single["stations"]:
        lines.extend([f"The outer contour encloses {single['enclosed']} of {single['stations']} sections.", ""])
    lines.extend(["| Single field · held-out evidence | Scored / eligible | Native profile | Segmented map |",
                  "|---|---:|---:|---:|"])
    for r in single["scores"]:
        name = "Spatial blocks" if r["design"] == "block" else "Outer quarter"
        errors = f"{r['profile']:.3f} | {r['single']:.3f}" if r["available"] else "— | —"
        lines.append(f"| {name} · {r['kind']} | {r['available']} / {r['eligible']} | {errors} |")
    lines.extend(["", "Errors average absolute log distance to the measurement or admissible range. "
                  "The two columns compare the same fitted shape before and after area extrapolation. "
                  "These are development comparisons.", ""])
    return "\n".join(lines)
