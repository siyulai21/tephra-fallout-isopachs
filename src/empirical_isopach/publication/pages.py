"""Read a primary map alongside its uncertainties, withheld predictions and site conflicts."""

from ..visualization.deposit import direction_note


def fmt(v, spec=".3g"):
    return "—" if v is None or v != v else format(v, spec)


def caution(receipt, report):
    notes = []
    if steered := report["fit"].get("steered"):
        if steered["minimum_support"]:
            notes.append("Reported minima establish spatial support for this fit. Their full bed thicknesses are unknown.")
        missing = sum(row.get("radial_folds", 0) for row in report["validation"].values())
        if missing:
            notes.append(f"Sparse training data required radial predictions in {missing} held-out "
                         f"fold{'s' if missing != 1 else ''}.")
    if "terminal" in receipt:
        t = receipt["terminal"]
        if t is None:
            notes.append("Too few bracketed contours for a segmented volume.")
        else:
            if t["screen"] != "quarter-perimeter":
                notes.append(f"Limited contour support ({t['screen']}).")
            if t["distal_km3"] > .5*t["volume_km3"]:
                notes.append("More than half of the estimate depends on extrapolation.")
    if gap := report["fit"].get("gap_thinning"):
        notes.append(f"The {gap['width_deg']:.1f}° survey gap activates an upwind-thinning prior. "
                     "Wind direction remains uncertain.")
    if report["fit"].get("regional_flanks"):
        notes.append("The fitted axis has forward observations where flank thinning begins. "
                     "A survey boundary could also explain the empty flank.")
    if not report["fit"]["numerical_checks_passed"] or not all(
            row["checks"] for row in report["validation"].values()):
        notes.append("At least one full fit or training fold needs numerical review.")
    if not receipt["integration_passed"]:
        notes.append("The median integral needs further numerical refinement.")
    if not receipt["thickness_band"]["passed"]:
        notes.append("The pointwise quartile integrals are sensitive to integration resolution.")
    outer = receipt["outer_contour"]
    if not outer["target_met"]:
        notes.append(f"The {outer['level_cm']:g} cm line encloses only {outer['inside']}/{outer['accepted_rows']} records.")
    return " ".join(notes)


def performance(report):
    absolute = any("measured_absolute_log_error" in row for row in report["validation"].values())
    title = "| Held out | Measured beds | Log loss ↓ | 95% coverage | Minima | Exceedance loss ↓ |"
    rule = "|---|---:|---:|---:|---:|---:|"
    if absolute:
        title += " Mean absolute log error ↓ |"
        rule += "---:|"
    lines = [title, rule]
    for design, title in (("geographic", "Geographic blocks"), ("quadrants", "Quadrants"),
                          ("distal", "Outer distance band")):
        row = report["validation"].get(design)
        if row is None:
            lines.append(f"| {title} | No eligible split | — | — | — | — |" + (" — |" if absolute else ""))
        else:
            lines.append(f"| {title} | {row['measured']} | {fmt(row['measured_nll'], '.3f')} | "
                         f"{fmt(row['coverage95'], '.1%')} | {row['minimum']} | "
                         f"{fmt(row['minimum_nll'], '.3f')} |" +
                         (f" {fmt(row['measured_absolute_log_error'], '.3f')} |" if absolute else ""))
    return "\n".join(lines)


def bends(support):
    lines = ["| Levels | Resolved | Loops | Inward ≥20° | Inward ≥45° | Outward ≥90° |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, key in (("Displayed", "geometry"), ("0.1, 0.25, 0.5 cm", "thin_geometry")):
        g = support[key]
        flags = g["by_scale"]["2pct"]
        cells = [f"{flags[k]['bends']} ({flags[k]['levels']})" for k in ("inward_20", "inward_45", "outward_90")]
        lines.append(f"| {label} | {g['resolved_levels']}/{g['levels']} | {g['loops']} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def volume_note(receipt):
    t = receipt.get("terminal")
    if not t:
        return ""
    mapped = ""
    if check := receipt.get("segmented_map"):
        mapped = (f"Outside that anchor each line follows the native SPS contour enclosing the area "
                  f"required by the segmented law. Integrating the mapped field gives "
                  f"{check['quadrature_km3']:.4g} km³. The station table separates the native fit "
                  "from this continuation. Withheld scores evaluate the native fit. ")
    return (f"**{t['volume_km3']:.4g} km³ of bulk fallout** includes {t['mapped_core_km3']:.4g} km³ "
            f"inside the {t['outer_cm']:.3g} cm isopach and {t['distal_km3']:.4g} km³ "
            f"({t['distal_km3']/t['volume_km3']:.1%}) in the segmented exponential tail. "
            f"The {t['screen']} screen retains {t['bracketed_ranks']} ranks. "
            f"The outermost {t['ranks']} set the initial slope. A single exponential fitted over one doubling "
            f"gives {t['one_octave_km3']:.4g} km³. " + mapped)


def packet_page(report, receipt, support, *, slug=None):
    atlas = (f"[Open the interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#{slug}) "
             "for the whole section and any supported phases. The statistics here describe the source survey."
             if slug else "[Explore the fitted thickness grid](median-grid.npz)")
    identity = report["identity"]
    q25, median, q75 = receipt["thickness_band"]["volumes_km3"]
    review = caution(receipt, report)
    description = receipt.get("presentation") or {}
    target = " · ".join(filter(None, [description.get("age"), description.get("target")]))
    calibration = ("The pointwise uncertainty and withheld event probabilities use a spatial covariance reference "
                   "and its disagreement with the fitted median. "
                   if report["fit"].get("steered") else "")
    return f"""# {identity['name']}

**{receipt['model_label']}** · {report['observations']} accepted observations{(' · ' + target) if target else ''}

{volume_note(receipt)}The native SPS grid integrates directly to {median:.4g} km³. The pointwise 25th and 75th percentile surfaces integrate to {q25:.4g} and {q75:.4g} km³. These describe local uncertainty. {calibration}The model supplies no joint volume interval.

{('**Check before use.** ' + review) if review else 'Numerical stability does not establish geological accuracy.'} Predictions extend through unsurveyed areas and below the thinnest displayed contour.

{atlas}

## Withheld field observations

{performance(report)}

Loss is the negative log predictive density for measured log thicknesses. Coverage uses individual bed intervals. Each populated fold has equal weight. Minima enter fitting as points and evaluation as exceedance events. Upper limits and ranges have their own [event scores](folds.csv). These are development comparisons.

[Training and test IDs](partitions.json) · [Direct and mapped medians at stations](sites.csv) · [Archive probes](archive-probes.json) · [Fit diagnostics](report.json)

## Shape and field support

{bends(support)}

Counts give distinct bends across all resolved loops, with affected levels in parentheses. Inward counts overlap. Each chord spans 2% of a loop on either side of the sample. The [geometry record](support.json) includes 1% and 5% checks and the closest station to each strongest turn. Inspect smooth, unsupported lobes as carefully as sharp bends.

{direction_note(support)}

## Thickness and area

![Bulk volume sensitivity to thinning law](volume-methods/thickness-area.png)

[Volume estimates](volume-methods/volume-methods.csv) · [Contour selection](volume-methods/contour-selection.csv) · [Doubling levels](thickness-area.csv)

The alternative thinning laws continue beyond the last selected contour. Large differences indicate sensitivity to the extrapolation. Check the survey limits before interpreting any result.

[Native median grid](median-grid.npz) · [Map, integration and display checks](deposit.json) · [File checksums](artifacts.json)
"""
