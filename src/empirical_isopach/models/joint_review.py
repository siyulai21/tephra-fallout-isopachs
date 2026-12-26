"""Reproducible development products for a declared phase partition."""

from dataclasses import asdict
import json
from pathlib import Path

import contourpy
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.special import logsumexp

from ..core.catalog import data_directory, datasets
from ..core.numerics import current_backend
from ..core.phases import design, read_phases
from ..visualization.contour_limits import local_half_width
from ..visualization.deposit_field import PolarField, doubling_levels, polar_nodes
from ..visualization.deposit_integrals import largest_gap, within_cells
from . import joint, review


def fields(model, n_radii=193, n_angles=240):
    """Sample each component once at the same set of whole-Earth nodes."""
    if isinstance(model, joint.Partition):
        return model.fractions.grids(model.sequence)
    table = model.design.table
    radii, xy, axis = polar_nodes(table.data, table.vent[1], n_radii, n_angles)
    z = model.phase_logs(np.vstack((np.zeros((1, 2)), xy))) / np.log(10.)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite phase field on Earth")
    z = np.vstack((np.repeat(z[:1], n_angles, axis=0), z[1:]))
    return [PolarField(radii, column.reshape(n_radii, n_angles), axis) for column in z.T]


def sum_grid(grids):
    log_cm = logsumexp([np.log(10.) * g.log10_cm for g in grids], axis=0)
    return PolarField(grids[0].radii, log_cm / np.log(10.), grids[0].axis)


def levels(grid):
    return np.r_[.1, .25, doubling_levels(10.**grid.log10_cm.max())]


def latent_support(grid, positions):
    """Measure geometry against the spatial design, never call a sum a phase detection."""
    sites = positions.xy * [1. / grid.axis, grid.axis]
    lines = contourpy.contour_generator(x=np.r_[grid.angles, 2*np.pi], y=grid.radii,
                                        z=np.column_stack((grid.log10_cm, grid.log10_cm[:, 0])))
    rows = []
    for cm in levels(grid):
        loops = review._polygons(lines, cm)
        reach = grid.outer_crossings(cm)
        metrics = (None if loops is None else
                   [review._measure_loop(poly, sites, positions.row_ids) for poly in loops])
        rows.append(dict(level_cm=cm, loop_metrics=metrics, area_km2=grid.area(cm),
                         longest_radius_km=np.nanmax(reach) if np.isfinite(reach).any() else None))
    i, j = np.unravel_index(grid.log10_cm.argmax(), grid.log10_cm.shape)
    return dict(geometry=review.geometry_summary(rows), contours=rows,
                grid_peak=dict(cm=10.**grid.log10_cm[i, j], radius_km=grid.radii[i],
                               bearing_deg=np.degrees(grid.angles[j]) if i else None),
                conditioning_gap=largest_gap(grid, sites),
                conditioning_row_ids=positions.row_ids.tolist(),
                warning="Conditional inference only. Proximity and angular gaps refer to contributing "
                        "positions. No thickness support or geological clearance implied.")


def _assumed_constraints(study):
    return _total_constraints(study, study.assumed_totals)


def _total_constraints(study, evidence):
    """Report original qualifiers even for one phase and minima fitted at threshold."""
    data = study.table.data
    selected = set(evidence)
    result = {}
    for i, row in enumerate(study.table.readings):
        if row.evidence not in selected:
            continue
        value = row.reported_cm[0]
        if data.interval[i]:
            obs = dict(kind="interval", lower_cm=value, upper_cm=row.reported_cm[1])
        elif data.censored[i]:
            obs = dict(kind="upper_limit", limit_cm=value)
        elif data.reported_minimum[i]:
            obs = dict(kind="lower_limit", limit_cm=value, fitted_at_threshold=True)
        else:
            obs = dict(kind="measurement", thickness_cm=value)
        result[row.evidence] = dict(section=row.section, row_id=int(data.row_ids[i]),
                                    phase_attribution=row.attribution, **obs)
    return result


def _plate(path, grid, data, title, volume, *, whole=None, latent=False):
    """Show physical chart distances and actual phase support on three square frames."""
    ticks = levels(grid)
    if grid.log10_cm.max() < -1.:
        decade = 10.**np.floor(grid.log10_cm.max())
        if decade > 0.:
            ticks = np.r_[decade * np.array([1., 2.5, 5.]), ticks]
    reach = grid.outer_crossings(.1)
    near = local_half_width(data)
    sites = data.xy * [1. / grid.axis, grid.axis]
    far = np.nanmax(np.r_[np.linalg.norm(sites, axis=1), reach, 2*near]) * 1.08
    theta = np.r_[grid.angles, 2*np.pi]
    x, y = (np.outer(grid.radii, f(theta)) for f in (np.sin, np.cos))
    z = np.column_stack((grid.log10_cm, grid.log10_cm[:, 0]))
    norm = LogNorm(ticks[0], ticks[-1])
    cmap = plt.get_cmap("viridis")
    colours = cmap(norm(ticks))
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6))
    fig.subplots_adjust(left=.06, right=.976, top=.83, bottom=.21, wspace=.22)
    for ax, width, name in zip(axes, np.geomspace(near, far, 3), ("Proximal", "Regional", "Full"), strict=True):
        ax.contour(x, y, z, levels=np.log10(ticks), colors=colours, linewidths=1.4)
        if latent:
            ax.scatter(*sites.T, color="#42586d", s=9, alpha=.55)
        else:
            show = np.ones(len(sites), dtype=bool) if whole is None else whole
            if whole is not None:
                ax.scatter(*sites[~show].T, color="#42586d", s=9, alpha=.55)
            upper = data.censored & ~data.interval
            for mask, marker in ((upper, "v"), (data.interval, "s"), (~data.censored, "o")):
                selected = mask & show
                ax.scatter(*sites[selected].T, c=cmap(norm(np.exp(data.log_value[selected]))),
                           marker=marker, s=19, edgecolors="#222831", linewidths=.5)
        ax.scatter(0, 0, marker="*", color="#d83d25", edgecolors="white", linewidth=.7, s=110, zorder=5)
        ax.set(xlim=(-width, width), ylim=(-width, width), aspect="equal", title=name)
        ax.set_axisbelow(True)
        ax.grid(color="#e1e7ec", lw=.55)
    fig.suptitle(f"{title}    /    {volume:.4g} km³    /    Development estimate", fontsize=14)
    axes[0].set_ylabel("North (km)")
    axes[1].set_xlabel("East (km)")
    bar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=fig.add_axes([.16,.105,.68,.018]),
                       orientation="horizontal", ticks=ticks)
    bar.ax.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
    legend = ("Grey dots locate constraints on the inferred field, including whole deposits" if latent else
              "Grey = partial · Circles include minima · Squares = range lows · Triangles = upper limits"
              if whole is not None else
              "Circles include fitted minima · Squares show interval lower endpoints · Triangles show upper limits")
    fig.text(.5, .018, f"Thickness (cm) · Red star marks vent · {legend}", ha="center", fontsize=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _conditional(model, output, grids, report):
    from .fractions import diagnostics
    from .lobes import Branches

    study, shares = model.design, model.fractions
    details = diagnostics(study, model.sequence, shares)
    report.update(details)
    paired = isinstance(shares, Branches)
    fit = shares.pooled if paired else shares
    report["partition"] = dict(
        reason="Required fixed total" if model.forced else "Insufficient independent phase support",
        unsupported=model.unsupported, ghost=model.ghost, coefficients=fit.coefficients.tolist(),
        centre=fit.centre, radius=fit.radius, anchor=fit.anchor, proximal_km=fit.proximal_km)
    if paired:
        col = fit.opening.column
        unit = study.names[col]
        report["partition"]["opening"] = dict(
            observed_units=study.names, pooled=unit, branches=shares.names[col:col+2],
            bisector_deg=np.degrees(fit.opening.bisector), radius_km=fit.opening.radius,
            prior=type(shares.flanks[0]).__name__ if shares.flanks else None,
            bands=[[asdict(b) for b in f.bands] for f in shares.flanks] if shares.flanks else None,
            warning="Hypothetical lobes. Field observations constrain only their sum.")
        row = report["recombined"][unit]
        row["evidence"] = [study.evidence[j] for j in np.flatnonzero(study.direct(col))]
        _plate(output / "recombined.png", sum_grid(grids[col:col+2]), study.table.data.subset(study.direct(col)),
               f"{unit} (recombined)", row["conditional_km3"])
    for number, (name, grid) in enumerate(zip(shares.names, grids, strict=True), 1):
        row = report["phases"][name]
        row["volume_km3"] = row["conditional_km3"]
        branch = name not in study.names
        i = fit.opening.column if branch else study.names.index(name)
        mask = study.direct(i)
        row["evidence"] = [] if branch else [study.evidence[j] for j in np.flatnonzero(mask)]
        label = row["geological_screen"]["disposition"]
        if not mask.any():
            mask = [any(i in group for group in op) for op in study.operators]
        _plate(output / f"phase-{number}.png", grid, study.table.data.subset(mask),
               f"{name} (conditional, {label})", row["volume_km3"], latent=not row["direct_locations"])


def _section_record(sections):
    return dict(
        assumed=sections.assumed, unbounded=sections.unbounded,
        measured_denominators=sorted(sections.exact_totals()),
        stacks=[dict(section=name, evidence=ids, kind=kind, completeness=sections.completeness[i],
                     value_cm=float(np.exp(sections.data.log_value[i])),
                     upper_cm=float(np.exp(sections.data.interval_log_upper[i])) if kind == "range" else None)
                for i, (name, ids, kind) in enumerate(zip(
                    sections.ids, sections.evidence, np.select(
                        [sections.data.interval, sections.data.censored, sections.data.reported_minimum],
                        ["range", "upper", "minimum"], "measured"), strict=True))])


def _ash_review(table, sections, fit, grid, output, report, flanks, transport, continuation):
    from . import unresolved_ash
    from .fractions import _phase_screen

    scenarios, info = unresolved_ash.fit(table, sections, fit, grid, flanks=flanks, transport=transport,
                                        continuation=continuation)
    info["warning"] = ("Conditional alternatives for the same unresolved fallout. None identifies "
                       "co-ignimbrite ash. Do not add them together or to the sequence field.")
    report["unresolved_ash"] = info
    positions = sections.data
    empty = positions.subset(np.zeros(len(positions.xy), bool))
    fields = {}
    for key, scenario in scenarios.items():
        g = scenario.grid
        # No direct observations of the missing component. Plot source
        # section positions in grey, without claiming thickness support.
        diagnostics = review.support(g, empty, {}, levels(g))
        _phase_screen(diagnostics, 0)
        info[key]["review"] = diagnostics
        fields[f"unresolved_{key}_log10_cm"] = g.log10_cm
        title = {"excess": "Unassigned fallout from section excess",
                 "continued": "Unassigned fallout with attenuated tail",
                 "closure": "All remaining volume"}[key]
        _plate(output / f"unresolved-{key}.png", g, positions, title, scenario.fitted_km3, latent=True)
        fitted = scenario.log_cm(positions.xy)
        for row, value in zip(report["section_fit"]["stacks"], fitted, strict=True):
            row[f"unresolved_{key}_cm"] = float(np.exp(value))
    return fields


def _paired_fields(table, study, grid, sections, split, model, grids, report):
    """Keep the existing prediction arrays unchanged under a sensitivity request."""
    from . import phase_budget

    control = phase_budget.fit(table, study.names, model.reference_km3, split_lobes=split)
    reference = control.grids(grid)
    report["comparison"] = dict(
        sequence="sequence_log10_cm", original="phase_log10_cm", scenario="scenario_phase_log10_cm",
        original_names=control.names, original_budget=control.balance(grid),
        scenario_names=model.names, same_inventory=control.owners == model.owners,
        warning="The phase report and plots describe the scenario. Use the section field for total "
                "prediction. Assess the scenario against the original before interpreting excess.")
    if control.shapes:
        original = np.exp(logsumexp(control.logs(sections.data.xy), axis=1))
        for row, value in zip(report["section_fit"]["stacks"], original, strict=True):
            row["original_mapped_sum_cm"] = float(value)
    return dict(names=np.array(control.names, dtype=str),
                phase_log10_cm=_stack(reference, grid), scenario_names=np.array(model.names, dtype=str),
                scenario_phase_log10_cm=_stack(grids, grid))


def _stack(grids, grid):
    return np.array([g.log10_cm for g in grids.values()]).reshape(len(grids), *grid.log10_cm.shape)


def _shape_review(table, study, grid, sections, output, exclude, split, *, flanks=False, ash=False,
                  transport=False, core=False, continuation=False):
    """Compare phase hypotheses. Never save their sum as the sequence."""
    from . import phase_budget
    from .fractions import _phase_screen

    volume = within_cells(grid)[0]
    fit = phase_budget.fit(table, study.names, volume, split_lobes=split, flanks=flanks, open_budget=ash,
                           transport=transport, core=core)
    grids = fit.grids(grid)
    budget = fit.balance(grid)
    report = dict(status="Development only. The section estimate and mapped sum may disagree "
                         "locally and in volume. A difference does not identify missing ash.",
                  base=joint.base_method(False, True).NAME, numerics=current_backend().name,
                  input_sha256=table.sha256, vent_lonlat=table.vent, excluded=sorted(exclude),
                  units=study.names, unassigned=study.unresolved, withheld=fit.withheld,
                  constraints=fit.constraints, budget=budget, split_lobes=split, phases={},
                  phase_flanks=flanks, open_budget=ash,
                  section_fit=_section_record(sections),
                  sequence=review.support(grid, sections.data, {}, levels(grid)))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if transport:
        report["phase_transport"] = True
    if core:
        report["phase_core"] = True
    if continuation:
        report["excess_continuation"] = True
    if flanks or ash:
        arrays = _paired_fields(table, study, grid, sections, split, fit, grids, report)
    else:
        arrays = dict(names=np.array(fit.names, dtype=str), phase_log10_cm=_stack(grids, grid))
    if ash:
        arrays.update(_ash_review(table, sections, fit, grid, output, report, flanks, transport, continuation))
    np.savez_compressed(output / "fields.npz", radii_km=grid.radii, axis=grid.axis,
                        vent_lonlat=table.vent, sequence_log10_cm=grid.log10_cm, **arrays)
    _plate(output / "sequence.png", grid, sections.data, "Section constraints", volume)
    if grids:
        log_sum = logsumexp(fit.logs(sections.data.xy), axis=1)
        for row, z in zip(report["section_fit"]["stacks"], log_sum, strict=True):
            row["mapped_sum_cm"] = float(np.exp(z))
            if ash:
                difference = row["value_cm"] - row["mapped_sum_cm"]
                row["excess_lower_cm"] = None if row["kind"] == "upper" else difference
                # Does the signed discrepancy survive the original calibration?
                if report["comparison"]["same_inventory"] and row["kind"] != "upper":
                    row["lower_excess_across_fits_cm"] = min(
                        difference, row["value_cm"] - row["original_mapped_sum_cm"])
                upper = row["upper_cm"] if row["kind"] == "range" else row["value_cm"]
                row["excess_upper_cm"] = None if row["kind"] == "minimum" else upper - row["mapped_sum_cm"]
    for name in study.names:
        mask = phase_budget.direct(study, study.names.index(name), ash)
        sample = study.table.data.subset(mask)
        evidence = [study.evidence[j] for j in np.flatnonzero(mask)]
        if name in fit.withheld:
            report["phases"][name] = dict(mapped=False, evidence=evidence,
                                          reason="Insufficient independent spatial support")
            continue
        children = [k for k, owner in enumerate(fit.owners) if owner == name]
        branch = len(children) > 1
        if branch:
            pooled = sum_grid([grids[fit.names[k]] for k in children])
            merged = review.support(pooled, sample, {}, levels(pooled))
            _phase_screen(merged, len(np.unique(sample.xy, axis=0)))
            merged.update(evidence=evidence, volume_km3=within_cells(pooled)[0])
            report["recombined"] = {name: merged}
            _plate(output / "recombined.png", pooled, sample, f"{name} (pooled)", merged["volume_km3"])
        for j in children:
            key = fit.names[j]
            g = grids[key]
            direct = sample.subset(np.zeros(len(sample.xy), bool)) if branch else sample
            info = review.support(g, direct, {}, levels(g))
            _phase_screen(info, len(np.unique(direct.xy, axis=0)))
            info.update(mapped=True, unit=name, evidence=[] if branch else evidence,
                        volume_km3=budget["mapped_km3"][key], shape=fit.shapes[j].params.tolist(),
                        pivot_log_cm=fit.pivot[j], calibration=fit.coefficients[j].tolist(),
                        taper_cm=None if branch else np.exp(fit.shapes[j].taper_log_cm))
            if flanks:
                guard = fit.shapes[j].guard
                info["flank_bands"] = guard.regional.summary() if guard else []
            if transport:
                if core:
                    crest = fit.shapes[j].core
                    info["core_log_gain_limit"] = crest.amplitude if crest else None
                steering = fit.shapes[j].transport
                info["transport"] = steering.summary() if steering else None
                info["proposed_indent_deg"] = fit.shapes[j].proposed_indent_deg
                info["proposed_peak_log_gain"] = fit.shapes[j].proposed_peak_log_gain
            if len(direct.xy):
                radius = fit.shapes[j].earth.rho(direct.xy[~direct.censored | direct.interval]).max()
                info["farthest_positive_km"] = float(radius)
                for c in info["contours"]:
                    reach = c["longest_radius_km"]
                    c["reach_over_positive_radius"] = None if reach is None else float(reach/radius)
            report["phases"][key] = info
            label = f"{key} (hypothesis, points constrain {name} only)" if branch else key
            _plate(output / f"phase-{j+1}.png", g, sample, label, info["volume_km3"], latent=branch)
    (output / "review.json").write_text(json.dumps(report, indent=2, allow_nan=False,
                                                   default=lambda v: v.item()) + "\n")
    return report


def write_review(model, output, *, excluded=(), minimum_sections=(), sequence_record=None,
                 sections=None, use_crosswind=False, regional=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    study = model.design
    table = study.table
    conditional = isinstance(model, joint.Partition)
    grids = fields(model)
    total = model.sequence if conditional else sum_grid(grids)
    np.savez_compressed(output / "fields.npz", radii_km=total.radii, axis=total.axis,
                        names=np.array(model.fractions.names if conditional else study.names),
                        vent_lonlat=table.vent,
                        phase_log10_cm=[g.log10_cm for g in grids], total_log10_cm=total.log10_cm)
    report = dict(status="development only, no joint interval or coverage guarantee",
                  base=joint.base_method(use_crosswind, regional).NAME,
                  numerics=current_backend().name,
                  input_sha256=table.sha256, vent_lonlat=table.vent, excluded=sorted(excluded),
                  assumed_totals=study.assumed_totals,
                  assumed_total_constraints=_assumed_constraints(study),
                  cumulative_constraints=_total_constraints(
                      study, (r.evidence for r in table.readings if r.scope == "cumulative_all")),
                  unresolved=study.unresolved, minimum_sections=sorted(minimum_sections),
                  interpolated_total_km3=within_cells(total)[0],
                  phases={}, coupled=[], grid_shape=total.log10_cm.shape)
    if conditional:
        report["sequence"] = sequence_record
        _conditional(model, output, grids, report)
    else:
        _independent(model, output, grids, report)
    report["total_km3"] = sum(r["volume_km3"] for r in report["phases"].values())
    all_phases = (tuple(range(len(study.names))),)
    whole = np.array([op == all_phases for op in study.operators], dtype=bool)
    if sections is not None:
        report["section_fit"] = _section_record(sections)
        _plate(output / "sum.png", total, sections.data, "One constraint per section", report["total_km3"])
    else:
        _plate(output / "sum.png", total, table.data, "Sum of declared phases", report["total_km3"], whole=whole)
    (output / "review.json").write_text(json.dumps(report, indent=2, allow_nan=False,
                                                   default=lambda v: v.item()) + "\n")
    return report


def _independent(model, output, grids, report):
    study = model.design
    table = study.table
    volumes = [within_cells(g)[0] for g in grids]
    report.update(fixed_sum_local_rank=model.calibration_rank(),
                  calibration_parameters=2*len(model.bases) if len(model.coupled_rows) else 0)
    if model.calibration.latent is not None:
        report["calibration_parameters"] += 4
        report["latent_phase"] = study.names[-1]
    for i, (grid, volume, name) in enumerate(zip(grids, volumes, study.names, strict=True)):
        direct = study.direct(i)
        if i == len(model.bases):
            involved = [any(i in group for group in op) for op in study.operators]
            sample = table.data.subset(involved)
            result = latent_support(grid, sample)
            result.update(volume_km3=volume, latent=asdict(model.calibration.latent),
                          exclusive_evidence=[study.evidence[j] for j in np.flatnonzero(direct)])
            report["phases"][name] = result
            _plate(output / f"phase-{i+1}.png", grid, sample, f"{name} (inferred)", volume, latent=True)
            continue
        sample = table.data.subset(direct)
        result = review.support(grid, sample, {}, levels(grid))
        result.update(volume_km3=volume, pivot_log_cm=model.pivot[i],
                      coefficients=model.calibration.coefficients[i].tolist(),
                      evidence=[study.evidence[j] for j in np.flatnonzero(direct)])
        report["phases"][name] = result
        _plate(output / f"phase-{i+1}.png", grid, sample, name, volume)
    logs = model.phase_logs(table.data.xy[model.coupled_rows])
    for i, z, probabilities in zip(model.coupled_rows, logs, model.calibration.probabilities, strict=True):
        report["coupled"].append(dict(
            evidence=study.evidence[i], section=table.readings[i].section,
            alternatives=[[study.names[j] for j in group] for group in study.operators[i]],
            predicted_cm=[float(np.exp(logsumexp(z[list(group)]))) for group in study.operators[i]],
            conditional_weights=probabilities.tolist()))


def _sequence(folder, source, vent, output):
    from ..core.audit import audited_data
    from ..core.catalog import resolve_dataset
    from ..core.fitting import model_input
    from ..publication import MODEL
    from ..publication.packet import verified
    from .wrapped_angular.parsimonious import NAME as REGIONAL
    from ..visualization.deposit_field import read_grid

    folder = Path(folder)
    _, meta = audited_data(model_input(resolve_dataset(source), output))
    manifest = json.loads((folder / "artifacts.json").read_text())
    identity = manifest.get("identity", {})
    if (identity.get("model") not in (MODEL, REGIONAL, joint.gap_thinning.NAME) or not verified(folder, identity)
            or identity["input_sha256"] != meta["input_sha256"]
            or identity.get("reported_source_sha256") != meta.get("reported_source_sha256")
            or not np.allclose(meta["vent_lonlat"], vent, atol=1e-8, rtol=0.)):
        raise ValueError("Sequence fit, observation edition or vent does not match")
    record = dict(input_sha256=identity["input_sha256"], protocol=identity["protocol"],
                  grid_sha256=manifest["artifacts_sha256"]["median-grid.npz"])
    return read_grid(folder / "median-grid.npz"), record


def run(source, phases, output, *, exclude=(), minimum_sections=(),
        undifferentiated_as_total=True, latent_phase=None, sequence_fit=None,
        sequence_input=None, fixed_total=False, ghost=None, from_sections=False, use_crosswind=False,
        split_lobes=None, regional=False, proximal=False, phase_shapes=False,
        phase_flanks=False, unresolved_ash=False, phase_transport=False,
        phase_core=False, excess_continuation=False):
    """Use a registered companion alone, or an explicit template-format CSV."""
    if excess_continuation and not (phase_transport and unresolved_ash):
        raise ValueError("Use --excess-continuation with --unresolved-ash and --phase-transport")
    if phase_core and not phase_transport:
        raise ValueError("Use --phase-core with --phase-transport")
    if phase_transport and not phase_flanks:
        raise ValueError("Use --phase-transport with --phase-flanks and --phase-shapes")
    if (phase_flanks or unresolved_ash) and not phase_shapes:
        raise ValueError("Use --phase-flanks or --unresolved-ash with --phase-shapes")
    if phase_shapes:
        if not from_sections or use_crosswind or fixed_total or ghost is not None or proximal:
            raise ValueError("Use --phase-shapes with --from-sections and no fixed-share options. "
                             "List unmeasured phases directly in --phases")
        regional = True
    method = joint.base_method(use_crosswind, regional)
    if Path(output).exists():
        raise ValueError("Use a fresh joint output directory")
    paths = {r["slug"]: data_directory()/r["phases_file"] for r in datasets() if "phases_file" in r}
    table = read_phases(paths.get(source, source))
    if not set(exclude) <= {row.evidence for row in table.readings}:
        raise ValueError("Unknown excluded EvidenceID")
    if any(r.section in minimum_sections and r.evidence in exclude for r in table.readings):
        raise ValueError("Cannot partially omit a section selected for minimum reconstruction")
    if from_sections and (sequence_fit is not None or sequence_input is not None
                          or minimum_sections or latent_phase is not None):
        raise ValueError("Section fitting builds its own sequence. Use --ghost for an unmeasured phase")
    if latent_phase is not None:
        phases = (*phases, latent_phase)
    if undifferentiated_as_total and not from_sections:
        removed = {r.section for r in table.readings if r.evidence in exclude}
        if any(r.section in removed and r.evidence not in exclude and r.phases == "undifferentiated"
               for r in table.readings):
            raise ValueError("Cannot convert a remaining component to a total after exclusions")
    table = table.select([row.evidence not in exclude for row in table.readings])
    compiled = design(table, phases, minimum_sections=minimum_sections,
                      undifferentiated_as_total=undifferentiated_as_total and not from_sections)
    if from_sections:
        from ..core.sections import reduce_sections
        from ..visualization.deposit_field import sample_field
        from . import wrapped_checks
        from .wrapped_angular.reach import ProtectedReach

        sections = reduce_sections(table, assume_undifferentiated=undifferentiated_as_total)
        if not joint.valid_training(sections.data):
            raise ValueError("Insufficient independent section support")
        base = method.fit(sections.data.canonical(), table.vent[1])
        if not wrapped_checks(base):
            raise ValueError("Section field failed numerical checks")
        joint._compact(base)
        parent = base.base if use_crosswind or regional else base
        parent = parent.current if isinstance(parent, joint.gap_thinning.GapThinning) else parent
        grid = sample_field(review.Median(base), sections.data, table.vent[1],
                            n_angles=720 if isinstance(parent, ProtectedReach) else 240)
        if phase_shapes:
            return _shape_review(table, compiled, grid, sections, output, exclude, split_lobes,
                                 flanks=phase_flanks, ash=unresolved_ash, transport=phase_transport,
                                 core=phase_core, continuation=excess_continuation)
        model = joint.fit(compiled, sequence=grid, fixed_total=True, ghost=ghost, sections=sections,
                          split_lobes=split_lobes, regional=regional and split_lobes is not None,
                          proximal=proximal)
        return write_review(model, output, excluded=exclude, sections=sections,
                            sequence_record=dict(source="section sums", input_sha256=table.sha256),
                            use_crosswind=use_crosswind, regional=regional)
    if (sequence_fit is None) != (sequence_input is None):
        raise ValueError("Supply both --sequence-fit and --sequence-input")
    grid = record = None
    if sequence_fit is not None:
        grid, record = _sequence(sequence_fit, sequence_input, table.vent, output)
    model = joint.fit(compiled, latent_power=1.5 if latent_phase is not None else None,
                      sequence=grid, fixed_total=fixed_total, ghost=ghost, use_crosswind=use_crosswind,
                      split_lobes=split_lobes, regional=regional, proximal=proximal)
    return write_review(model, output, excluded=exclude, minimum_sections=minimum_sections,
                        sequence_record=record, use_crosswind=use_crosswind, regional=regional and grid is None)
