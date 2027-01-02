"""Training-only SPS shapes for disjoint owners, the survey and conditional excess."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from ..core.earth import EarthDomain
from ..core.sections import reduce_sections
from ..models import footprints, phase_flanks, steered_survey, unresolved_ash
from ..visualization.deposit_field import PolarField, polar_nodes
from .continuation import project


EXCESS = "Unassigned"


def certain(row):
    return (row.attribution == "certain" and row.scope in {"single_phase", "phase_subset"}
            and row.phases not in ("ALL", "undifferentiated"))


def atoms(label):
    return frozenset(label.split("+"))


def supported(data):
    return footprints.supported(footprints.FieldEvidence.from_rows(data))


def packages(table, *, exclude=()):
    """Prefer separately supported beds. Never add a package to its own members."""
    options = {}
    for i, row in enumerate(table.readings):
        if certain(row) and not atoms(row.phases).intersection(exclude):
            options.setdefault(atoms(row.phases), []).append(i)
    candidates = []
    for units, ix in options.items():
        data = table.data.subset(ix).canonical()
        if supported(data):
            candidates.append((len(units), -len(np.unique(data.xy, axis=0)), "+".join(sorted(units)), data))
    selected, used = {}, set()
    for _, _, label, data in sorted(candidates):
        if not (atoms(label) & used):
            selected[label] = data
            used.update(atoms(label))
    return selected


def resolve(label, owners):
    """Return complete package indices only. Pooled branches always travel together."""
    parts = atoms(label)
    ids = [i for i, name in enumerate(owners) if name != EXCESS and atoms(name) <= parts]
    return tuple(ids) if ids and set.union(*(set(atoms(owners[i])) for i in ids)) == parts else ()


@dataclass(frozen=True)
class Pooled:
    shapes: tuple
    pivot: np.ndarray

    def components(self, xy):
        return np.column_stack([s.log_cm(xy) for s in self.shapes])

    def logs(self, xy):
        return logsumexp(self.components(xy), axis=1, keepdims=True)


def split_unit(data, latitude, bearing, xy, *, ring_support=False):
    """Two orientation hypotheses. Fit the shared SPS radial correction to their sum."""
    earth = EarthDomain.wgs84(latitude)
    data = footprints.FieldEvidence.from_rows(data)
    base = footprints.infer(data, earth, bisector=bearing, ring_support=ring_support)
    score = np.column_stack([s.log_cm(data.xy) for s in base])
    memberships = np.exp(score - logsumexp(score, axis=1, keepdims=True))
    shapes = tuple(replace(s, guard=phase_flanks.learn(data, earth, m))
                   for s, m in zip(base, memberships.T, strict=True))
    pooled = Pooled(shapes, np.array([np.median(data.log_value[~data.censored])]))
    radial = steered_survey._thinning(data, earth, pooled)
    z = pooled.components(xy)
    total = logsumexp(z, axis=1)
    change = radial.apply(total, pooled.pivot[0], earth.rho(xy)) - total
    log_share = pooled.components(data.xy) - pooled.logs(data.xy)
    for raw, share in zip(z.T, log_share.T, strict=True):
        # Conditional shares allocate the rank brackets only. No branch pseudo-sites
        # are scored. The single measured bed enters calibration via its sum.
        yield raw + change, replace(data, log_value=data.log_value + share,
                                    interval_log_upper=data.interval_log_upper + share)


class Mesh:
    def __init__(self, data, latitude, resolution):
        n, m = resolution
        if n < 5 or n % 2 != 1 or m < 4 or m % 2:
            raise ValueError("Use an odd radial and an even angular count for refinement")
        self.r, xy, self.axis = polar_nodes(data, latitude, n, m)
        self.xy = np.vstack([np.zeros((1, 2)), xy])
        self.m = m
        self.latitude = latitude

    def project(self, label, owner, data, z):
        values = np.r_[np.repeat(z[0], self.m), z[1:]]
        if not np.isfinite(values).all():
            raise ArithmeticError("Nonfinite SPS surface")
        field = PolarField(self.r, values.reshape(-1, self.m) / np.log(10.), self.axis)
        return project(label, owner, field, data, allow_short=label != "Survey")

    def one(self, label, data, subtotals=None, *, ring_support=False):
        sample = footprints.FieldEvidence.from_rows(data.canonical(), subtotals)
        earth = EarthDomain.wgs84(self.latitude)
        model = steered_survey._shape(sample, earth, ring_support=ring_support)
        if model is None:
            return None
        thinning = steered_survey._thinning(sample, earth, model)
        raw = model.logs(self.xy)[:, 0]
        z = thinning.apply(raw, model.pivot[0], earth.rho(self.xy))
        # A residual mixture may have a real saddle between lobes.
        if label != EXCESS:
            z = steered_survey.limit_shelves(model, thinning, self.xy, self.r, z)
        return self.project(label, label, data, z)


def subtotals(table, sections):
    """Measured stacks with incomplete section coverage and no explicit limit."""
    limits = {row.evidence for row, flag in zip(table.readings, table.data.reported_minimum, strict=True) if flag}
    rows = zip(sections.data.row_ids, sections.completeness, sections.evidence, strict=True)
    return [row for row, status, sources in rows if status == "partial" and limits.isdisjoint(sources)]


def survey_template(table, *, resolution=(289, 480), ring_support=True):
    """Build the section template with distance-dependent directional support.

    Returns the sections, mesh and native component. Use component.segmented()
    before computing predictions or volumes. The joint publisher uses the default.
    """
    sections = reduce_sections(table)
    mesh = Mesh(table.data, table.vent[1], resolution)
    observed = subtotals(table, sections)
    reference = None
    if supported(sections.data):
        reference = mesh.one("Survey", sections.data, observed, ring_support=ring_support)
    return sections, mesh, reference


def prepare(table, *, resolution=(193, 240), split=None, exclude=(), named_directional=True):
    """Fit every owner at its own locations. Withhold an unresolved terminal band."""
    sections, mesh, reference = survey_template(table, resolution=resolution)
    named, failed = [], []
    for label, data in packages(table, exclude=exclude).items():
        if split and label == split[0]:
            _, angle, east, north = split
            try:
                pair = list(split_unit(data, mesh.latitude, angle, mesh.xy,
                                       ring_support=named_directional))
            except ValueError as err:
                if "positive support on both sides" not in str(err):
                    raise
            else:
                lobes = [mesh.project(alias, label, obs, z)
                         for alias, (z, obs) in zip((east, north), pair, strict=True)]
                if all(lobes):
                    named.extend(lobes)
                    continue
        component = mesh.one(label, data, ring_support=named_directional)
        if component is None:
            failed.append(label)
        else:
            named.append(component)
    return sections, mesh, reference, tuple(named), tuple(failed)


def excess_evidence(table, sections, named, offsets, *, minimum_seeds="off"):
    """Condition residual seeds on training-only named fields.

    Floors remain one-sided and cannot estimate a share. A fully attributed
    subtotal can constrain its owners without inventing another component.
    """
    if minimum_seeds not in {"off", "direct", "anchored"}:
        raise ValueError("Unknown minimum seed policy")
    owners = tuple(c.owner for c in named)
    eligible = {r.section for r in table.readings if not certain(r) or not resolve(r.phases, owners)}
    use = np.array([s in eligible and status == "complete" for s, status in
                    zip(sections.ids, sections.completeness, strict=True)])
    if minimum_seeds != "off":
        mapped = frozenset().union(*(atoms(owner) for owner in owners))
        unresolved = {r.section for r in table.readings
                      if not ((certain(r) or (r.attribution == "ambiguous" and "|" in r.phases))
                              and all(atoms(g) <= mapped for g in r.phases.split("|")))}
        use = np.where(sections.data.reported_minimum,
                       [s in unresolved for s in sections.ids], use)
    data = sections.data.subset(use)
    background = logsumexp(np.column_stack([c.logs(data.xy) for c in named]) + offsets, axis=1)
    positive = unresolved_ash._support(data, background, include_minima=minimum_seeds != "off").canonical()
    if minimum_seeds == "anchored" and positive.reported_minimum.any():
        measured = positive.subset(~positive.reported_minimum)
        if len(np.unique(measured.xy, axis=0)) < 4:
            positive = measured
    # A finite lower and upper endpoint are required for a share. Use the
    # reported lower endpoint of a range, as for the positive residuals.
    # Zero and negative discrepancies stay in the denominator.
    bounded = (~data.censored & ~data.reported_minimum) | data.interval
    residual = -np.expm1(np.minimum(0., background[bounded] - data.log_value[bounded]))
    weight = float(residual.mean()) if residual.size else 0.
    return positive, weight, int(residual.size)


def excess_support(table, sections, named, offsets):
    """The observed support alone, for diagnostics and historical comparisons."""
    return excess_evidence(table, sections, named, offsets)[0]


def share_shape(excess, reference, weight):
    """Borrow native geometry at a single matched log amplitude, then re-screen.

    Both fields come from the same training mesh. The positive residuals
    still supply the rank brackets. The blend never adds survey thickness
    or replaces the observations with samples from a predicted surface.
    """
    if reference is None or weight == 0.:
        return excess, 0.
    data = excess.observations
    delta = excess.logs(data.xy, native=True) - reference.logs(data.xy, native=True)
    aligned = reference.field.log10_cm + delta.mean() / np.log(10.)
    values = (1. - weight)*excess.field.log10_cm + weight*aligned
    field = replace(excess.field, log10_cm=values)
    candidate = project(EXCESS, EXCESS, field, data, allow_short=True)
    # A lost anchor cannot silently remove a previously mappable component.
    return (candidate, weight) if candidate is not None else (excess, 0.)
