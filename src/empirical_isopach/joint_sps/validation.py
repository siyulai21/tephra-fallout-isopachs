"""Paired development tests on untouched sections and directly attributed packages."""


import numpy as np
from scipy.special import logsumexp

from ..core.sections import reduce_sections
from .templates import EXCESS, certain, resolve


def _target(d, i):
    if d.interval[i]:
        return "range", d.log_value[i], d.interval_log_upper[i]
    if d.reported_minimum[i] or d.lower_censored[i]:
        return "minimum", d.log_value[i], np.inf
    if d.censored[i]:
        return "upper", -np.inf, d.log_value[i]
    return "measured", d.log_value[i], d.log_value[i]


def records(test, reference, free=None, joint=None):
    """One line per eligible observation, including explicit prediction gaps."""
    owners = () if joint is None else joint.owners
    sections = reduce_sections(test)
    for scope, d in (("section", sections.data), ("package", test.data)):
        predictions = {}
        if scope == "section" and reference is not None:
            predictions["survey"] = reference.logs(d.xy, native=True)[:, None]
            predictions["survey_tail"] = reference.logs(d.xy)[:, None]
        if joint is not None:
            raw = np.column_stack([c.logs(d.xy, native=True) for c in joint.components])
            mapped = np.column_stack([c.logs(d.xy) for c in joint.components])
            predictions.update(native=raw, continued=mapped, free=free.log_components(d.xy),
                               joint=mapped + joint.offsets)
        for i in range(len(d.xy)):
            if scope == "package":
                row = test.readings[i]
                if not certain(row):
                    continue
                indices = resolve(row.phases, owners)
                key, label = row.evidence, row.phases
            else:
                indices = tuple(range(len(owners)))
                key, label = sections.ids[i], "whole"
            kind, lo, hi = _target(d, i)
            out = dict(scope=scope, key=key, label=label, kind=kind, lo=lo, hi=hi,
                       east_km=d.xy[i, 0], north_km=d.xy[i, 1], excess=EXCESS in owners)
            for name, logs in predictions.items():
                if name.startswith("survey"):
                    z = logs[i, 0]
                else:
                    # A sparse pool may first appear after the control fit.
                    # Each model scores only the fields it actually owns.
                    selected = indices
                    if name == "free":
                        selected = (tuple(range(len(free.owners))) if scope == "section"
                                    else resolve(label, free.owners))
                    if not selected:
                        continue
                    z = logsumexp(logs[i, list(selected)])
                out[name] = z
                out[name + "_error"] = z - np.clip(z, lo, hi)
            yield out


def summary(frame, group_columns):
    """Mean absolute log distance to the observation set on the same held-out rows."""
    import pandas as pd

    out = []
    for keys, part in frame.groupby([*group_columns, "scope", "kind"], sort=False):
        fields = ["native", "continued", "free", "joint"]
        if keys[-2] == "section":
            fields += ["survey", "survey_tail"]
        ix = part.reindex(columns=fields).notna().all(axis=1)
        r = dict(zip([*group_columns, "scope", "kind"], keys, strict=True))
        r.update(available=int(ix.sum()), eligible=len(part))
        for key in fields:
            errors = part.reindex(columns=[key + "_error"]).loc[ix].iloc[:, 0]
            r[key] = errors.abs().mean()
            r[key + "_bias"] = errors.mean()
        out.append(r)
    return pd.DataFrame(out)


def evidence(table, sections, model):
    """Trace each reading to its package operator and its shared section constraint.

    The SHA-256, CSV row number and EvidenceID link to the original Site and
    Reference strings without interpreting those strings as statistical weights.
    """
    from .fit import operator

    decisions = [operator(r, model.owners, table.data, i) for i, r in enumerate(table.readings)]
    unresolved = {row.section for row, (op, _) in zip(table.readings, decisions, strict=True)
                  if op not in {"package", "mixture"}}
    routes = {}
    d = sections.data
    for i, sid in enumerate(sections.ids):
        if sid in unresolved and EXCESS not in model.owners:
            route = "reference only" if d.reported_minimum[i] else "subtotal ceiling"
        elif d.reported_minimum[i]:
            route = "total floor" if sid in unresolved else "covered by package"
        else:
            route = "total " + _target(d, i)[0]
        if route.startswith("total ") and sid not in unresolved and EXCESS in model.owners:
            route = "named sum and overall ceiling"
        routes[sid] = route
    for i, (row, (op, groups)) in enumerate(zip(table.readings, decisions, strict=True)):
        names = "|".join("+".join(model.components[j].name for j in g) for g in groups)
        yield dict(source_row=table.data.row_ids[i], evidence=row.evidence, section=row.section,
                   phases=row.phases, scope=row.scope, attribution=row.attribution,
                   kind=_target(table.data, i)[0], completeness=row.section_completeness,
                   operator=op, mapped=names,
                   section_use=routes.get(row.section, "unbounded partial section"))
