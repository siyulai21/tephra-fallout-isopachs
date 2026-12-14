"""Fixed-fold comparisons of missing angular support and radius across the survey rim."""

from .calibration_distal import KINDS, POPULATIONS, require
from .calibration_distal_weights import (
    MARGINS, collect, contrast, mean, metrics, scored, summarize,
)

VIEWS = ("angular_support", "measured_support")
BANDS = {"angular": ("near", "far"), "radial": ("supported", "unsupported")}


def assignment(row, view):
    """A row enters at most once per question and support definition."""
    supported = row[view]
    if supported is None:
        return
    require(supported in (0, 1), "Invalid support indicator")
    radius = row["radial"]
    if radius in ("near", "far"):
        yield "angular", radius, "reference" if supported else "target"
    if radius in ("near", "rim"):
        yield "radial", "supported" if supported else "unsupported", "target" if radius == "near" else "reference"


def prefix(label, values):
    return {label+"_"+k: v for k, v in metrics(values).items()}


def cells(rows, view, margin):
    roster = collect(rows, "eruption", "fold")
    indexed = {}
    for row in rows:
        for question, band, side in assignment(row, view):
            key = row["eruption"], row["fold"], question, band, row["kind"], side
            indexed.setdefault(key, []).append(scored(row, margin))
    for (survey, fold), observations in sorted(roster.items()):
        first = observations[0]
        for question, bands in BANDS.items():
            for band in bands:
                for kind in KINDS:
                    key = survey, fold, question, band, kind
                    a = indexed.get((*key, "target"), [])
                    b = indexed.get((*key, "reference"), [])
                    target, reference = mean(a), mean(b)
                    # Two upper limits on errors do not bound their difference.
                    delta = contrast(target, reference)
                    if delta is not None and kind != "measurement":
                        delta["log_ratio"] = None
                    base = dict(eruption=survey, fold=fold, named=first["named"], broad=first["broad"],
                                target=len(a), reference=len(b), unit="pair")
                    ledger = dict(view=view, margin=margin, question=question, band=band, kind=kind, **base,
                                  eligible=int(delta is not None), **prefix("target", target),
                                  **prefix("reference", reference), **metrics(delta))
                    pair = None if delta is None else dict(**base, **delta, kind=kind, question=question, band=band)
                    yield ledger, pair


def matched(sites):
    tables = {"cells": [], "contrasts": [], "contrast-omissions": []}
    for view in VIEWS:
        for margin in MARGINS:
            pairs = []
            for ledger, common in cells(sites, view, margin):
                tables["cells"].append(ledger)
                if common is not None:
                    pairs.append(common)
            for question, bands in BANDS.items():
                for band in (*bands, "combined"):
                    for population in ("measurement", "all"):
                        selected = [p for p in pairs if p["question"] == question
                                    and (band == "combined" or p["band"] == band)
                                    and p["kind"] in POPULATIONS[population]]
                        keys = dict(view=view, margin=margin, question=question, band=band, population=population)
                        for entry in summarize(selected, sites, keys, weights=("survey", "named", "broad")):
                            group = "contrasts" if entry["omitted"] is None else "contrast-omissions"
                            tables[group].append(entry)
    return tables
