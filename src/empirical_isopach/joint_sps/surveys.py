"""Geological hypotheses and location-blocked development splits."""

import numpy as np

from ..core.earth import EarthDomain
from ..core.validation import spatial_folds


def scenarios(slug):
    """Alternative nomenclatures do not define disjoint additional fallout."""
    if slug == "ilopango-tbj":
        return {"modern": dict(exclude=("BasalFine", "BasalCoarse", "T1fall", "T2")),
                "historical": dict(exclude=("A", "B", "E", "G"))}
    if slug == "shikotsu-1":
        return {"pumice": dict(exclude=("basal_fall",)),
                "basal": dict(exclude=("Spfa1_package",))}
    if slug == "mazama":
        return {"split": dict(split=("LPU", 67.5, "ELPU", "NLPU"))}
    return {"standard": {}}


def folds(table):
    """All visits to a position move together. Repeated test designs overlap."""
    xy = table.data.xy
    block = spatial_folds(xy)
    for i in range(4):
        yield f"block-{i + 1}", block == i
    radius = EarthDomain.wgs84(table.vent[1]).rho(xy)
    yield "distal", radius >= np.quantile(np.unique(radius), .75)


def distinct_beds(slug):
    """Stratigraphic links for separately logged beds outside a shared section.

    These identify nomenclature, never wind, thickness or model eligibility.
    """
    return {
        "aniakchak-1931-t1": ("T1", "T2", "T3"),
        "hudson-1991": ("I",),
        "laacher-see": ("LLST", "MLST_A"),
        "mazama": ("CIA",),
        "middle-pumice": ("MP-A0", "MP-A", "MP-C"),
        "mocho-neltume": ("MC4A", "MC4B", "MC4C"),
        "tambora": ("F5", "F6"),
    }.get(slug, ())


def primary(slug):
    """One nomenclature and the same stratigraphic links for every training split."""
    return dict(next(iter(scenarios(slug).values())), confirmed=distinct_beds(slug))
