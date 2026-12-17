"""Expected CRPS and equal-tail intervals for the distal survey comparison."""
from dataclasses import dataclass

import numpy as np

from .distal_survey import (CUTS, DESIGNS, FOLLOWUP, POLICIES, WORLDS, candidate, channels,
                            fit, library, survey, target_sites, update)


@dataclass(frozen=True)
class Support:
    order: np.ndarray
    values: np.ndarray
    gaps: np.ndarray

    @classmethod
    def sorted(cls, samples):
        """Sort the state library once per target. Zero gaps handle ties."""
        order = np.argsort(samples, kind="stable")
        values = samples[order]
        return cls(order, values, np.diff(values))

    def score(self, weights, truth, intervals=True):
        """Risk under each forecast and CRPS against the fixed target."""
        probabilities = weights[:, self.order]
        cdf = np.cumsum(probabilities, axis=1)
        f = cdf[:, :-1]
        risk = (f * (1 - f)) @ self.gaps
        # Integrate the two parts of each step on either side of the truth.
        left = np.clip(truth - self.values[:-1], 0, self.gaps)
        outside = max(0, self.values[0] - truth, truth - self.values[-1])
        crps = outside + f**2 @ left + (1 - f)**2 @ (self.gaps - left)
        if not intervals:
            return crps
        lo, hi = (self.values[(cdf >= p).argmax(axis=1)] for p in (.05, .95))
        return risk, crps, hi - lo, (lo <= truth) & (truth <= hi), probabilities @ self.values - truth


def assess_points(supports, targets, forecasts, actual):
    scores = [s.score(forecasts.weights, y) for s, y in zip(supports, targets, strict=True)]
    risk, crps, width, coverage, bias = np.mean(scores, axis=0)
    predicted = forecasts.predictive @ risk
    if np.any(predicted > predicted[0] + 1e-10):
        raise ArithmeticError("Negative predicted value of information")
    return predicted, actual @ crps, actual @ width, actual @ coverage, actual @ bias


def maps(model, truths):
    radii = model.squared_radii()
    library_maps = [[Support.sorted(x) for x in level.T] for level in radii.swapaxes(0, 1)]
    fixed = {w: d.squared_radii()[0] for w, d in truths.items()}
    return library_maps, fixed


def brier(supports, targets, forecasts, actual):
    """Integrate over area with radial coordinate r² and angular spacing 2π/n."""
    result = {}
    for cm, level, fixed in zip((1, 10), supports, targets, strict=True):
        scores = np.array([s.score(forecasts.weights, y, intervals=False)
                           for s, y in zip(level, fixed, strict=True)])
        result[f"km2_{cm}cm"] = np.pi * (actual @ scores.mean(axis=0))
        result[f"coarse_{cm}cm"] = np.pi * (actual @ scores[::2].mean(axis=0))
    return result


def point_values(deposit, locations):
    f = deposit.fields(*locations)
    return {"logT": np.log(f["T"]), "share": f["A"] / f["T"],
            "logV": np.asarray(np.log(deposit.volume()))[..., None]}


def panel(design, world, rotation, repeat, forecasts, law, supports, targets, map_data):
    actual, missed = forecasts.evaluate(law)
    results = {}
    for key, group in supports.items():
        predicted, loss, width, coverage, bias = assess_points(group, targets[key], forecasts, actual)
        if key == "logT":
            results["risk"] = predicted
        results[key] = loss
        results[key + "_bias"] = bias
        if design in ("main", "fixed", "either"):
            results[key + "_width"] = width
            results[key + "_cover"] = coverage
    if map_data is not None:
        maps_by_level, fixed = map_data
        results.update(brier(maps_by_level, fixed[world], forecasts, actual))
    if not all(np.all(np.isfinite(v)) for v in results.values()):
        raise ArithmeticError("Nonfinite score")
    for i, policy in enumerate(POLICIES):
        yield dict(design=design, world=world, rotation=rotation, repeat=repeat, policy=policy,
                   below=missed[i], **{k: v[i] for k, v in results.items()})


def trials():
    for design, (step, cuts) in dict(DESIGNS, fixed=(45, CUTS), either=(45, CUTS)).items():
        followup = design in ("fixed", "either")
        model = library(step, either=design == "either")
        worlds = FOLLOWUP if followup else WORLDS
        repeats = range(6, 12) if followup else range(6)
        map_data = maps(model, WORLDS) if design == "main" else None
        for rotation in range(4):
            site = candidate(rotation)
            locations = target_sites(rotation)
            possible = channels(model, site, cuts)
            values = point_values(model, locations)
            supports = {k: [Support.sorted(x) for x in v.T] for k, v in values.items()
                        if design == "main" or followup or k == "logT"}
            for world, truth in worlds.items():
                law = channels(truth, site, cuts)
                targets = point_values(truth, locations)
                for repeat in repeats:
                    reports = survey(truth, rotation, repeat)
                    forecasts = update(fit(model, reports), possible)
                    yield from panel(design, world, rotation, repeat, forecasts, law,
                                     supports, targets, map_data)


def crossed():
    """Diagnostic only. Change assignment at the candidate given the same training."""
    model = library(45)
    for rotation in range(4):
        site, locations = candidate(rotation), target_sites(rotation)
        possible = channels(model, site, CUTS)
        supports = [Support.sorted(x) for x in point_values(model, locations)["logT"].T]
        targets = point_values(WORLDS["tail"], locations)["logT"]
        for training in ("tail", "transfer"):
            for repeat in range(6):
                baseline = survey(WORLDS[training], rotation, repeat)
                forecasts = update(fit(model, baseline), possible)
                for source in ("tail", "transfer"):
                    law = channels(WORLDS[source], site, CUTS)
                    actual, _ = forecasts.evaluate(law)
                    crps = assess_points(supports, targets, forecasts, actual)[1]
                    scores = dict(zip(POLICIES, crps, strict=True))
                    yield dict(training=training, candidate=source, rotation=rotation,
                               repeat=repeat, **{k: scores[k] for k in ("none", "total", "phase0")})
