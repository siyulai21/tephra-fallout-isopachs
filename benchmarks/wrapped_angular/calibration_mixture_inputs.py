"""Exact decimal ring targets and controls for the prescribed annular experiment."""

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import exp, factorial

import numpy as np
from scipy.integrate import quad

from .calibration_design import EARTH, FIELDS, SEEDS, layout, polar, true_log_cm
from .calibration_mixture_bounds import (
    C_LO, DISK, DOWN, UP, Problem, require, thinning, volume,
)
from .calibration_runs import STUDY, digest


OUTPUT = STUDY/"identifiability"/"mixtures"
PLAN = "6dd5359b48c68879236f2d6abff609bb6ba801c01e88c4d99bb6e8565ac8204d"
RINGS = (6, 8)
TOLERANCES = ("0.005", "0.05", "0.20")
LENGTHS = (300, 3000, 10000, 0)
BEARINGS = 512


def radii(seed):
    random = np.random.Generator(np.random.PCG64(seed))
    orientation = random.uniform(-np.pi, np.pi)
    positions = 4.*2.**np.arange(8)*np.exp(random.uniform(-.18, .18, 8))
    return orientation, [format(x, ".9f") for x in positions]


def mean(pulses, radius):
    """The constant factor is correct to over 60 digits, before rounding to twelve."""
    with localcontext() as context:
        context.prec = 60
        value = Decimal(0)
        for pulse in pulses:
            v, k = Decimal(str(pulse.volume)), pulse.shape
            length = Decimal(str(pulse.scale))
            d, x = DISK/length, Decimal(radius)/length
            fraction = 1-(-d).exp()*sum(d**j/factorial(j) for j in range(k))
            value += v*x**(k-2)*(-x).exp()/(C_LO*length**2*factorial(k-1)*fraction)
        return format(value, ".11E")


def quadrature(function, end):
    nodes = [u for u in (1., 3., 10., 30., 100., 300., 600.) if u < end]
    return quad(function, 0., end, epsabs=1.e-14, epsrel=2.e-12, points=nodes)


def radial_check(shape, pulses):
    """Direct positive radial quadrature of the mean of each pulse."""
    records = []
    for j, pulse in enumerate(pulses):
        k = pulse.shape
        end = float(DISK)/pulse.scale
        normalizer = 1.-exp(-end)*sum(end**a/factorial(a) for a in range(k))
        coefficient = pulse.volume/(factorial(k-1)*normalizer)
        total, error = quadrature(lambda x: coefficient*exp(-x)*x**(k-1), end)
        records.append(dict(shape=shape, pulse=j, shape_parameter=k, length_km=pulse.scale,
                            target_km3=pulse.volume, integrated_km3=total, quadrature_error=error,
                            relative=abs(total/pulse.volume-1.)))
    return records


def generator(problem, pulses):
    """Outward enclosure of the true means when the generating rates are allowed."""
    eligible = all(p.shape == 2 and (not problem.longest or p.scale <= problem.longest)
                   for p in pulses)
    if not eligible:
        return False
    for radius, (l, h) in zip(problem.radii, problem.inward, strict=True):
        lower = upper = Decimal(0)
        for p in pulses:
            beta = 1/Fraction(str(p.scale))
            a, b = thinning(beta, radius)
            u, v = volume(beta)
            amount = Decimal(str(p.volume))
            lower = DOWN.add(lower, DOWN.divide(DOWN.multiply(amount, a), v))
            upper = UP.add(upper, UP.divide(UP.multiply(amount, b), u))
        require(l <= lower <= upper <= h, "Known generating mean violates an observation interval")
    return True


def controls():
    """Generate only analytical inputs, with angular, area and radial checks."""
    require(digest(OUTPUT/"PLAN.md") == PLAN, "Changed continuous-mixture registration")
    require(abs(float(DISK)/EARTH.rho_max-1.) < 1.e-12, "Different projection")
    cases, rings, profiles = [], [], []
    for shape, pulses in FIELDS.items():
        profiles.extend(radial_check(shape, pulses))
        for seed in SEEDS:
            orientation, radii_km = radii(seed)
            bearing, xy, *_ = layout(seed)
            require(bearing == orientation, "Different orientation stream")
            site_radii = EARTH.rho(xy).reshape(8, 12)
            targets = []
            for j, r in enumerate(radii_km):
                t = mean(pulses, r)
                targets.append(t)
                theta = (np.arange(BEARINGS)+.5)*2.*np.pi/BEARINGS
                circle = polar(np.full(BEARINGS, float(r)), theta)
                measured = float(np.exp(true_log_cm(shape, circle, bearing)).mean())
                rings.append(dict(shape=shape, seed=seed, ring=j+1, radius_km=r, mean_cm=t,
                                  angular_cm=measured, relative=abs(measured/float(t)-1.),
                                  survey_radius_error=float(np.max(np.abs(site_radii[j]-float(r))))))
            cases.append(dict(shape=shape, seed=seed, radii_km=radii_km, targets_cm=targets,
                              true_km3=sum(p.volume for p in pulses)))
    require(len(rings) == 96 and len(cases) == 12, "Incomplete annular inputs")
    require(max(r["relative"] for r in rings+profiles) < 1.e-9, "Angular or radial control failed")
    require(max(r["survey_radius_error"] for r in rings) <= 1.e-6, "Different original radii")
    return dict(cases=cases, rings=rings, pulses=profiles)


def roster(cases):
    for case in cases:
        shape, seed = case["shape"], case["seed"]
        for count, eps, length in product(RINGS, TOLERANCES, LENGTHS):
            design = Problem.parse(case["radii_km"][:count], case["targets_cm"][:count], eps, length)
            generating = generator(design, FIELDS[shape])
            header = dict(shape=shape, seed=seed, rings=count, tolerance=eps, longest_km=length,
                          true_km3=case["true_km3"], generating_law=generating)
            yield f"{shape}-{seed}-{count}-{eps}-{length}", header, design
