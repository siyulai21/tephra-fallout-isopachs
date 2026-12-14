"""Precondition each radial block of the wrapped basis before angular lifting."""

from dataclasses import dataclass
from decimal import Decimal as D, localcontext

import numpy as np
from scipy.linalg import lstsq, qr

from src.empirical_isopach.models.wrapped_angular.geometry import BANDS, heat_weights
from .calibration_oracle import norm_limit
from .calibration_receipts import require

PRECISIONS = (48, 80)


def exact(value):
    """Carry each binary64 primitive into decimal arithmetic without a string round trip."""
    return D.from_float(float(value))


def radial_blocks(radii, scale, power, context):
    """Columns within each order, before the sine and cosine factors."""
    require(power in (1., 2.) and len(BANDS) == 7, "Unregistered radial geometry")
    exponent = int(2*power)
    bands = tuple(map(exact, BANDS))
    spectrum = tuple(map(exact, heat_weights(power)))
    square = exact(scale)**2
    boundary = exact(context.inner_radius_km)**2
    support = exact(context.support)
    diameter = exact(2.*6371.007180918)
    amplitude = D(2)/D(3).sqrt()
    blocks = [[] for _ in spectrum]
    for radius in radii:
        r = exact(radius)
        u = r*r
        rim = (1-u/(diameter*diameter)).sqrt()
        h = r/(u+square).sqrt()*rim
        local = r/(u+bands[0]**2).sqrt()*rim
        ref = 1+sum(h**(2*m)/m**exponent for m in range(1, 4))
        model = sum(a*a*h**(2*m) for m, a in enumerate(spectrum))
        match = (ref/model).sqrt()
        steps = [u/(u+b*b) for b in bands]
        central = steps.copy()
        if u < boundary:
            for j, b in enumerate(bands):
                central[j] += b*b/(u+b*b)*((boundary-u)/(boundary+b*b))**3
        factors = [amplitude*match*a*h**m for m, a in enumerate(spectrum)]
        blocks[0].append([D(4), *(s*factors[0] for s in central)])
        for m in range(1, len(spectrum)):
            row = [s*factors[m] for s in steps]
            if support and m <= 3:
                length = bands[2 if m == 1 else 1]
                envelope = (length/(u+length*length).sqrt())**m
                row.append(support*(local**m-h**m)*envelope/m)
            blocks[m].append(row)
    return [list(zip(*block, strict=True)) for block in blocks]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def orthogonalize(block):
    """Twice-modified Gram–Schmidt on one radial block in the current decimal precision."""
    q = []
    orth = reconstruction = D(0)
    for column in block:
        size = max(map(abs, column))
        if not size:
            continue
        v = list(column)
        coefficients = [D(0)]*len(q)
        for _ in range(2):
            for j, prior in enumerate(q):
                coefficient = dot(prior, v)
                coefficients[j] += coefficient
                v = [x-coefficient*y for x, y in zip(v, prior, strict=True)]
        norm = dot(v, v).sqrt()
        require(norm > 0, "Lost radial rank")
        new = tuple(x/norm for x in v)
        for prior in q:
            orth = max(orth, abs(dot(new, prior)))
        orth = max(orth, abs(dot(new, new)-1))
        q.append(new)
        coefficients.append(norm)
        for i, x in enumerate(column):
            y = sum(c*z[i] for c, z in zip(coefficients, q, strict=True))
            reconstruction = max(reconstruction, abs(x-y)/size)
    return q, orth, reconstruction


def lift(blocks, angles):
    """Return the original ordering with supplemental harmonics at the end."""
    main, extra = [], []
    count = len(BANDS)
    for m, block in enumerate(blocks):
        radial = np.asarray(block, dtype=float).T
        harmonics = [np.ones_like(angles)] if not m else (np.cos(m*angles), np.sin(m*angles))
        for harmonic in harmonics:
            columns = (radial[:, None, :]*harmonic[None, :, None]).reshape(-1, len(block))
            if m and len(block) == count+1:
                main.append(columns[:, :count])
                extra.append(columns[:, count])
            else:
                main.append(columns)
    return np.column_stack(main+extra)


def precondition(radii, angles, scale, power, context):
    checks = {}
    previous = None
    for digits in PRECISIONS:
        with localcontext() as decimal:
            decimal.prec = digits
            raw = radial_blocks(radii, scale, power, context)
            factors, orth, rec = zip(*(orthogonalize(b) for b in raw), strict=True)
            checks[f"orth_{digits}"] = float(max(orth))
            checks[f"reconstruction_{digits}"] = float(max(rec))
            if previous is not None:
                checks["precision_difference"] = float(max(
                    abs(u-v) for old, new in zip(previous, factors, strict=True)
                    for x, y in zip(old, new, strict=True)
                    for u, v in zip(x, y, strict=True)
                ))
            previous = factors
    return lift(raw, angles), lift(factors, angles), checks


class Projection:
    """Column-scaled projection with no rank truncation."""

    def __init__(self, weighted):
        x = weighted[:, np.any(weighted != 0., axis=0)]
        self.scaled = x/np.linalg.norm(x, axis=0)
        self.q, r = qr(self.scaled, mode="economic")
        self.condition = float(np.linalg.cond(r))

    def residual(self, values):
        return values-self.q @ (self.q.T @ values)

    def pivot(self, target):
        coefficients, _, rank, _ = lstsq(self.scaled, target, lapack_driver="gelsy")
        return int(rank), float(np.linalg.norm(target-self.scaled @ coefficients))


@dataclass
class Pair:
    original: Projection
    stable: Projection
    diagnostics: dict


def matrices(grid, scale, power, context, matrix):
    """Bound perturbations on the original coefficient ball before orthogonalization."""
    nominal, stable, checks = precondition(grid.radii, grid.angles, scale, power, context)
    require(matrix.shape == nominal.shape, "Changed coefficient dimensions")
    roots = grid.roots[:, None]
    delta = np.linalg.norm(roots*(nominal-matrix))
    checks["relative_matrix_error"] = float(delta/np.linalg.norm(roots*matrix))
    checks["ball_limit"] = float(delta*norm_limit(matrix.shape[1]))
    first = Projection(roots*matrix)
    second = Projection(roots*stable)
    active = int(first.scaled.shape[1])
    require(active == second.scaled.shape[1] == stable.shape[1], "Changed radial rank")
    checks.update(columns=int(matrix.shape[1]), active=active, condition=first.condition,
                  stable_condition=second.condition)
    return Pair(first, second, checks)


def limits(saved, values, pair):
    """Bound the change in the best RMS while allowing a different minimizing component."""
    first = pair.original.residual(values)
    second = pair.stable.residual(values)
    replay = np.abs(saved-np.linalg.norm(first, axis=0))
    stable = np.linalg.norm(second, axis=0)
    # Subtract the projected residuals themselves, avoiding loss of precision
    # from subtracting two large squared norms.
    first -= second
    delta = np.linalg.norm(first, axis=0)+replay
    low = np.maximum(0., saved-delta)
    high = saved+delta
    old, new = int(saved.argmin()), int(stable.argmin())
    rank, pivot = pair.stable.pivot(values[:, new])
    return dict(
        **pair.diagnostics, rank=rank, pivot_difference=abs(pivot-float(stable[new])),
        replay=float(replay.max()), largest_delta=float(delta.max()),
        outside=float(max(0., (low-stable).max(), (stable-high).max())),
        original_index=old, stable_index=new, original_min=float(saved[old]), stable_min=float(stable[new]),
        lower=float(low.min()), upper=float(high.min()), change=float(stable[new]-saved[old]),
    )
