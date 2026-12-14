"""Cell objective, independent residual witnesses and analytic controls for COUPLED.md."""

from dataclasses import dataclass

import numpy as np

from .calibration_oracle_coupled_grid import DILUTION, Basis
from .calibration_receipts import require


@dataclass
class AngularProducts:
    """Matrices in the common 17-dimensional angular basis, still separate by ring."""

    second: np.ndarray
    first: np.ndarray
    square: np.ndarray

    def gram(self, basis):
        # B[r,k,l] = radial[r,l]*U[k,harmonic[l]]. Columns of one order
        # and parity all share the same weighted angular moment.
        radial, harmonic = basis.radial, basis.harmonic
        result = np.empty((len(harmonic), len(harmonic)))
        for j in np.unique(harmonic):
            keep = harmonic == j
            result[keep] = radial[:, keep].T @ (self.second[:, j, harmonic]*radial)
        return result

    def subtract_low_modes(self, scalar):
        """Subtract the radial and dipole parts of every mean after its dilution terms."""
        change = self.second[:, :, :3] @ scalar
        first = self.first[:, :, DILUTION]-change
        square = self.square[DILUTION]-np.einsum("rka,rka->a", scalar, 2.*first[:, :3]+change[:, :3])
        return first, square


def products(weights, angular, target, correction, chunk=8):
    """Compress the 147 distinct target-minus-dilution fields without copying the full array."""
    n, m = weights.shape
    k, a = angular.shape[1], correction.shape[-1]
    require(target.shape == (n, m) and correction.shape[:2] == weights.shape
            and angular.shape[0] == m and np.min(weights) > 0., "Changed cell geometry")
    second = np.empty((n, k, k))
    first = np.empty((n, k, a))
    square = np.zeros(a)
    for start in range(0, n, chunk):
        sl = slice(start, start+chunk)
        moment = angular.T*weights[sl, None, :]
        diff = target[sl, :, None]-correction[sl]
        second[sl] = moment @ angular
        first[sl] = moment @ diff
        square += np.einsum("ij,ijk,ijk->k", weights[sl], diff, diff)
    return AngularProducts(second, first, square)


def right_side(basis, first):
    """Dᵀx in the full coefficient parameterization, with null columns included."""
    radial, harmonic = basis.radial, basis.harmonic
    values = np.empty((len(harmonic), first.shape[-1]))
    for j in np.unique(harmonic):
        columns = harmonic == j
        values[columns] = radial[:, columns].T @ first[:, j]
    return values


@dataclass
class Witness:
    low: np.ndarray
    high: np.ndarray
    vectors: np.ndarray
    multipliers: np.ndarray
    norms: np.ndarray
    cancellation: np.ndarray
    diagnostics: dict


def solve(gram, right, square, radius):
    """Use a ridge proposal, then assess its actual residual and support function."""
    require(radius > 0. and gram.shape == (len(right),)*2 and square.shape == (right.shape[1],),
            "Invalid ball or cell moments")
    eigen, vectors = np.linalg.eigh((gram+gram.T)*.5)
    values = np.maximum(eigen, 0.)[:, None]
    at = vectors.T @ right
    lo = np.zeros_like(square)
    hi = np.maximum(1., 2.*np.linalg.norm(right, axis=0)/radius)
    for _ in range(70):
        middle = (lo+hi)/2.
        coordinates = at/(values+middle)
        within = np.einsum("ij,ij->j", coordinates, coordinates) <= radius**2
        hi = np.where(within, middle, hi)
        lo = np.where(within, lo, middle)
    proposed = vectors @ (at/(values+hi))
    limit = (1.-1.e-12)*radius
    proposed *= limit/np.maximum(limit, np.linalg.norm(proposed, axis=0))
    norms = np.linalg.norm(proposed, axis=0)

    # Both the multiplier and eigendecomposition drop out of these two bounds.
    projection = gram @ proposed
    linear = np.einsum("ij,ij->j", proposed, right)
    quadratic = np.einsum("ij,ij->j", proposed, projection)
    raw = square-2.*linear+quadratic
    length = np.sqrt(np.maximum(0., raw))
    gradient = np.linalg.norm(right-projection, axis=0)
    support = square-linear-radius*gradient
    lower = np.maximum(0., np.divide(support, length, out=np.zeros_like(raw), where=length > 0.))
    total = np.abs(square)+2.*np.abs(linear)+np.abs(quadratic)
    cancellation = np.divide(raw, total, out=np.zeros_like(raw), where=total > 0.)
    diagnostics = dict(
        smallest_eigenvalue=float(eigen[0]), largest_eigenvalue=float(eigen[-1]),
        asymmetry=float(np.abs(gram-gram.T).max()), clipped=int((raw < 0.).sum()),
        smallest_square=float(raw.min()), worst_gap=float((length-lower).max()),
        worst_crossing=float((lower-length).max()), maximum_norm=float(norms.max()),
        cancellation_ratio=float(cancellation.min()),
    )
    return Witness(lower, length, proposed, hi, norms, cancellation, diagnostics)


def checked(diagnostics, radius):
    d = diagnostics
    return bool(
        np.isfinite(list(d.values())).all()
        and d["smallest_eigenvalue"] >= -1.e-10*max(1., d["largest_eigenvalue"])
        and d["maximum_norm"] <= radius and d["smallest_square"] >= -1.e-12
        and d["worst_gap"] <= 1.e-6 and d["worst_crossing"] <= 1.e-7
    )


def dense(weights, angular, target, basis, scalar, correction, beta, radius, chunk=8):
    """Compute support and feasible norm from explicit rows. No Gram matrix appears."""
    norm2, dot = 0., 0.
    derivative = np.zeros(len(beta))
    for start in range(0, len(weights), chunk):
        sl = slice(start, start+chunk)
        root = np.sqrt(weights[sl])
        design = (root[:, :, None]*basis.rows(angular, sl)).reshape(-1, len(beta))
        x = (root*(target[sl]-correction[sl]-scalar[sl] @ angular[:, :3].T)).ravel()
        residual = x-design @ beta
        derivative += design.T @ residual
        norm2 += residual @ residual
        dot += residual @ x
    norm = np.sqrt(norm2)
    support = dot-radius*np.linalg.norm(derivative)
    return float(max(0., support/norm) if norm else 0.), float(norm)


def manufactured():
    """An exactly soluble radial dipole with a null column and an optional active constraint."""
    n, m, steps = 8, 32, 12
    h, b = (2.*np.pi/k for k in (n, m))
    z = (np.arange(n)+.5)*h
    theta = (np.arange(m)+.5)*b
    angular = np.column_stack((np.ones(m), np.sinc(1./m)*np.cos(theta), np.sinc(1./m)*np.sin(theta)))
    exact = 2.*np.sin(z)*np.sinc(1./n)
    midpoint = 2.*np.sin(z[:, None]+h*((np.arange(steps)+.5)/steps-.5)).mean(axis=1)
    radius = .75
    results = []
    for size in (2., .5):
        minimum = max(0., size-radius)
        expected = minimum*np.sinc(1./n)*np.sinc(1./m)
        answers = []
        for radial in (exact, midpoint):
            basis = Basis(np.column_stack((np.ones(n), radial, radial, np.zeros(n))), np.array([0, 1, 2, 0]))
            d = basis.rows(angular).reshape(-1, 4)/np.sqrt(n*m)
            x = d[:, 1:2]*size
            result = solve(d.T @ d, d.T @ x, np.sum(x*x, axis=0), radius)
            answers.append((float(result.low[0]), float(result.high[0]), checked(result.diagnostics, radius)))
        # f, the companion sine and target each have |second z derivative| <= 2 times amplitude.
        delta = 2.*h**2/(24*steps**2)*(size+radius*np.sqrt(2.))
        low = max(0., answers[1][0]-delta)
        high = answers[1][1]+delta
        passed = (all(a[2] for a in answers) and low-1.e-7 <= expected <= high+1.e-7
                  and max(abs(expected-v) for v in answers[0][:2]) <= 1.e-7)
        results.append(dict(size=size, continuous=minimum, discrete=expected, exact_low=answers[0][0],
                            exact_high=answers[0][1], lower=low, upper=high, passed=bool(passed)))
    return results
