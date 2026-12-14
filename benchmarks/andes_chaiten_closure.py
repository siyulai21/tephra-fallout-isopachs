"""Independent label-free mass inversion and common-conversion checks for Chaitén.

These calculations condition on the printed workbook precision. They test internal
arithmetic and are not uncertainty estimates for the density of a real deposit.
"""
from decimal import Decimal as D, ROUND_HALF_EVEN


def infer_diameters(counts, bulk, particle, initial_mm=64):
    """Solve the common unit-volume mass constraint before reading any named composition."""
    import numpy as np
    numbers = np.asarray(counts, dtype=float)
    scales = numbers.max(axis=0)
    x = numbers / scales
    target = np.full(len(x), bulk, dtype=float)

    def solution(rows):
        coefficients, _, rank, singular = np.linalg.lstsq(x[rows], target[rows], rcond=None)
        if rank != numbers.shape[1]:
            raise ValueError("Diameter inversion lacks full column rank")
        diameter = 1000*np.cbrt(6*coefficients / (scales*np.pi*particle))
        return coefficients, diameter, int(rank), float(singular[0]/singular[-1])

    _, diameters, rank, condition = solution(slice(None))
    withheld, deviations = [], []
    for i in range(len(x)):
        beta, d, _, _ = solution(np.arange(len(x)) != i)
        withheld.append(abs(float(x[i] @ beta)-bulk))
        deviations.append(float(np.abs(d/diameters-1).max()))
    if max(withheld) >= 1e-8 or max(deviations) >= 1e-8:
        raise ValueError("Check conditioning and leave-one-out residuals")
    bounds = [float(initial_mm)]
    for diameter in diameters:
        bounds.append(float(2*diameter-bounds[-1]))
    return dict(number_of_sites=len(x), rank=rank, scaled_condition=round(condition, 4),
                diameter_mm=np.round(diameters, 9).tolist(),
                reconstructed_edges_mm=np.round(bounds, 8).tolist(),
                all_held_mass_errors_under_1e_8_kg_m3=True, all_held_diameter_changes_under_1e_8_relative=True)


def limits(integer, fine, shift=None):
    """Project simultaneous display inequalities onto the common density axis.

    Each integer pair (k, m) implies m <= rho*k + delta < m+1. When delta
    varies, include 0 <= delta < 1, then require every lower limit for delta
    to be less than every upper limit. This is necessary and sufficient.
    """
    lower, upper = D(0), D("Infinity")

    def constrain(slope, y, a, b):
        nonlocal lower, upper
        if slope:
            lower = max(lower, (y-a)/slope)
            upper = min(upper, (y+b)/slope)
        elif y:
            upper = D(0)

    for k, y in fine:
        constrain(k, y, D(".05"), D(".05"))
    if shift is not None:
        for k, y in integer:
            constrain(k, y, shift, 1-shift)
    else:
        entries = [(D(0), D(0)), *integer]
        for a, u in entries:
            for b, v in entries:
                # u-rho*a < v+1-rho*b
                if b > a:
                    upper = min(upper, (v+1-u)/(b-a))
                elif b < a:
                    lower = max(lower, (v+1-u)/(b-a))
                elif v+1 <= u:
                    upper = D(0)
    return lower, upper


def common_conversion(components, printed, controls, nominal=1250):
    """Drop the two-step assumption and let a single integer-label shift vary."""
    def terms(name, cm):
        return [(D(str(f))*cm/100, D(z))
                for f, z in zip(components[name], printed[name], strict=True)]

    integer, fine = [], []
    for key, depth in controls.items():
        a, b, c = terms(key, D(depth))
        integer.extend((a, b))
        fine.append(c)
    shift_lo = max(m-k*nominal for k, m in integer)
    shift_hi = min(m+1-k*nominal for k, m in integer)
    dmin, dmax = limits(integer, fine)

    def feasible(k, depth):
        a, b, c = terms(k, depth)
        # Cheap screen before eliminating the common shift a second time.
        if any(p*dmin >= m+1 or p*dmax < m-1 for p, m in (a, b)):
            return False
        lo, hi = limits([*integer, a, b], [*fine, c])
        return lo < hi

    def text(x):
        return f"{x:.9f}"

    def bounds(shift):
        return [text(v) for v in limits(integer, fine, shift)]

    alternatives = {}
    for name in sorted(set(components)-set(controls)):
        # Search every tenth consistent with even the weakest upper bound
        # (sum of three upper limits at the least conversion density).
        last = int((sum(map(D, printed[name]))+D("2.05")) * 1000 / dmin)
        alternatives[name] = [str(D(t)/10) for t in range(last+1) if feasible(name, D(t)/10)]
    even_fail = []
    for key, depth in controls.items():
        for slope, label in terms(key, D(depth))[:2]:
            a = (slope*nominal).quantize(D(".1"), rounding=ROUND_HALF_EVEN)
            if a.quantize(D(1), rounding=ROUND_HALF_EVEN) != label:
                even_fail.append(key)
    return dict(controls=len(controls), shift_endpoints_at_1250=[text(shift_lo), text(shift_hi)],
                density_endpoints_shift_0_50=bounds(D(".5")),
                density_endpoints_shift_0_55=bounds(D(".55")),
                density_endpoints_free_shift=bounds(None), free_shift_tenths_cm=alternatives,
                half_even_two_stage_failures=sorted(set(even_fail)))
