"""High precision checks when two ordinary log densities differ at the absolute tolerance."""

from decimal import Decimal, localcontext
import numpy as np
from scipy.special import logsumexp

PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
ATOL = 1.0e-8
RTOL = 1.0e-9


def _dot(u, v):
    return sum((x * y for x, y in zip(u, v, strict=True)), start=Decimal(0))


def decimal_log_density(y, m, b, noise, flat):
    """Independent calculation from binary64 inputs. No covariance products in float.

    For a flat amplitude form Gaussian differences against the last reading.
    The constant column then cancels. For point densities keep it in B.
    """

    def real(x):
        return Decimal.from_float(float(x))

    with localcontext() as ctx:
        ctx.prec = 50
        r = [real(a) - real(t) for a, t in zip(y, m, strict=True)]
        x = [list(map(real, row)) for row in b]
        e = [list(map(real, row)) for row in noise]
        if flat:
            # Difference means before subtracting them from the readings. This
            # prevents common offsets from consuming significant working digits.
            r = [
                (real(a) - real(y[-1])) - (real(t) - real(m[-1])) for a, t in zip(y[:-1], m[:-1], strict=True)
            ]
            x = [[v - u for v, u in zip(row, x[-1], strict=True)] for row in x[:-1]]
            e = [
                [value - row[-1] - e[-1][j] + e[-1][-1] for j, value in enumerate(row[:-1])] for row in e[:-1]
            ]
        l = []
        w = []
        logdet = Decimal(0)
        for i, residual in enumerate(r):
            row = []
            for j in range(i):
                t = e[i][j] + _dot(x[i], x[j]) - _dot(row, l[j][:-1])
                row.append(t / l[j][j])
            d = (e[i][i] + _dot(x[i], x[i]) - _dot(row, row)).sqrt()
            w.append((residual - _dot(row, w)) / d)
            logdet += 2 * d.ln()
            l.append([*row, d])
        return -(_dot(w, w) + len(w) * (2 * PI).ln() + logdet) / 2


def discrepancy(score, reference, prior):
    """Compare before and after normalization, without a subtraction of infinities."""
    a, b, p = (np.ravel(q) for q in (score, reference, prior))
    if not np.isfinite([a, b]).all() or not np.isfinite(logsumexp(p)):
        raise ValueError("Non-finite probability inputs")
    delta = np.abs(a - b)
    i = int(np.argmax(delta))
    mark = delta >= ATOL
    l = a + p
    r = b + p
    top = (l >= l.max() - 40) | (r >= r.max() - 40)
    z = logsumexp(l)
    zr = logsumexp(r)

    def flagged(x):
        values = x[mark & np.isfinite(p)]
        return float(logsumexp(values) - logsumexp(x)) if len(values) else None

    return dict(
        label=i,
        score=float(a[i]),
        reference=float(b[i]),
        max_abs=float(delta[i]),
        max_relative=float(np.max(delta / np.maximum(1.0, np.abs(b)))),
        max_near=float(np.max(delta[top])),
        near=int(top.sum()),
        flagged=int(mark.sum()),
        flagged_positive=int((mark & np.isfinite(p)).sum()),
        log_flagged=flagged(l),
        log_flagged_reference=flagged(r),
        log_evidence_difference=float(z - zr),
        tv=float(0.5 * np.abs(np.exp(l - z) - np.exp(r - zr)).sum()),
    )


def resolve(record, y, primary, other, b, noise, flat):
    first = decimal_log_density(y, primary, b, noise, flat)
    second = first if other is primary else decimal_log_density(y, other, b, noise, flat)
    record.update(
        decimal=str(first),
        decimal_reference=str(second),
        score_error=float(Decimal.from_float(record["score"]) - first),
        reference_error=float(Decimal.from_float(record["reference"]) - second),
    )
    worst = max(
        abs(record["score_error"]) / max(1.0, abs(float(first))),
        abs(record["reference_error"]) / max(1.0, abs(float(second))),
    )
    if not (
        record["max_relative"] < RTOL
        and worst < RTOL
        and record["max_near"] < ATOL
        and abs(record["log_evidence_difference"]) < ATOL
        and record["tv"] < ATOL
    ):
        raise ArithmeticError(f"Full label likelihood disagreement: {record}")
    return record
