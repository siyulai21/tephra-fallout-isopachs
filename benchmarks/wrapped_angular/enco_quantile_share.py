"""Rational checks of the synthetic examples in enco-quantile-share.

No field observations, imports from the model, or floating-point functions.
The finite series and range checks are specific to these arguments.
"""

from fractions import Fraction as Q
from functools import lru_cache

C = (Q(".39894228040143267793994605993438186847585863116"),
     Q(".39894228040143267793994605993438186847585863117"))
S = Q(1, 2)
ALPHA = Q(1, 40)


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def normalization():
    """Verify lower and upper bounds on 1/sqrt(2π) by Machin's identity."""
    def atan(x):
        # The last negative term is a lower sum.
        lo = sum((-1)**k * x**(2*k+1) / (2*k+1) for k in range(40))
        return lo, lo + x**81 / 81

    a, b = atan(Q(1, 5))
    c, d = atan(Q(1, 239))
    lo, hi = 16*a-4*d, 16*b-4*c
    require(3 < lo < hi < 4 and 2*hi*C[0]**2 < 1 < 2*lo*C[1]**2, "normalization")
    return lo, hi


@lru_cache(None)
def cdf(x):
    """Integrate the Taylor polynomial for exp(−t²/2) between zero and |x|."""
    x = Q(x)
    require(abs(x) <= 8, "outside CDF check range")
    if x < 0:
        lo, hi = cdf(-x)
        return 1-hi, 1-lo
    # Enclose by degrees n−1 (odd) and n (even) in t²/2.
    # The Taylor remainder has alternating sign for every nonnegative t.
    n = 52 if x <= 3 else 180
    acc, term = Q(0), x
    for k in range(n):
        acc += term / (2*k+1)
        term *= -x*x / (2*(k+1))
    lo = S + C[0]*acc
    hi = S + C[1]*(acc+term/(2*n+1))
    require(0 <= acc and S <= lo <= hi < 1, "CDF bounds")
    return lo, hi


@lru_cache(None)
def exponential(x):
    """Enclose a positive series with a geometric remainder, or invert it."""
    x = Q(x)
    require(abs(x) <= 5, "outside exponential check range")
    if x < 0:
        lo, hi = exponential(-x)
        return 1/hi, 1/lo
    acc, term = Q(1), Q(1)
    for k in range(1, 81):
        term *= x/k
        acc += term
    return acc, acc + term*x/81/(1-x/82)


def psi_at(r, z0, z1):
    """Avoid any numerical probit inversion by testing supplied endpoints."""
    require(cdf(z0)[1] < r < cdf(z1)[0], "probit bracket")
    return (cdf(z0-S)[0] * exponential(S*S/2-S*z1)[0],
            cdf(z1-S)[1] * exponential(S*S/2-S*z0)[1])


def check():
    normalization()
    a, b = Q("-1.96"), Q("-1.9599")
    require(cdf(a)[1] < ALPHA < cdf(b)[0], "alpha")
    low = exponential(S*a+S**2/2)[0] * cdf(-b-S)[0]
    high = exponential(S*b+S**2/2)[1] * cdf(-a-S)[1]
    require(Q(".394") < low < high < Q(".395"), "body")
    require(cdf(b+S)[1] < Q(".1"), "unconditional amplitude floor")

    # A mean of 0.55 and percentile 10 require ψ(R) ≥ 5/11.
    left = psi_at(Q(".70"), Q(".5244"), Q(".5245"))
    center = psi_at(Q(".80"), Q(".8416"), Q(".8417"))
    right = psi_at(Q(".95"), Q("1.6448"), Q("1.6449"))
    limit = ALPHA / Q(".055")
    require(max(left[1], right[1]) < limit < center[0], "two-sided share")
    require(Q(".055") * Q(".20") < low, "80% attainable")
    require(ALPHA < left[0] and Q(".30") < low, "70% attainable when x=1")

    # Concavity gives a global upper from a tangent at r0=Φ(1).
    f0, f1 = cdf(S)
    h0, h1 = exponential(-S*S/2)
    grad_low = 1 - S*f1/(C[0]*h0)
    grad_high = 1 - S*f0/(C[1]*h1)
    tangent = f1*exponential(-Q(3, 8))[1] + grad_high*(1-cdf(Q(1))[0])
    require(0 < grad_low < grad_high and tangent < Q(".48") < ALPHA/Q(".05"),
            "incompatible ratio")

    # Atom at Y=0 with mass .95. Conditional p=.5 on the other branch.
    require(2*ALPHA*S == ALPHA and Q(".691") < f0 < f1 < Q(".692"), "atom share")
    x0, x1 = exponential(S*S/2)
    require(Q(".0566") < 2*ALPHA*x0 < 2*ALPHA*x1 < Q(".0567"), "atom ratio")

    epsilon = Q(1, 10**8)
    e0, e1 = exponential(epsilon**2/2)
    require(S-epsilon < cdf(-epsilon)[0]*e0 < cdf(-epsilon)[1]*e1 < S, "small scale")
    require(Q("6e-16") < cdf(-8)[0] < cdf(-8)[1] < Q("7e-16"), "tail size")
    require(Q("3e-14") < cdf(Q("-7.5"))[0] < cdf(Q("-7.5"))[1] < Q("3.3e-14"),
            "tail share")
    return {"body": (low, high), "psi(.70)": left, "psi(.80)": center, "psi(.95)": right,
            "psi_upper": (0, tangent)}


def display(value, high):
    """Display a nonnegative bound outward to four decimal places."""
    require(value >= 0, "negative display value")
    sign = -1 if high else 1
    n = sign * ((sign*Q(value)*10000) // 1)
    return f"{n//10000}.{n%10000:04d}"


if __name__ == "__main__":
    for key, (lo, hi) in check().items():
        print(f"{key} in [{display(lo, False)}, {display(hi, True)}]")
    print("Rational checks passed")

