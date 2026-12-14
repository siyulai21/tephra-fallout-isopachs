"""Directional R1 radiocarbon checks without pooling limiting determinations.

Each age is calibrated separately. Probabilities below refer to a single
dated sample under a specified calendar-age reference, never to the eruption.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import exp, fsum, sqrt
from pathlib import Path

import numpy as np

from benchmarks.european_airfall import json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/sources/reclus-r1"
OUT = ROOT / "data/audits/reclus-r1/ages"
PLAN = "3c2c6d0dfc97ffbb2823b773b8124540dc2ae5cb0afabebb47b94094b363802a"
CURVES = ("SHCal20", "IntCal13", "SHCal13", "IntCal20")
EVENTS = (14100, 14300, 14500, 14580, 14760, 14900, 14940)
SHIFTS = (-500, -250, -100, 100, 250, 500)
LIMIT = 50_000
PAIRS = (
    ("EO-2A", "EO-2C"),
    ("VB-25", "VB-above"),
    ("VB-35", "VB-above"),
    ("PD-below", "PD-above"),
    ("LD-below", "LD-above"),
    ("QL-4294", "QL-4293"),
    ("QL-4294-alt", "QL-4293"),
    ("90-02-lower", "90-02-upper"),
)
SOURCES = ("AGE-CHECK.md", "age-contacts.csv", "age-curves.csv", "D18-dates.csv", "S11-T3.csv")
FILES = ("ages.csv", "directions.csv", "shifts.csv", "brackets.csv", "mixtures.csv",
         "reported.csv", "resolution.csv", "diagnostic.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Sample:
    key: str
    age: int
    sd: int
    direction: str
    role: str

    def __post_init__(self):
        if self.sd <= 0 or self.direction not in ("younger", "older", ""):
            raise ValueError("Invalid date or directional hypothesis")


def load():
    """Freeze reading, role and sign independently of any calibrated output."""
    if digest(SRC/SOURCES[0]) != PLAN:
        raise ValueError("Changed plan")
    rows = read_csv(SRC/SOURCES[1])
    curve_entries = read_csv(SRC/SOURCES[2])
    d18 = read_csv(SRC/SOURCES[3])
    s11 = read_csv(SRC/SOURCES[4])
    samples = []
    sign = {"below": "younger", "above": "older", "within": "", "": ""}
    for r in d18:
        name = r["dated_sample"]
        direction = sign[r["relation"]]
        role = ("control" if name == "LA-1A" else "contact") if direction else "replay"
        samples.append(Sample(name, int(r["14C_BP"]), int(r["sigma"]), direction, role))
    for r in rows:
        if sign[r["relative"]] != r["direction"]:
            raise ValueError("Check contact order")
        samples.append(Sample(r["key"], int(r["R_yr"]), int(r["sigma_yr"]), r["direction"], r["role"]))
    found = [(r["station"], ("<" if r["direction"] == "younger" else ">")+r["R_yr"], r["sigma_yr"])
             for r in rows if r["role"] == "table"]
    if found != [(r["station"], r["age_14C_BP"], r["sigma_yr"]) for r in s11]:
        raise ValueError("Mismatch with Stern et al. Table 3")
    if (len(d18) != 12 or len(s11) != 5 or len(samples) != 30
            or len(set(s.key for s in samples)) != len(samples)
            or tuple(r["id"] for r in curve_entries) != CURVES):
        raise ValueError("Incomplete sample or calibration ledger")
    lookup = {s.key: s for s in samples}
    for base, cap in PAIRS:
        if (lookup[base].direction, lookup[cap].direction) != ("younger", "older"):
            raise ValueError("Reversed bracket")
    return samples, curve_entries, d18


@dataclass(frozen=True)
class Curve:
    t: np.ndarray
    mean: np.ndarray
    sigma: np.ndarray

    def interpolate(self, t):
        if np.min(t) < self.t[0] or np.max(t) > self.t[-1]:
            raise ValueError("Outside calibration curve")
        return np.interp(t, self.t, self.mean), np.interp(t, self.t, self.sigma)


def curve(path, entry):
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Expected the pinned {entry['id']} curve")
    data = np.loadtxt(path, comments="#", delimiter=",", encoding="latin-1")[::-1]
    t, m, s = data[:, :3].T
    last = int(entry["last_cal_BP"])
    if (data.shape != (5141 if last == 50000 else 9501, 5)
            or t[0] != 0 or t[-1] != last or t[-1] < LIMIT
            or not set(np.diff(t)) <= {1, 5, 10, 20}
            or not np.isfinite(data).all() or np.min(s) <= 0):
        raise ValueError("Inspect changed curve columns or resolution")
    return Curve(t, m, s)


def density(sample, mean, sigma, shift=0):
    """Calendar likelihood with independent Gaussian laboratory and pointwise curve errors."""
    variance = sample.sd**2 + sigma**2
    return np.exp(-.5*(sample.age+shift-mean)**2/variance) / np.sqrt(2*np.pi*variance)


@dataclass(frozen=True)
class Profile:
    t: np.ndarray
    pdf: np.ndarray
    cdf: np.ndarray
    survival: np.ndarray
    normalizer: float

    def allowed(self, direction, events=EVENTS):
        if direction not in ("younger", "older"):
            raise ValueError("No directional contact")
        # The event is younger than its substrate, older than the cap.
        values = self.survival if direction == "younger" else self.cdf
        return np.interp(events, self.t, values)

    def quantiles(self):
        return np.interp((.025, .5, .975), self.cdf, self.t)

    def hpd(self, mass=.954):
        """Highest-density grid cells with endpoint half weights and all threshold ties."""
        order = np.argsort(-self.pdf, kind="stable")
        weights = self.pdf * (self.t[1]-self.t[0])
        weights[[0, -1]] /= 2
        cut = self.pdf[order[np.searchsorted(np.cumsum(weights[order]), mass)]]
        take = self.pdf >= cut
        edges = np.flatnonzero(np.diff(take.astype(int), prepend=0, append=0))
        spans = [(self.t[start], self.t[end-1]) for start, end in edges.reshape(-1, 2)]
        return spans, float(weights[take].sum())


def profile(t, weights):
    if (len(t) != len(weights) or t[0] != 0 or np.min(weights) < 0
            or not np.array_equal(np.diff(t), np.full(len(t)-1, t[1]-t[0])) or t[1] <= 0):
        raise ValueError("Expected a nonnegative density on a uniform calendar grid")
    cells = (weights[1:]+weights[:-1]) * (t[1]/2)
    z = float(cells.sum())
    if not np.isfinite(z) or z <= 0:
        raise ValueError("No finite support for these data")
    cdf = np.minimum(1., np.r_[0., np.cumsum(cells)/z])
    survival = np.minimum(1., np.r_[np.cumsum(cells[::-1])[::-1]/z, 0.])
    if np.max(np.abs(cdf+survival-1.)) > 1e-11:
        raise ArithmeticError("Check quadrature")
    return Profile(t, weights/z, cdf, survival, z)


def grid(c, resolution):
    t = np.arange(0., LIMIT+resolution/2, resolution)
    mu, sigma = c.interpolate(t)

    def evaluate(sample, shift=0):
        return profile(t, density(sample, mu, sigma, shift))

    return evaluate


def quadrature(c, sample, n):
    """Independent piecewise Gauss–Legendre calculation on the original tabulated segments."""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    cuts = np.unique(np.r_[c.t[c.t <= LIMIT], EVENTS])
    half = np.diff(cuts)[:, None] / 2
    t = cuts[:-1, None] + half * (1+nodes)
    # Build slope and intercept on each native segment explicitly.
    i = np.searchsorted(c.t, cuts[:-1], side="right")-1
    f = (t-c.t[i, None]) / (c.t[i+1]-c.t[i])[:, None]
    m = c.mean[i, None] + f * (c.mean[i+1]-c.mean[i])[:, None]
    u = c.sigma[i, None] + f * (c.sigma[i+1]-c.sigma[i])[:, None]
    sd = np.hypot(u, sample.sd)
    w = np.exp(-.5*((m-sample.age)/sd)**2) / (np.sqrt(2*np.pi)*sd)
    area = (half * weights * w).sum(axis=1)
    z = fsum(area)
    if sample.direction != "younger":
        raise ValueError("Independent check is specified for the RTB substrate")
    return z, np.asarray([fsum(area[cuts[:-1] >= e])/z for e in EVENTS])


def blend(observed, contemporary):
    initial = np.exp(-np.asarray(contemporary)/8033.)
    return (exp(-observed/8033.) - initial)/(1-initial)


def rounded(x, digits):
    return round(float(x), digits)


def limits(p):
    q1, med, q2 = p.quantiles()
    return dict(q025=rounded(q1, 2), median=rounded(med, 2), q975=rounded(q2, 2))


def probabilities(p, direction):
    if not direction:
        return {f"at_{e}": "" for e in EVENTS}
    return {f"at_{e}": rounded(v, 9) for e, v in zip(EVENTS, p.allowed(direction), strict=True)}


def comparison(p, spans, row):
    marked = row["cal_median"] == "Modern"
    outputs = dict(key=row["dated_sample"], lab=row["lab"], printed_low=row["cal_2sigma_low"],
                   printed_high=row["cal_2sigma_high"], printed_median=row["cal_median"],
                   hpd_first=int(spans[0][0]), hpd_last=int(spans[-1][1]),
                   median=limits(p)["median"])
    for field, source in (("hpd_first", "printed_low"), ("hpd_last", "printed_high"),
                          ("median", "printed_median")):
        outputs[f"delta_{field}"] = "" if marked else rounded(outputs[field] - int(outputs[source]), 2)
    return outputs


def mixtures(s, c):
    mu, _ = c.interpolate(EVENTS)
    f = blend(s.age, mu)
    return [dict(key=s.key, calendar_bp=e, curve_mean_14C_yr=rounded(m, 3),
                 modern_fraction=rounded(v, 8), feasible=int(0 <= v <= 1))
            for e, m, v in zip(EVENTS, mu, f, strict=True)]


def summary(name, s, p):
    spans, prob = p.hpd()
    row = dict(curve=name, key=s.key, role=s.role, R=s.age, sigma=s.sd,
               **limits(p), hpd954=" | ".join(f"{a:.0f}-{b:.0f}" for a, b in spans),
               hpd_mass=rounded(prob, 7), mass_first25=rounded(p.cdf[25], 9),
               mass_first100=rounded(p.cdf[100], 9),
               mass_last100=rounded(p.survival[-101], 9),
               relative_pdf_at_zero=rounded(p.pdf[0]/p.pdf.max(), 9))
    return row, spans


def resolution(name, s, p, fine):
    result = dict(curve=name, key=s.key,
                  max_cdf=rounded(np.max(np.abs(p.cdf-fine.cdf[::4])), 11),
                  max_quantile_yr=rounded(np.max(np.abs(p.quantiles()-fine.quantiles())), 7),
                  max_ordering="", relative_integral=rounded(abs(p.normalizer/fine.normalizer-1), 11))
    if s.direction:
        error = abs(p.allowed(s.direction)-fine.allowed(s.direction))
        result["max_ordering"] = rounded(error.max(), 11)
    return result


def bracket(name, profiles):
    rows = []
    for base, cap in PAIRS:
        # Both P(t_cap ≤ E) and P(t_base ≥ E) must each reach 0.025.
        left, right = profiles[cap].quantiles()[0], profiles[base].quantiles()[2]
        rows.append(dict(curve=name, below=base, above=cap, first_cal_BP=rounded(left, 2),
                         last_cal_BP=rounded(right, 2), nonempty=int(left <= right),
                         candidates=" ".join(str(e) for e in EVENTS if left <= e <= right)))
    return rows


def arithmetic(samples):
    """Diagnostic interpretation of quoted values, not a joint chronological estimate."""
    x = np.array([s.age for s in samples if s.role == "table"])
    n, m, sd = 18, 12685, 260
    count = n + len(x)
    mean = (n*m + x.sum())/count
    spread = (n-1)*sd**2 + n*(m-mean)**2 + ((x-mean)**2).sum()
    return dict(old_count=n, old_quoted_mean=m, old_quoted_spread=sd,
                added_limits=int(len(x)), new_arithmetic=rounded(mean, 4),
                if_spread_was_sample_sd=rounded(sqrt(spread/(count-1)), 4))


def independent(c, sample, yearly, fine):
    a, w1 = quadrature(c, sample, 12)
    b, w2 = quadrature(c, sample, 24)
    if max(abs(w1-w2).max(), abs(a/b-1.0)) > 1.e-11:
        raise ArithmeticError("Quadrature check failed")
    errors = dict(sample=sample.key, curve="SHCal20", nodes_per_native_interval=[12, 24],
                  integral=rounded(b, 12), annual_relative_error=rounded(abs(yearly.normalizer/b-1), 12),
                  quarterly_relative_error=rounded(abs(fine.normalizer/b-1), 12),
                  max_annual_order_error=rounded(max(abs(w2-yearly.allowed(sample.direction))), 12),
                  max_quarterly_order_error=rounded(max(abs(w2-fine.allowed(sample.direction))), 12))
    errors["at_24_nodes"] = {str(e): rounded(w, 12) for e, w in zip(EVENTS, w2, strict=True)}
    return errors


def compute(directory):
    samples, curves, reported = load()
    ages, directions, shifts, brackets, mix, printed, checks = [], [], [], [], [], [], []
    meta = dict(arithmetic=arithmetic(samples), event_cal_BP=list(EVENTS), years_per_grid_step=[1, .25])
    lookup = {r["dated_sample"]: r for r in reported}
    for rec in curves:
        name = rec["id"]
        c = curve(directory/rec["filename"], rec)
        annual, fine = grid(c, 1.), grid(c, .25)
        profiles = {}
        for s in samples:
            p, f = annual(s), fine(s)
            profiles[s.key] = p
            row, spans = summary(name, s, p)
            ages.append(row)
            checks.append(resolution(name, s, p, f))
            if s.direction:
                directions.append(dict(curve=name, key=s.key, role=s.role, event=s.direction,
                                       **probabilities(p, s.direction)))
            if name == "IntCal13" and s.key in lookup:
                printed.append(comparison(p, spans, lookup[s.key]))
            if name == "SHCal20":
                if s.key == "RTB-2A":
                    meta["independent"] = independent(c, s, p, f)
                if s.key in ("RTB-2A", "QL-4293", "QL-4294", "QL-4294-alt"):
                    mix.extend(mixtures(s, c))
                for offset in SHIFTS:
                    q = annual(s, offset)
                    shifts.append(dict(key=s.key, role=s.role, shift_14C_yr=offset, event=s.direction,
                                       **limits(q), **probabilities(q, s.direction)))
        brackets.extend(bracket(name, profiles))
    meta["samples"] = len(samples)
    meta["checks"] = {k: max((r[k], r["curve"], r["key"]) for r in checks if r[k] != "")
                      for k in ("max_cdf", "max_quantile_yr", "max_ordering", "relative_integral")}
    return {**{fname: csv_bytes(list(rows[0]), rows)
               for fname, rows in zip(FILES[:-1], (ages, directions, shifts, brackets, mix, printed, checks),
                                      strict=True)}, FILES[-1]: json_bytes(meta)}


def manifest():
    files = [SRC/k for k in SOURCES] + [OUT/k for k in FILES]
    return "".join(f"{digest(path)}  {path.relative_to(ROOT)}\n" for path in files).encode()


def verify():
    samples, curves, reported = load()
    if manifest() != (OUT/"SHA256SUMS").read_bytes():
        raise ValueError("Plan, source ledger, calibration or results changed")
    sizes = {"ages.csv": len(samples)*len(curves), "reported.csv": len(reported),
             "directions.csv": len(curves)*sum(bool(s.direction) for s in samples),
             "brackets.csv": len(curves)*len(PAIRS), "shifts.csv": len(samples)*len(SHIFTS),
             "mixtures.csv": 4*len(EVENTS), "resolution.csv": len(samples)*len(curves)}
    for name, expected in sizes.items():
        if len(read_csv(OUT/name)) != expected:
            raise ValueError(f"Missing {name} rows")
    meta = json.loads((OUT/"diagnostic.json").read_text())
    if meta["arithmetic"] != arithmetic(samples) or meta["event_cal_BP"] != list(EVENTS):
        raise ValueError("Arithmetic check failed")
    return meta


def run(*, directory=None, write=False):
    if directory is not None:
        outputs = compute(directory)
        if write:
            OUT.mkdir(exist_ok=True, parents=True)
            for file, content in outputs.items():
                (OUT/file).write_bytes(content)
            (OUT/"SHA256SUMS").write_bytes(manifest())
        else:
            for file, content in outputs.items():
                if (OUT/file).read_bytes() != content:
                    raise ValueError(f"Inspect changed {file}")
    elif write:
        raise ValueError("Rebuilding requires the four calibration curves")
    return verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Directory with all four named .14c files")
    parser.add_argument("--write", action="store_true")
    params = parser.parse_args()
    result = run(**vars(params))
    print("Recomputed" if params.directory else "Verified digests for", result["samples"], "age readings")
