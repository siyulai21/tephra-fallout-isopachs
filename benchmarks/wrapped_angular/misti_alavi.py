"""Previously unused Sacarosa logs against a fixed western fit.

The historical engine and this comparison code need not be
installed globally. See the study README for a clean replay. Neither source
record enters the training data.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "comparisons/wrapped-angular-covariance/misti-sacarosa/alavi"
FITTING = ROOT / "data/inputs/misti-sacarosa-fitting.csv"
LOGS = ROOT / "data/audits/misti-sacarosa/alavi/positions.csv"
INPUT = "a50b8bd952b7774775b61e0b9f78a5254af70d4d2fd376f7ca96937504aaf286"
LOG = "055fb4b0f369aee896b4520eabddd49eae6c2589d750c7619f9762d2a39af9c9"
ENGINE = "e2399f0abcd2bcd45245d4300982388064181bbe76b684daf71116da03cc3916"
PACKET = "fb3b19e2dc4145e6f8f1122fe35665019d7520b0297fc688289046f059400628"
DESIGN = "423f4acb31a8954769ba0ded530838162a65a91e1f87bd19f76ea3280eec7193"
Q = (0.025, 0.25, 0.5, 0.75, 0.975)
COLUMNS = ("p025_cm", "p25_cm", "median_cm", "p75_cm", "p975_cm")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    b = path.read_bytes()
    require(sha256(b).hexdigest() == expected, f"Wrong edition of {path.name}")
    return b


def records():
    checked(STUDY / "PLAN.md", DESIGN)
    checked(FITTING, INPUT)
    logs = list(csv.DictReader(StringIO(checked(LOGS, LOG).decode())))
    pairs = [
        (i, j)
        for i, a in enumerate(logs)
        for j, b in enumerate(logs)
        if a["key"] == "E-B" and b["key"] == "A-B" and a["datum"] == b["datum"]
    ]
    require(len(logs) == 6 and len(pairs) == 4, "Expected six alternatives and four compatible pairs")
    return logs, pairs


def bivariate(x, y, rho, n):
    """Lower joint Gaussian tail by integration from independence.

    Write correlation as sin(theta) to remove the endpoint factor
    sqrt(1-rho**2). Keep both signs of theta and no random integration.
    """
    x, y, rho = np.broadcast_arrays(*(np.asarray(z, float) for z in (x, y, rho)))
    require(np.isfinite([x, y, rho]).all() and (np.abs(rho) < 1).all(), "Invalid Gaussian arguments")
    grid, w = np.polynomial.legendre.leggauss(n)
    half = np.arcsin(rho) * 0.5
    correction = np.zeros_like(half)
    for z, weight in zip(grid, w):
        angle = (1 + z) * half
        v = (y - np.sin(angle) * x) / np.cos(angle)
        correction += weight * np.exp(-0.5 * (x * x + v * v))
    return ndtr(x) * ndtr(y) + correction * half / (2 * np.pi)


def paired(weights, x, y, rho):
    a, b = float(weights @ ndtr(x)), float(weights @ ndtr(y))
    p = float(weights @ bivariate(x, y, rho, 48))
    p2 = float(weights @ bivariate(x, y, rho, 24))
    both = float(weights @ bivariate(-x, -y, rho, 48))
    both2 = float(weights @ bivariate(-x, -y, rho, 24))
    discrepancy = max(abs(p - p2), abs(both - both2))
    require(discrepancy <= 1e-8, "Refine bivariate quadrature before interpretation")
    require(abs(both - (1 - a - b + p)) <= 1e-10, "Upper and lower tails disagree")
    for value, u, v in ((p, a, b), (both, 1 - a, 1 - b)):
        require(max(0, u + v - 1) - 1e-11 <= value <= min(u, v) + 1e-11, "Outside Frechet limits")
    return dict(
        both_le=p,
        independent_le=a * b,
        both_gt=both,
        independent_gt=(1 - a) * (1 - b),
        difference_24_48=discrepancy,
    )


def mat(a, b, length, axis):
    """Independent Matérn 3/2 matrix on the model's embedded authalic sphere."""

    def xyz(q):
        q = q * np.array([1 / axis, axis])
        r = 6371.007180918
        z = -np.sum(q * q, axis=1) / (2 * r)
        return np.column_stack([q * np.sqrt(1 + z[:, None] / (2 * r)), z])

    d = np.linalg.norm(xyz(a)[:, None, :] - xyz(b)[None, :, :], axis=2) * np.sqrt(3.0) / length
    return (1 + d) * np.exp(-d)


def condition(prior_train, cross, prior_test, innovation):
    """All label means for a shared covariance, using a dense solve."""
    gain = np.linalg.solve(prior_train, cross.T).T
    r = prior_test - gain @ cross.T
    return innovation @ gain.T, 0.5 * (r + r.T)


def component_moments(post, xy, noisy):
    from src.empirical_isopach.models.wrapped_angular.geometry import basis, transported_mean

    x = post.data.xy
    n = len(xy)
    C = np.empty((len(post.weights), n, n))
    M = np.empty((len(post.weights), n))
    seen = np.zeros(len(post.weights), dtype=int)
    for gid, (idx, labels, *_) in post.geometry.items():
        g = post.groups[gid]
        b = basis(xy, post.axis, g.scale, g.amplitude, g.power, post.covariance, post.continuation)
        noise = g.noise**2
        local = g.fraction * noise
        diag = noise - local
        # Reconstruct the training matrix without using its cached factor.
        K = g.basis @ g.basis.T + local * mat(x, x, g.length, post.axis)
        K += np.diag(diag + post.data.log_sd**2 + 1.0e-9)
        cross = b @ g.basis.T
        test = b @ b.T
        if noisy:
            cross += local * mat(xy, x, g.length, post.axis)
            test += local * mat(xy, xy, g.length, post.axis) + diag * np.eye(n)
        change, cov = condition(K, cross, test, post.data.log_value[None, :] - g.mean[labels])
        M[idx] = transported_mean(xy, post.axis, g.scale, post.continuation)[labels] + change
        C[idx] = cov
        seen[idx] += 1
    require((seen == 1).all() and np.isfinite(M).all() and np.isfinite(C).all(), "Incomplete reconstruction")
    return M, C


def evaluate(post, xy, logs, pairs, law, archive=None):
    noisy = law == "bed"
    require(law in ("field", "bed"), "Unknown target")
    weights = np.asarray(post.weights)
    require(
        np.isfinite(weights).all() and min(weights) > 0 and abs(weights.sum() - 1) < 1.0e-10, "Bad weights"
    )
    v = post.distribution(xy, noise=noisy)
    m, c = component_moments(post, xy, noisy)
    diag = np.diagonal(c, axis1=1, axis2=2)
    require((diag > 0).all(), "Nonpositive variance")
    err_m = float(np.max(abs(m - v.means)))
    err_v = float(np.max(abs(diag - v.variances)))
    require(max(err_m, err_v) < 1e-7, "Marginal moments inconsistent with the API")
    sig = np.sqrt(diag)
    q = v.quantiles(Q)
    require(np.isfinite(q).all() and (np.diff(q, axis=0) > 0).all(), "Invalid quantile order")
    inverse = float(max(np.max(abs(weights @ ndtr((z - m) / sig) - p)) for z, p in zip(q, Q)))
    require(inverse < 1.0e-6, "CDF residual")
    qt = np.exp(q)
    archived = None
    if archive is not None and not noisy:
        old = archive.quantiles(xy, Q)
        archived = float(np.max(abs(np.expm1(q - old))))
        require(archived < 2e-5, "Changed latent quantile in the original archive")
    y = np.array([float(r["cm"]) for r in logs])
    z = (np.log(y) - m) / sig
    p = weights @ ndtr(z)
    exceed = weights @ ndtr(-z)
    require(np.max(abs(p - v.cdf(np.log(y)))) < 1e-7 and np.max(abs(p + exceed - 1)) < 1e-10, "CDF mismatch")
    marginals = []
    joints = []
    for i, row in enumerate(logs):
        marginals.append(
            dict(
                key=row["key"],
                datum=row["datum"],
                source=row["mentions"],
                law=law,
                cm=row["cm"],
                **dict(zip(COLUMNS, map(float, qt[:, i]))),
                cdf=float(p[i]),
                exceedance=float(exceed[i]),
                in50=int(qt[1, i] <= y[i] <= qt[3, i]),
                in95=int(qt[0, i] <= y[i] <= qt[4, i]),
            )
        )
    for i, j in pairs:
        rho = c[:, i, j] / (sig[:, i] * sig[:, j])
        joint = paired(weights, z[:, i], z[:, j], rho)
        joints.append(
            dict(
                datum=logs[i]["datum"],
                E_source=logs[i]["mentions"],
                law=law,
                min_rho=float(rho.min()),
                max_rho=float(rho.max()),
                **joint,
            )
        )
    return (
        marginals,
        joints,
        dict(
            law=law,
            components=len(weights),
            max_mean_error=err_m,
            max_variance_error=err_v,
            max_cdf_error=inverse,
            relative_archive_error=archived,
        ),
    )


def compute(packet=None):
    from src.Laea import make_laea_transform
    from src.empirical_isopach.core.observations import read_observations
    from src.empirical_isopach.models.wrapped_angular.fitting import fit
    from src.empirical_isopach.models.wrapped_angular.packet import read
    from src.empirical_isopach.models.wrapped_angular.report import engine_sha256, numerical_checks

    logs, pairs = records()
    require(engine_sha256() == ENGINE, "Restore the registered Misti engine")
    data, meta = read_observations(FITTING)
    require(
        meta["input_sha256"] == INPUT
        and len(data.xy) == 40
        and data.reported_minimum.sum() == 12
        and not data.censored.any()
        and not data.lower_censored.any(),
        "Different western reports",
    )
    vent = meta["vent_lonlat"]
    require(np.array_equal(vent, [-71.4056, -16.2991]), "Different vent location")
    archive = None
    if packet is not None:
        checked(packet, PACKET)
        archive = read(packet, meta)
    project, *_ = make_laea_transform(*vent)
    xy = np.array([project.transform(float(log["lon"]), float(log["lat"])) for log in logs])
    deposit, post, _, diag = fit(data.canonical(), vent[1])
    require(numerical_checks(diag)["passed"] and len(post.weights) == 64359, "Unexpected regional fit")
    require(not deposit.local(xy).any(), "Local source at a target")
    output = {"marginals.csv": [], "pairs.csv": [], "controls.csv": []}
    for law in ("field", "bed"):
        marginal, joint, control = evaluate(post, xy, logs, pairs, law, archive)
        output["marginals.csv"].extend(marginal)
        output["pairs.csv"].extend(joint)
        output["controls.csv"].append(control)
    return output


def encode(rows):
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (format(v, ".14g") if isinstance(v, float) else v) for k, v in row.items()})
    return out.getvalue().encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--packet", type=Path, help="Also check the exact original posterior archive")
    p.add_argument("--write-new", type=Path, help="Write a new comparison into an absent folder")
    args = p.parse_args()
    if args.write_new:
        require(not args.write_new.exists(), "Use a new directory")
    outputs = compute(args.packet)
    if args.write_new:
        args.write_new.mkdir()
    for file, rows in outputs.items():
        contents = encode(rows)
        if args.write_new:
            with (args.write_new / file).open("xb") as stream:
                stream.write(contents)
        else:
            published = (STUDY / file).read_bytes()
            if file == "controls.csv" and not args.packet:
                archive = list(csv.DictReader(StringIO(published.decode())))
                for row in archive:
                    row["relative_archive_error"] = ""
                published = encode(archive)
            require(published == contents, "Different " + file + "; inspect a fresh comparison.")
        print(file, len(rows), sha256(contents).hexdigest())
    print("Original archive checked" if args.packet else "No archived posterior read")


if __name__ == "__main__":
    main()
