"""Post-design checks of integration and geographic separation for Pollena."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import StringIO

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.special import expit, log_expit, logsumexp, ndtri

from benchmarks.pollena_fields import Conditional, Draws, combine, net, processes, score
from benchmarks.pollena_study import OUT, FOLDS, observations, survey, xy


def gaussian(mean, covariance):
    values, vectors = eigh(covariance)
    if values.min() <= 0.:
        raise ArithmeticError("Expected positive covariance")
    # Fix the arbitrary eigenvector signs before generating the two nets.
    largest = np.argmax(abs(vectors), axis=0)
    vectors *= np.sign(vectors[largest, np.arange(len(values))])
    return mean, (vectors*np.sqrt(values))[:, ::-1]


def alternative(x, law, sign, y, unit, power):
    """Half prior, half linear Gaussian conditional. No fit to a local mode."""
    n = len(y)
    (mu, k), (m, v) = processes(x, sign)
    u, z = Conditional((mu, k), n), Conditional((m, v), n)
    w = expit(m)
    # At Z = m both observation models have the same value and slope.
    a = np.where(unit == 1, log_expit(m[:n]), np.where(unit == -1, log_expit(-m[:n]), 0.))
    slope = np.where(unit == 1, 1.-w[:n], np.where(unit == -1, -w[:n], 0.))
    cross = v[:n, :n]*slope
    gain = np.linalg.solve(k[:n, :n] + slope[:, None]*cross, cross.T).T
    linear = (m[:n] + gain@(y-mu[:n]-a), v[:n, :n] - gain@cross.T)
    seed = 4721 + 2*(power-14)
    sample = []
    for i, g in enumerate(((m[:n], v[:n, :n]), linear)):
        centre, transform = gaussian(*g)
        normals = ndtri(net(seed+i, power, n+2))
        sample.append((centre + normals[:, :-2] @ transform.T, normals[:, -2:]))
    ratios = np.vstack([s[0] for s in sample])
    noise = np.vstack([s[1] for s in sample])
    rz = z.residual(ratios)
    if law == "fractions":
        shift = np.where(unit == 1, log_expit(ratios), np.where(unit == -1, log_expit(-ratios), 0.))
    elif law == "joint":
        # Log ash relative to U plus the log of the selected multiple of ash.
        shift = log_expit(-m[:n]) - w[:n]*(ratios-m[:n])
        shift += np.where(unit == 1, ratios, np.where(unit == -1, 0., np.logaddexp(0., ratios)))
    else:
        raise ValueError(law)
    ru = u.residual(y-shift)
    q = Conditional(linear, n)
    lp = z.constant - .5*(rz**2).sum(axis=1)
    lq = q.constant - .5*(q.residual(ratios)**2).sum(axis=1)
    log_weight = u.constant - .5*(ru**2).sum(axis=1) + lp - np.logaddexp(lp, lq) + np.log(2.)
    normalizer = logsumexp(log_weight)
    total, ratio = u.draw(ru, noise[:, 0]), z.draw(rz, noise[:, 1])
    if law == "joint":
        total += np.logaddexp(0., ratio) - np.logaddexp(0., m[n:]) - w[n:]*(ratio-m[n:])
    return Draws(total, ratio, np.exp(log_weight-normalizer), normalizer-np.log(len(ratios)))


def extra(block, sites):
    """Return all paired sites lost through inclusion of an adjacent training block."""
    test = sites[(sites.block == block) & sites.paired]
    train = sites[(sites.block != block) & sites.paired]
    near = train[cdist(xy(test), xy(train)).min(axis=0) <= 2.]
    return train[train.block.isin(near.block)]


def challenge(args):
    sites, block, wider = args
    target = sites[(sites.block == block) & sites.paired]
    train = sites[(sites.block != block) & sites.paired]
    dropped = extra(block, sites) if wider else train.iloc[:0]
    train = train.drop(dropped.index)
    total = np.log(target.total_cm.to_numpy(float))
    ratio = np.log(target.main_cm.to_numpy(float)/target.ash_cm.to_numpy(float))
    records = []
    for panel in ("omit", "main", "ash"):
        if panel == "omit":
            known = train[~train.near]
            y = np.log(known.total_cm.to_numpy(float))
            unit = np.zeros(len(y), int)
        else:
            known = train
            y, unit, _ = observations(known, panel)
        x = np.vstack([xy(known), xy(target)])
        for model in ("joint", "fractions"):
            for power in (14, 15):
                ash, main = [alternative(x, model, sign, y, unit, power) for sign in (-1, 1)]
                mixture, prob = combine(ash, main)
                trials = [("mixture", mixture, prob)]
                if model == "joint" and panel == "main" and not wider:
                    trials.append(("ash", ash, 1.))
                for assignment, draws, probability in trials:
                    for label, values, actual in (("total", draws.total, total), ("ratio", draws.ratio, ratio)):
                        for i, source in enumerate(target.source_id):
                            crps = score(values[:, i], draws.weight, actual[i])["crps"]
                            records.append(dict(block=block, source_id=source, wider=wider, panel=panel,
                                                model=model, assignment=assignment, target=label, power=power,
                                                efficiency=draws.efficiency, prob_ash=probability,
                                                crps=crps, train=len(known)))
    return pd.DataFrame(records)


def evaluate(jobs):
    sites, _, _ = survey()
    inputs = [(sites, b, wider) for b in FOLDS for wider in (False, True)
              if not wider or not extra(b, sites).empty]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = pd.concat(pool.map(challenge, inputs), ignore_index=True)
    keys = ["block", "source_id", "wider", "panel", "model", "assignment", "target", "train"]
    coarse, fine = (rows[rows.power == p].set_index(keys) for p in (14, 15))
    if (not fine.index.equals(coarse.index) or not fine.index.is_unique
            or not np.isfinite(rows[["crps", "prob_ash", "efficiency"]]).all().all()):
        raise ValueError("Incomplete secondary checks")
    frame = fine.drop(columns="power").assign(coarse_crps=coarse.crps, coarse_eff=coarse.efficiency)
    return frame.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    rows = evaluate(args.jobs)
    if len(rows) != 37*14 + 30*12:
        raise ValueError(f"Review target roster ({len(rows)} scores)")
    output = OUT / "challenge.csv"
    text = rows.to_csv(index=False, float_format="%.8f", lineterminator="\n")
    if args.write:
        output.write_text(text, encoding="utf-8")
    else:
        pd.testing.assert_frame_equal(pd.read_csv(output), pd.read_csv(StringIO(text)),
                                      atol=2e-7, rtol=0.)
    print(f"{len(rows)} matched scores")


if __name__ == "__main__":
    main()
