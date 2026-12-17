"""Synthetic development study. No accepted observation or fit is an input."""
import csv
from dataclasses import replace

import numpy as np
import pytest

from benchmarks import phase_wind_maps as maps
from benchmarks import phase_wind_study as study
from benchmarks import phase_winds as w


def test_same_reports_and_different_phase_volumes():
    # Every measurement is unchanged under a redistribution outside 11 km.
    r = np.tile(w.RADII, 8)
    theta = np.repeat(np.arange(8)*45, 4)
    t, s = w.truth("turned", r, theta)
    a, b = t*s, t*(1-s)
    moved = .4*np.clip((r-11)/15, 0, 1)*b
    np.testing.assert_allclose((a+moved)+(b-moved), t, rtol=1e-14)
    assert np.all(moved[r <= 11] == 0.)
    np.testing.assert_allclose((b-moved)[r >= 26], .6*b[r >= 26])
    np.testing.assert_allclose(maps.transferred_volume(), [.180097292454, .311985762087], atol=1e-10, rtol=0)
    assert w.truth_volume("turned") == w.truth_volume("recombined")
    assert np.array_equal(w.truth("recombined", r, theta)[0], t)


def test_training_and_holdout_disjoint_even_with_bad_names_and_times():
    data = w.survey("turned", 0, 1)
    other = w.survey("swapped", 0, 1)
    for p, q in zip(data, other, strict=True):
        assert p.log_cm == q.log_cm
        assert (p.label != q.label) == (p.radius <= 11 and p.sector in (2, 3))
    early = w.survey("early", 0, 1)
    assert all(q.log_cm < p.log_cm if p.label == "T" else p == q
               for p, q in zip(data, early, strict=True))
    for f in range(4):
        r, theta = w.targets(f)
        held = {2*f, 2*f+1}
        assert len(set(zip(r, theta))) == 24 and set(np.rint(theta/45)) == held
        observed = w.training(data, f)
        assert len(observed) == 15 and sum(p.label == "T" for p in observed) == 3
        assert all(p.sector not in held for p in observed)
        altered = [replace(p, log_cm=100, label="B") if p.sector in held else p for p in data]
        assert w.training(altered, f) == observed


@pytest.mark.parametrize("long", [.5, .2])
def test_matched_priors_and_one_global_assignment(long):
    p, q = w.prior(long)
    jj = np.stack((w.PAIR, w.PAIR+len(w.U)), axis=1)
    joint_q = np.bincount(jj.ravel(), weights=p.repeat(2)/2)
    np.testing.assert_allclose(joint_q, q)
    data = w.training(w.survey("oblique", 1, 2), 1)
    post = w.predict(data, long)
    swapped = w.predict([replace(z, label={"A": "B", "B": "A", "T": "T"}[z.label])
                         for z in data], long)
    for key, pred in post.items():
        assert pred.total.sum() == pytest.approx(1)
        np.testing.assert_allclose(swapped[key].total, pred.total, atol=1e-12)
        if pred.share is not None:
            assert pred.share.sum() == pytest.approx(1)
            np.testing.assert_allclose(swapped[key].share, np.roll(pred.share, len(w.U)), atol=1e-12)

    # Reconstruct the named readings from physical lobes directly.
    logmass = np.log(p[:, None]/2) + np.zeros((1, 2))
    for z in data:
        g = w.lobe(z.radius, 45*z.sector, w.SCALE, w.BEARING)
        a, b = .65*w.H*g[w.U[w.PAIR]], .35*w.H*g[w.V[w.PAIR]]
        if z.label == "T":
            predictions = (a+b)[:, None]
        else:
            predictions = np.column_stack((a, b) if z.label == "A" else (b, a))
        logmass -= .5*((np.log(predictions)-z.log_cm)/w.SD)**2
    np.testing.assert_allclose(w.normalized(logmass).sum(axis=1), post["joint"].total, atol=1e-12)
    direct = w.predict([z for z in data if z.label == "T"], long)
    for pred in direct.values():
        np.testing.assert_allclose(pred.total, post["distal"].total)
    np.testing.assert_allclose(direct["free"].share, q)
    assert not np.allclose(direct["joint"].share, q)
    # Paired log ratios alone give a likelihood on the share only. Re-expand
    # the product prior without using the no-components shortcut in predict.
    _, s = w.library([5], [90])
    ratios = np.log(s[:, 0]/(1-s[:, 0]))
    likelihood = np.exp(-.25*((ratios-.4)/w.SD)**2)
    base = direct["distal"].total
    weighted = base[:, None]*q*likelihood
    np.testing.assert_allclose(weighted.sum(axis=1)/weighted.sum(), base, atol=1e-14)
    coupled = base*likelihood[jj].mean(axis=1)
    assert not np.allclose(coupled/coupled.sum(), base)


def test_exploratory_parity_reveals_relative_names():
    # Only the assignment pattern is available. Either global choice of
    # which phase goes first gives the same total under the symmetric prior.
    clean, wrong = (w.training(w.survey(world, 1, 2), 3) for world in ("turned", "swapped"))
    parity = [replace(v, label="AB"[v.sector % 2]) if v.radius <= 11 else v for v in wrong]
    known, mislabeled, inferred = [w.predict(d, .2) for d in (clean, wrong, parity)]
    np.testing.assert_allclose(known["joint"].total, inferred["joint"].total, atol=1e-12)
    np.testing.assert_allclose(known["anonymous"].total, mislabeled["anonymous"].total, atol=1e-12)
    assert not np.allclose(mislabeled["joint"].total, inferred["joint"].total)


def test_scores_compare_to_pairwise_crps_and_separate_replication():
    values = np.array([[3., -2.], [2., 4.], [2., 0.], [8., 4.]])
    weights = np.array([.05, .5, .15, .3])
    observed = np.array([2., 1.])
    ref = (weights @ abs(values-observed) -
           .5*weights @ (weights @ abs(values[None, :, :]-values[:, None, :])))
    np.testing.assert_allclose(w.distribution(values, weights, observed)[0], ref, atol=1e-14)
    r, theta = w.targets(1)
    posts = w.fit("turned", 0, 1, 2, .5)
    # Independent CDF integral and direct enumeration, recorded before comparison.
    for method, crps, mean, vcrps in (
        ("joint", .0009736116711613, .8452869432301, 2.62336908791e-10),
        ("free", .0007098210611035, .8442404475516, 6.80529824315e-6),
        ("anonymous", .1105657479971, .8453163193683, 4.247321281269e-9),
    ):
        row = w.score(posts[method], r, theta, *w.truth("turned", r, theta), w.truth_volume("turned"))
        np.testing.assert_allclose([row["crps"], row["mean_km3"], row["volume_crps"]],
                                   [crps, mean, vcrps], atol=1e-10, rtol=0)


def test_ellipse_and_lower_median_tie():
    # 1 cm x 1 km^2 in km^3, untilted isotropic integral.
    assert w.unit_volume(1, 0)/(2*np.pi) == pytest.approx(1e-5)
    radii = maps.contours([(np.array([80., 80.])[:, None, None], 6.,
                           np.array([0., 180.])[:, None, None], .65)], 96)
    ellipse = np.pi*(6*np.log(80/np.array(w.LEVELS)))**2/(1-.65**2)**1.5
    np.testing.assert_allclose(maps.area(radii)[0], ellipse, rtol=1e-9)
    tie = maps.map_median(radii[:, 0, :], np.array([.5, .5]))
    np.testing.assert_allclose(tie, radii[:, 0].min(axis=0))
    assert tie[0] == pytest.approx(15.934642)
    assert maps.map_median(radii[:, 0, :], np.array([.5+1e-9, .5-1e-9]))[0] > 75
    fields = np.array([[10., 14.], [8., 20.], [9., 24.]])
    weights = np.array([.5-2e-11, .5-2e-11, 4e-11])
    np.testing.assert_array_equal(maps.map_median(fields, weights), [9., 20.])


def test_complete_saved_roster_and_decisions():
    with (w.HERE/"scores.csv").open(encoding="utf-8", newline="") as stream:
        rows = [{k: v if k in ("world", "method") or v == "" else float(v)
                 for k, v in item.items()} for item in csv.DictReader(stream)]
    study.identities(rows)
    assert len(rows) == 3072
    assert all(max(v["last_dv"], v["last_diou"]) <= .005 and not v["unstable"] for v in rows)
    with pytest.raises(ValueError, match="Incomplete"):
        study.identities(rows[1:])
    summary = list(study.summaries(rows))
    study.save_or_check("means.csv", summary, None)
    pairs = list(study.comparisons(rows, summary))
    study.save_or_check("comparisons.csv", pairs, None)
    verdicts = {(v["world"], v["versus"]): v["both_pass"] for v in pairs}
    assert verdicts["turned", "free"] and not verdicts["turned", "anonymous"]
    assert verdicts["opposed", "free"] and not verdicts["broad", "free"]
    assert all(r["gain"] < 0 for r in pairs if r["world"] == "swapped")
