"""Run or verify comparisons/phase-fields/distal, including the labelled follow-up."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .distal_scores import crossed, trials
from .distal_survey import DESIGNS, FOLLOWUP, POLICIES, WORLDS

HERE = Path(__file__).resolve().parents[1] / "comparisons/phase-fields/distal"
INDEX = ["design", "world", "rotation", "repeat", "policy"]
PHASES = tuple(p for p in POLICIES if POLICIES[p][0] == "phase")
POINTS = ["logT_width", "logT_cover", "share", "share_bias", "share_width", "share_cover",
          "logV", "logV_bias", "logV_width", "logV_cover"]
MAPS = ["km2_1cm", "coarse_1cm", "km2_10cm", "coarse_10cm"]


def check(data, cross):
    expected = list(product(DESIGNS, WORLDS, range(4), range(6), POLICIES))
    expected += list(product(("fixed", "either"), FOLLOWUP, range(4), range(6, 12), POLICIES))
    if sorted(data.index) != sorted(expected):
        raise ValueError("Missing, unknown or duplicated policy trial")
    design = data.index.get_level_values("design")
    policy = data.index.get_level_values("policy")
    for key in ["below", "risk", "logT", "logT_bias", *POINTS, *MAPS]:
        present = np.ones(len(data), dtype=bool)
        if key == "below":
            present = policy != "none"
        if key in POINTS:
            present = design.isin(["main", "fixed", "either"])
        if key in MAPS:
            present = design == "main"
        v = data[key]
        if not np.array_equal(v.notna(), present) or not np.isfinite(v[present]).all():
            raise ValueError(f"Invalid values or omissions in {key}")
        if key.endswith("_bias"):
            continue
        if (v < 0).any() or ((key.endswith("_cover") or key == "below") and (v > 1+1e-10).any()):
            raise ValueError(f"Out of range {key}")
    names = ("tail", "transfer")
    if sorted(cross.index) != sorted(product(names, names, range(4), range(6))):
        raise ValueError("Incomplete attribution diagnostic")
    if not np.isfinite(cross.values).all():
        raise ValueError("Nonfinite attribution diagnostic")
    for (train, source, rot, rep), row in cross.iterrows():
        for key in row.index:
            if key != "phase0" or train == source:
                same = data.at[("main", train, rot, rep, key), "logT"]
                if abs(row[key] - same) > 1e-10:
                    raise ValueError("Changing a label affected a control")


def choose(group):
    """Select a policy from prospective risks alone, before seeing a new reading."""
    total = group.xs("total", level="policy")
    for policy in POLICIES:
        frame = group.xs(policy, level="policy")
        yield policy, frame, len(frame) if policy in PHASES else 0
        if policy in PHASES:
            prefer = frame.risk < total.risk
            yield "choose_" + policy, frame.where(prefer, total, axis=0), int(prefer.sum())


def summarize(data):
    for (design, world), group in data.groupby(level=["design", "world"]):
        for policy, frame, count in choose(group):
            yield dict(design=design, world=world, policy=policy, phase_visits=count,
                       **frame.mean().to_dict())


def resolution(summary):
    rows = summary[summary.design == "main"]
    baseline = rows[rows.policy == "none"].set_index("world")
    worst = 0.
    for cm in (1, 10):
        key = f"km2_{cm}cm"
        scale = rows.world.map(baseline[key])
        error = (rows[key] - rows[f"coarse_{cm}cm"]).abs() / scale
        worst = max(worst, error.max())
    if worst > .01:
        raise ValueError(f"Angular resolution needs review at {worst:.3%}")
    return worst


def gains(difference, baseline):
    """Paired savings as a percentage of the corresponding no-visit loss."""
    pct = 100 * difference.mean() / baseline.mean()
    by_angle = difference.groupby(level="rotation").sum()
    scale = baseline.groupby(level="rotation").sum()
    drops = 100 * (difference.sum() - by_angle) / (baseline.sum() - scale)
    return dict(gain_pct=pct, min_drop_pct=drops.min(), max_drop_pct=drops.max())


def contrasts(data):
    loss = data.logT.unstack("policy").sort_index()
    for world in WORLDS:
        group = loss.xs(world, level="world")
        m = group.loc["main"]
        for policy in PHASES:
            stats = gains(m.total - m[policy], m.none)
            for k in ("floor", "angles"):
                s = group.loc[k]
                stats[k + "_pct"] = 100 * (s.total - s[policy]).mean() / s.none.mean()
            signs = np.sign(list(stats.values()))
            stable = abs(stats["gain_pct"]) >= 5 and np.all(signs == signs[0])
            verdict = ("phase" if signs[0] > 0 else "total") if stable else "open"
            nested = group.loc["nested"]
            stats["nested_pct"] = 100 * (nested.total - nested[policy]).mean() / nested.none.mean()
            yield dict(comparison="total_minus_phase", world=world, policy=policy,
                       **stats, decision=verdict)
    for world in FOLLOWUP:
        fixed, either = (loss.loc[(key, world)] for key in ("fixed", "either"))
        for policy in POLICIES:
            stats = gains(fixed[policy] - either[policy], fixed.none)
            verdict = "open"
            if stats["gain_pct"] <= -5:
                verdict = "regression"
            elif stats["gain_pct"] >= 5 and stats["min_drop_pct"] > 0:
                verdict = "improvement"
            yield dict(comparison="fixed_minus_either", world=world, policy=policy,
                       **stats, decision=verdict)


def products(data, cross):
    check(data, cross)
    summary = pd.DataFrame(summarize(data))
    worst = resolution(summary)
    print(f"{len(data)} policy scores, {len(cross)} crossed rows. "
          f"Largest 48 vs 96 bearing change {worst:.4%} of no-visit score.")
    return {"trials.csv": data.reset_index(), "crossed.csv": cross.reset_index(),
            "summary.csv": summary, "contrasts.csv": pd.DataFrame(contrasts(data))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify", action="store_true")
    action.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = pd.DataFrame(trials()).set_index(INDEX)
    cross = pd.DataFrame(crossed()).set_index(["training", "candidate", "rotation", "repeat"])
    files = products(data, cross)
    from .distal_plot import render
    output = {name: table.to_csv(index=False, float_format="%.10g", lineterminator="\n")
              for name, table in files.items()}
    output["choice.svg"] = render(files["summary.csv"])
    for name, text in output.items():
        path = HERE / name
        if args.verify:
            if path.read_bytes() != text.encode():
                raise ValueError(f"Archive mismatch in {name}")
        else:
            path.write_bytes(text.encode())
    print("Verified" if args.verify else "Wrote", ", ".join(output))


if __name__ == "__main__":
    main()
