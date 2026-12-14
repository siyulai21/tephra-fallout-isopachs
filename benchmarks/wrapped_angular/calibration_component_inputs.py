"""Authenticate the archived Campanian component roster and geographic training split."""

from collections import Counter
import csv

import numpy as np

from . import calibration_kostenki_archive as nominal
from . import calibration_kostenki_report as original
from . import calibration_kostenki_unscreened_archive as previous
from .calibration_receipts import require
from .calibration_runs import STUDY, digest

HERE = STUDY/"component-fraction"
LOCALITIES = "data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv"
LOCAL_SHA = "3f4035bf7831c6e085b1acc249f56989a46d8cfcacab9eebc0870ed674cd32c7"
ROSTER = "90dfc2f134b2ae1cb621ea49a59ed825634b1877bc5ce0e2893de9b4cd420349"
PLAN = "58c7e2de33dd495b2198c8ddc68af56239a797962ade3e834266b5b29b3f8a61"
PROOF = "0504794c5311256698f6ab488411208a162f4780b4a039a12ba0c7d277eb1db9"
DECISIONS = "1002bbca3ac559ce0a4535df47f6b48917a7e816d757ecbf84d885b27265946a"
CROSS = "665ee0d6c3f224568f341f0dc3c6673cf52c73e1865d05d6369ab21e6546cb6f"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def protocol():
    expected = {"PLAN.md": PLAN, "BOUNDS.md": PROOF, "roster.csv": ROSTER, "DECISIONS.md": DECISIONS}
    require(all(digest(HERE/k) == h for k, h in expected.items())
            and digest(STUDY/nominal.fold.CROSSWALK) == CROSS, "Changed common-fraction inputs")
    return dict(protocol=expected, crosswalk=CROSS, localities=LOCAL_SHA, historical=previous.protocol())


def select(records, decisions, cross, training, testing):
    """Classify source rows separately from target probabilities. Keep the six other minima."""
    local = {a["id"]: a for a in decisions}
    distal = {int(a["row_id"]): a for a in cross if int(a["distal"])}
    require(len(records) == 220 and len(local) == len(decisions) == 280
            and len(cross) == 142 and len(distal) == sum(int(a["distal"]) for a in cross) == 21
            and all(a["fold"] == "3" for a in distal.values()), "Changed source or target population")
    roster = []
    for row_id, obs in enumerate(records, 2):
        a = local[obs["EvidenceID"]]
        if obs["Reported_lower_limit_cm"]:
            require(float(obs["Reported_lower_limit_cm"]) == float(obs["Thickness"])
                    and a["kind"] == "lower_limit" and a["accepted_id"] == obs["EvidenceID"]
                    and float(a["value_cm"]) == float(obs["Thickness"]), "Changed historical minimum")
            if a["review_group"] == "PPF":
                require(a["source_class"] == "Plinian component", "Unknown component interpretation")
            if row_id in training:
                role = "shift" if a["review_group"] == "PPF" else "unchanged"
            else:
                role = "test_minimum" if row_id in testing else "buffer"
        elif row_id in distal:
            require(row_id in testing and distal[row_id]["evidence_id"] == obs["EvidenceID"]
                    and obs["Kind"] == "measurement", "Changed test target")
            role = "test_measurement"
        else:
            continue
        roster.append(dict(row_id=row_id, evidence_id=obs["EvidenceID"], review_group=a["review_group"],
                           source_class=a["source_class"], role=role))
    require(Counter(r["role"] for r in roster) == dict(shift=25, unchanged=6, buffer=19,
                                                       test_minimum=5, test_measurement=21)
            and sum(r["review_group"] == "PPF" for r in roster) == 48, "Different review-group assignments")
    return roster, distal


def historical(root, preflight):
    """Recover the same ordering used to fit the training continuation before canonicalization."""
    require(digest(root/LOCALITIES) == LOCAL_SHA, "Changed locality decisions")
    protocol()
    train, test, fold = nominal.fold.reconstruct(root)
    earlier, _, record = previous.prepare(root, preflight)
    require(record["fold"] == fold and np.array_equal(train.row_ids, earlier.row_ids),
            "Fold differs from the earlier calculation")
    roster, distal = select(rows(root/nominal.fold.INPUT), rows(root/LOCALITIES),
                            rows(STUDY/nominal.fold.CROSSWALK), set(train.row_ids), set(test.row_ids))
    require(original.encode(roster) == (HERE/"roster.csv").read_bytes(), "Changed role roster")
    table = []
    ids = []
    for row_id, item in sorted(distal.items()):
        index = test.row_ids.tolist().index(row_id)
        held = fold["held"][index]
        require(held["kind"] == "point" and held["row_id"] == row_id and held["cdf"] == float(item["cdf"])
                and test.log_sd[index] == 0. and not test.censored[index]
                and not test.reported_minimum[index], "Inconsistent test target")
        ids.append(index)
        table.append(dict(row_id=row_id, evidence_id=item["evidence_id"], trace=item["trace"],
                          setting=item["setting"], quantity=item["quantity"], doi_cluster=item["doi_cluster"],
                          log_threshold=float(test.log_value[index]), archived_survival=1.-held["cdf"]))
    shifted = [r["row_id"] for r in roster if r["role"] == "shift"]
    require(len(set(shifted)) == len(shifted) == 25 and not set(shifted).intersection(distal),
            "Mixed training and test roles")
    record.update(targets=table, shifted=shifted)
    return train, test.xy[ids], record
