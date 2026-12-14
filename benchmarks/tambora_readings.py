"""Audit the Tambora page index, preserving chronology, dependence and unplaced evidence."""

import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256

from .tambora_archive import AUDIT, SOURCE, digest, encode, rows, verify_inputs


def checks():
    verify_inputs()
    for file, expected in (
        (SOURCE / "source-register.csv", "cc50c54f2ed0e5f90ed6b6f0301a198b78b5b11133be31b3f8c4ba37fd5af473"),
        (SOURCE / "historical.csv", "8f969b67ab207603746b8a3ee7b27d7569a9851f57294c5608943930f75a0d17"),
        (AUDIT / "decisions.csv", "fb45fe69a9609193597cd13c1d452666b9a6296fb5403e7fa1f2554d4be8acc3"),
    ):
        if digest(file) != expected:
            raise ValueError(f"Review changed historical evidence: {file.name}")
    return screen(rows(SOURCE / "historical.csv"), rows(AUDIT / "decisions.csv"))


def screen(records, decisions):
    sites = [r["location"] for r in rows(SOURCE / "KS2014-T1.csv")][1:]
    index = {r["source"]: r for r in rows(SOURCE / "source-register.csv")}
    if [r["location"] for r in decisions] != sites or len(set(sites)) != 37:
        raise ValueError("One review per Table 1 locality in printed order is required")
    by_key = {r["id"]: r for r in records}
    if len(by_key) != len(records) or list(by_key) != [f"H{i:02d}" for i in range(1, 43)]:
        raise ValueError("Unexpected reading identifiers")
    picked = {}
    for d in decisions:
        ref = d["primary_reading"]
        valid = {
            "point_lead": {"depth", "approximate"},
            "range_lead": {"range"},
            "upper_lead": {"relative_upper"},
        }
        if bool(ref) != (d["treatment"] in valid) or not d["rationale"]:
            raise ValueError("Missing decision rationale or reference")
        if ref:
            r = by_key.get(ref)
            if (
                not r
                or r["location"] != d["location"]
                or r["unit"] != "in"
                or r["form"] not in valid[d["treatment"]]
            ):
                raise ValueError("Mismatched candidate record")
            picked[ref] = d["treatment"]
    if Counter(picked.values()) != Counter(point_lead=6, range_lead=1, upper_lead=1):
        raise ValueError("Review change to the provisional candidate set")
    result = []
    for r in records:
        if (
            r["location"] not in sites + ["Moressa", "Unlocated shore"]
            or not r["locator"]
            or index[r["source"]]["medium"] not in {"PDF", "JPEG"}
            or not r["qualification"]
        ):
            raise ValueError("Unidentified account or unreviewed locator")
        if bool(r["first"]) != bool(r["unit"]) or bool(r["second"]) != (r["form"] == "range"):
            raise ValueError("Missing historical quantity")
        if r["form"] in {"non_detection", "sound", "occurrence", "comparison"} and r["unit"]:
            raise ValueError("Unsupported numerical amount")
        if r["first"] and not Decimal(r["first"]) > 0:
            raise ValueError("Expected a positive quantity")
        if r["second"] and Decimal(r["second"]) <= Decimal(r["first"]):
            raise ValueError("Reversed or empty range")

        def cm(s):
            return str(Decimal("2.54") * Decimal(s)) if s and r["unit"] == "in" else ""

        mass = ""
        if r["id"] == "H25":
            # grains -> kg over a tabletop, dimensions in English inches
            mass = format(
                Decimal(r["first"]) * Decimal("0.00006479891") / (62 * 56 * Decimal("0.0254") ** 2), ".9f"
            )
        result.append(
            dict(
                id=r["id"],
                location=r["location"],
                source=r["source"],
                form=r["form"],
                nominal_first_cm=cm(r["first"]),
                nominal_second_cm=cm(r["second"]),
                partial_kg_m2=mass,
                candidate=picked.get(r["id"], ""),
            )
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    content = encode(checks())
    dest = AUDIT / "conversions.csv"
    if args.write:
        dest.write_bytes(content)
    if dest.read_bytes() != content:
        raise ValueError("Stale historical conversions")
    print("37 locality decisions, 42 accounts and 8 conditional leads checked", sha256(content).hexdigest())


if __name__ == "__main__":
    main()
