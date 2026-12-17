"""Check the provenance and sensitivity of the 2024 Mazama spot labels."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from zipfile import ZipFile

from .mazama_window import B24, save, sheet_rows, show, verify_inputs

UNITS = ("ELPU", "NLPU", "DAB", "UPU")
SUB = {"ELPU": "ELPU", "NLPU": "NLPU", "DAB": "DAB", "uppUPU": "UPU", "lowUPU": "UPU"}
RIMS = ("phr", "mlr")


def spots():
    with ZipFile(B24) as book:
        samples = {r["D"] for i, r in sheet_rows(book, "Table S1 - Sample information")
                   if i > 3 and r.get("D")}
        if len(samples) != 11:
            raise ValueError("Check sample list")
        for tab, id_col, primary, sub, element in (
            ("Table S6 - Glass Unknowns", "B", "C", "D", "P"),
            ("Table S9 Plag. Unknowns", "C", "D", "E", "G"),
        ):
            seen_ids, seen_rows = set(), set()
            for i, r in sheet_rows(book, tab):
                if i <= 3 or not r.get("A"):
                    continue
                prefix = re.search(r"\d{2}", r["A"])[0]
                if r[primary] not in UNITS or not r[element]:
                    raise ValueError(f"Check {tab} row {i}")
                flags = []
                if r[id_col] not in samples:
                    flags.append("no_S1")
                if r[primary] != SUB[r[sub]]:
                    flags.append("unit")
                if prefix != r[id_col][-2:]:
                    flags.append("prefix")
                if r["A"] in seen_ids:
                    flags.append("repeat_ID")
                key = tuple(sorted((col, s) for col, s in r.items() if s is not None))
                if key in seen_rows:
                    flags.append("repeat_row")
                seen_ids.add(r["A"])
                seen_rows.add(key)
                glass = element == "P"
                if glass and float(r["Q"]) <= 97:
                    flags.append("low_total")
                yield dict(table="S6" if glass else "S9", row=i, flags=flags, unit=r[primary],
                           sub=SUB[r[sub]], kind=r["E" if glass else "B"], ppm=float(r[element]),
                           an=None if glass else float(r["S"]))


def selections(r):
    if r["table"] == "S6":
        if r["kind"] != "gms":
            return
        yield "unit", "glass", r["unit"]
        yield "subunit", "glass", r["sub"]
        if "low_total" not in r["flags"]:
            yield "unit_gt97", "glass", r["unit"]
            yield "subunit_gt97", "glass", r["sub"]
        if not set(r["flags"]) & {"unit", "prefix", "no_S1", "repeat_row"}:
            yield "consistent", "glass", r["unit"]
            if "low_total" not in r["flags"]:
                yield "consistent_gt97", "glass", r["unit"]
    else:
        for label in ("unit", "listed"):
            if label == "listed" and "no_S1" in r["flags"]:
                continue
            if r["kind"] in RIMS:
                yield label, "rim", r["unit"]
            if r["kind"] in (*RIMS, "mlc"):
                yield label, "rim_all_microlites", r["unit"]
            yield label, "all", r["unit"]


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        for selection in selections(r):
            groups[selection].append(r)
    for (policy, kind, unit), members in sorted(groups.items()):
        concentrations = [r["ppm"] for r in members]
        near = [r["ppm"] for r in members if r["an"] is not None and 35 <= r["an"] <= 45]
        yield dict(element="Cl" if kind == "glass" else "Sr", subset=kind, labels=policy, unit=unit,
                   spots=len(members), min_ppm=show(min(concentrations)), max_ppm=show(max(concentrations)),
                   above_2000=sum(v > 2000 for v in concentrations),
                   near_An40="" if kind == "glass" else len(near),
                   near_above_2000="" if kind == "glass" else sum(v > 2000 for v in near))


def run(output):
    verify_inputs()
    records = list(spots())
    flags = [dict(table=r["table"], row=r["row"], flags=" ".join(r["flags"]))
             for r in records if r["flags"]]
    save("label-flags.csv", flags, output)
    save("chemistry.csv", list(summarize(records)), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify", action="store_true")
    group.add_argument("--output", type=Path)
    run(parser.parse_args().output)
