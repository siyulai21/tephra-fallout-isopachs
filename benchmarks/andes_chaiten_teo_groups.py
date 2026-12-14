"""Reconcile identifiers, analytical runs and repeated trace records in the Teo supplement.

The co-location and chemical record checks do not establish a common sample,
eruption phase, lake transfer function or sampling date.
"""
import argparse
from decimal import Decimal
from pathlib import Path
import re
from zipfile import ZipFile

from benchmarks import andes_chaiten_teo_assays as assays
from benchmarks.european_airfall import read_csv

OUT = assays.OUT/"chemistry"
# SI Table 1 order, cross-referenced to SI Table 2 by name and printed date.
# Spelling disagreement survives in the crosswalk. SI2 contains no replacement
# geographic coordinates for the two problematic SI1 positions.
TRACE_REF = {
    "Q01": ("Bariloche", "13-23-1", 30),
    "Q02": ("Nalca", "13-23-6", 30),
    "Q03": ("Cor Fruta", "13-23-5", 31),
    "Q04": ("El Celta", "13-23-4", 23),
    "Q05": ("SPl-9", "13-23-2", 28),
    "Q06": ("Esquel", "13-23-3", 28),
}
VG = [("26-Jun-12", "3.52", "0.19", "97.56", "0.46", 28),
      ("23-Aug-12", "3.52", "0.16", "100.97", "0.74", 22)]
LINKS = [
    ("LT-LTT-1", 1, "12-01-1/", "26-Jun-12", 20, "1101SC1 7–8 cm"),
    ("LT-LTT-1", 1, "12-01-2/", "26-Jun-12", 21, "1101SC1 8–9 cm"),
    ("LT-LTT-1", 1, "12-01-1-", "23-Aug-12", 15, "1101SC1 7–8 cm"),
    ("LT-LTT-1", 1, "12-01-2-", "23-Aug-12", 14, "1101SC1 8–9 cm"),
    ("LT-LTT-1", 2, "12-01-1-", "", 21, "same series as SI4"),
    ("LT-LTT-1", 2, "12-01-2-", "", 26, "same series as SI4"),
    ("LT-LTT-1", 4, "12-01-1-", "", 21, "same series as SI2"),
    ("LT-LTT-1", 4, "12-01-2-", "", 26, "same series as SI2"),
    ("LT-P2", 1, "13-04-19-", "19-Apr-13", 17, "Pum-2-1"),
    ("LT-P2", 2, "13-04-19-", "", 22, "Pum 2-1, identical trace values in SI4"),
    ("LT-P2", 4, "13-04-1-", "", 22, "Pum-2-T1, identical trace values in SI2"),
    ("LT-Pinto", 3, "15-01-6-", "8-May-15", 24, "LP-T1"),
]


def references():
    counts = {r["group"]: r["n"] for r in read_csv(assays.OUT/"assay-counts.csv")}
    links = {z["id"]: z["linked_record"] for z in read_csv(assays.OUT/"additions.csv")}
    for i, source in enumerate(read_csv(assays.SOURCE/"reference-samples.csv"), 1):
        key = source["id"]
        stem = "QD-"+key
        label, trace, n = TRACE_REF.get(key, ("", "", ""))
        run = "28-Jun-1-10" if i == 1 else "28-Jun-2-10" if i < 13 else "29-Jun-10" if i == 13 else ""
        match = ("name variant and date" if key in ("Q01", "Q05") else "name and date") if label else ""
        yield dict(id=stem, proposed_spatial_link=links[stem], si1=source["sample_series"],
                   label=source["locality"], date=source["sampling_date"], run_label=run, n_major=counts[key],
                   si2=trace, trace_label=label, n_trace=n, possible_trace_link_by=match)


def separate():
    for key, number, prefix, day, count, comment in LINKS:
        yield dict(id=key, si_table=number, series_prefix=prefix, run_label=day, n=count, comment=comment)


def moments():
    """Contrast displayed compositions by date label and depth window within Teo."""
    source = read_csv(assays.SOURCE/"glass-moments.csv")
    for name in ("7-8-slash", "8-9-slash", "7-8-dash", "8-9-dash", "slash", "dash", "7-8", "8-9"):
        rows = [r for r in source if name in r["group"]]
        fields = {"subset": name}
        for var in ("Na2O", "SiO2", "H2O"):
            group = [r for r in rows if r["component"] == var]
            n, s, q = (sum(int(r[k]) for r in group)
                       for k in ("n", "sum_centipercent", "sum_squared_centipercent"))
            fields.update(n=n)
            fields[var+"_mean"] = f"{Decimal(s)/n/100:.6f}"
            fields[var+"_sd"] = f"{(Decimal(q*n-s*s)/(n*(n-1))).sqrt()/100:.6f}"
        fields["Cl_observed"] = sum(int(r["n"]) for r in rows if r["component"] == "Cl")
        yield fields


def block(text, prefix):
    rows = re.findall(rf"^(.*?){re.escape(prefix)}(\d+) +([^\n]+)", text, re.M)
    if len(rows) != len({r[1] for r in rows}):
        raise ValueError(f"Repeated assay keys {prefix}")
    return rows


def check_original(path):
    texts = assays.supplement(path)
    files = read_csv(assays.SEARCH/"alloway-files.csv")
    with ZipFile(path) as archive:
        texts[3] = assays.extract_text(archive.read(files[2]["file"]))
    for row, series in zip(references(), texts[1].split("avg.")[:17], strict=True):
        if row["run_label"] and row["run_label"] not in series:
            raise ValueError("Check reference date")
        if not row["si2"]:
            continue
        group = block(texts[2], row["si2"]+"-")
        year, month, day = row["date"].split("-")
        when = f"{int(day)}/{month}/{year[-2:]}"
        if (len(group) != row["n_trace"] or row["trace_label"] not in group[0][0]
                or when not in group[1][0]):
            raise ValueError(f"Review trace cross-reference {row['id']}")
    trace = {}
    for row in separate():
        number, prefix = row["si_table"], row["series_prefix"]
        group = block(texts[number], prefix)
        tags = [s[0].strip() for s in group]
        if len(group) != row["n"] or (row["run_label"] and row["run_label"] not in tags):
            raise ValueError(f"Check {prefix} runs and assay counts")
        if number == 1 and row["id"] == "LT-LTT-1":
            if row["comment"].replace("–", "-") not in tags:
                raise ValueError("Check assigned Teo windows")
        if number in (2, 4) and row["id"] == "LT-P2":
            trace[number] = {s[1]: re.findall(assays.NUMBER, s[2]) for s in group}
    for panel in trace.values():
        if panel["01"].pop(0) != "75.71" or any(len(row) != 26 for row in panel.values()):
            raise ValueError("Check trace columns")
    if trace[2] != trace[4]:
        raise ValueError("Pum-2-1 trace alias is no longer exact")
    monitor = texts[1].split("GLASS STANDARDS")[1].split("ATHO-G")[0].splitlines()
    for name, sodium, ss, total, ts, n in VG:
        j, = [i for i, s in enumerate(monitor) if name in s]
        m, sd = [re.findall(assays.NUMBER, monitor[k]) for k in (j, j+1)]
        if ((m[7], sd[7], m[-1], sd[-1]) != (sodium, ss, total, ts)
                or monitor[j].split()[-1] != str(n)):
            raise ValueError("Check the VG-568 monitor")


def run(qd=None, verify=True):
    if qd:
        check_original(qd)
    controls = [dict(run_label=z[0], Na2O_mean=z[1], Na2O_sd=z[2], Total_mean=z[3], Total_sd=z[4], n=z[5])
                for z in VG]
    for name, dataset in (("aliases", references()), ("series", separate()), ("runs", moments()),
                          ("vg568", controls)):
        path = OUT/f"{name}.csv"
        b = assays.csv(list(dataset))
        if verify:
            if path.read_bytes() != b:
                raise ValueError(f"Check dated analytical batches at {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qd", type=Path)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
