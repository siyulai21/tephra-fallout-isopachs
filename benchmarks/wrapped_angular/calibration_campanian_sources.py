"""Classify historical Campanian sources without opening forecasts or selecting on values."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

REVISION = "61df518fd05b28c0ea04cea0beaa04af0586c3d4"
FITTING = "data/inputs/campanian-ignimbrite-occurrence-review-fitting.csv"
LOCALITIES = "data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv"
DIGESTS = {
    FITTING: "ee05d686ae8f320b5f6becf8412bf205b7c1c3cdf3ab5fbd19651d34053aaf1b",
    LOCALITIES: "3f4035bf7831c6e085b1acc249f56989a46d8cfcacab9eebc0870ed674cd32c7",
}
EXPECTED_ALIASES = {
    "S2-Italia41": "T1-LGdM",
    "S2-Grecia10": "OH-Co1202",
    "S2-EstMed21": "ENG-V10-68",
    "SP16-L1": "T1-LGdM",
}
# Group, context, reported quantity and particular caution. See SOURCES.md.
EXCEPTIONS = {
    "BSC_721": ("Black Sea", "offshore", "bed", "redistributed-shoulders"),
    "P06-K14": ("inherited", "land", "section-mean", "multiple-sections"),
    "F13-URL": ("inherited", "land", "bed", "quarry-relief"),
    "ENG-SGM": ("local log", "lake", "bed", "palaeolake"),
    "T1-MONTEN": ("local log", "shelter", "phase-total", "ash-trap"),
    "T1-LGdM": ("local log", "lake", "phase-total", "secondary-ash-excluded"),
    "ODP-964A": ("local log", "offshore", "bed", "core"),
    "OH-Co1202": ("local log", "lake", "bed", "contacts"),
    "PT-Co1204": ("local log", "lake", "bed", "contacts"),
    "PT-Co1215": ("local log", "lake", "bed", "contacts"),
    "TP-2005": ("local log", "other-core", "bed", "neighbour-identity"),
    "KL51": ("local log", "offshore", "bed", "contacts"),
    "ION-M25-4-12": ("occurrence review", "offshore", "bed", "station-notation"),
    "OH-JO2004": ("occurrence review", "lake", "two-unit-splice", "two-holes"),
    "MD01-2430": ("occurrence review", "lake", "bed", "marmara-lacustrine"),
    "MRS-CS18": ("occurrence review", "lake", "bed", "marmara-lacustrine"),
    "MRS-CS27": ("occurrence review", "lake", "bed", "marmara-lacustrine"),
    "P06-B5": ("occurrence review", "land", "bed", "frost-disturbance"),
    "ENG-DED-8708": ("occurrence review", "offshore", "bed", "nearby-gravity-flow"),
    "AEG-KC13": ("occurrence review", "offshore", "bed", "chronology-only"),
    "MAR03-49-N13": ("occurrence review", "offshore", "bed", "nearby-truncation"),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_table(root, name):
    raw = (root / name).read_bytes()
    require(sha256(raw).hexdigest() == DIGESTS[name], f"Use {name} at {REVISION}")
    return list(DictReader(StringIO(raw.decode("utf-8-sig"))))


def eligible(rows):
    """The original mask defines the target. Never parse the magnitude of a report."""
    return [r["EvidenceID"] for r in rows
            if r["Kind"] == "measurement" and not r["Reported_lower_limit_cm"]]


def classify(code, group, basis):
    if group == "anonymous S2":
        require(code.startswith("S2-") and basis == "compiler only", "Inconsistent compiler record")
        caution = "provisional-identity" if code == "S2-Libia1" else "no-local-log"
        return "compiler", "unknown", "unspecified", caution
    expected = "catalogue or prior audit" if group == "inherited" else "see local assessment"
    require(basis == expected, "Inconsistent named record")
    if group == "Engwell marine":
        require(code.startswith(("T1-", "ENG-")), "Unknown marine prefix")
        caution = "alternative-phase-total" if code.startswith("T1-") else "marine-bed"
        return "named", "offshore", "bed", "contact-conflict" if code == "ENG-LC21" else caution
    if group == "POS513":
        require(code.startswith("POS513-"), "Unknown cruise prefix")
        return "named", "offshore", "bed", "marine-contacts"
    require(code in EXCEPTIONS and group == EXCEPTIONS[code][0], "Unclassified record")
    return "named", *EXCEPTIONS[code][1:]


def doi_tokens(reference):
    """Literal DOI resolver links only, including citations for context."""
    matches = re.findall(r"https?://doi\.org/([^\s|]+)", reference, flags=re.IGNORECASE)
    return tuple(sorted({t.casefold().rstrip(".,)") for t in matches}))


def components(citations):
    """Connected components of the reports sharing tokens. Keep tokenless nodes."""
    links = defaultdict(list)
    classes = {code: {code} for code in citations}
    for code, tokens in citations.items():
        for token in tokens:
            links[token].append(code)
    for group in links.values():
        merged = set().union(*(classes[code] for code in group))
        for code in merged:
            classes[code] = merged
    return {code: min(members) for code, members in classes.items()}


def decisions(codes, audit):
    require(codes and all(codes) and len(codes) == len(set(codes)), "Empty or repeated target ID")
    records = {r["id"]: r for r in audit}
    require(records and len(records) == len(audit) and all(records), "Empty or repeated audit ID")
    require(all(i in records and records[i]["accepted_id"] == i for i in codes), "Missing primary record")
    aliases = defaultdict(list)
    for i, r in records.items():
        if r["accepted_id"] in codes and r["accepted_id"] != i:
            aliases[r["accepted_id"]].append(i)
    citations = {i: doi_tokens(records[i]["reference"]) for i in codes}
    cluster = components(citations)
    rows = []
    for i in sorted(codes):
        r = records[i]
        trace, setting, quantity, caution = classify(i, r["review_group"], r["basis"])
        site_bed = trace == "named" and quantity == "bed" and caution != "chronology-only"
        rows.append(dict(evidence_id=i, aliases="|".join(sorted(aliases[i])),
                         review_group=r["review_group"], basis=r["basis"],
                         trace=trace, setting=setting, quantity=quantity, caution=caution,
                         site_bed=int(site_bed), doi_cluster=cluster[i], dois="|".join(citations[i])))
    return rows


def manifest(rows):
    aliases = {a: r["evidence_id"] for r in rows for a in r["aliases"].split("|") if a}
    require(aliases == EXPECTED_ALIASES, "Unexpected aliases")
    require(Counter(r["trace"] for r in rows) == {"named": 64, "compiler": 78}, "Wrong trace counts")
    require(sum(r["site_bed"] for r in rows) == 59, "Wrong site count")
    require(set(EXCEPTIONS) <= {r["evidence_id"] for r in rows}, "Missing source decision")
    require(len({r["doi_cluster"] for r in rows}) == 13, "Wrong citation count")
    stream = StringIO()
    writer = DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Extracted historical repository root")
    parser.add_argument("--output", type=Path, required=True, help="Source ledger CSV")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    fitting, audit = (read_table(args.root, p) for p in (FITTING, LOCALITIES))
    require(len(fitting) == len({r["EvidenceID"] for r in fitting}) == 220, "Wrong input count")
    require(len(audit) == 280, "Wrong audit count")
    result = manifest(decisions(eligible(fitting), audit))
    if args.verify:
        require(result == args.output.read_bytes(), "Source ledger changed")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as out:
            out.write(result)
    print(f"142 reports, 4 aliases and 13 citation groups. SHA-256 {sha256(result).hexdigest()}")


if __name__ == "__main__":
    main()
