"""Locate rows in one registered observation set and its nearby audit ledgers, offline.

For director triage after deciding what evidence may be read. This can disclose
identities and interpretive decisions. Keep blind readings separate.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = "data/datasets.json"
# Nonrecursive. No historical or experimental trees, arbitrary path arguments,
# wildcard expansion, source downloads or generated results.
LEDGERS = ("localities.csv", "sites.csv", "section-register.csv", "selection.csv", "loading/sites.csv")
KEYS = ("EvidenceID", "evidence_id", "id", "record_id")
MARKER = "Reported_lower_limit_cm"
POLICY = "lower-only-at-reported-minimum-v1"
MAX_BYTES = 8 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def searchable(text: str) -> str:
    """Ignore capitalization, combining accents and punctuation in aliases."""
    decomposed = unicodedata.normalize("NFD", text.casefold())
    letters = "".join(c for c in decomposed if not unicodedata.combining(c))
    return " ".join("".join(c if c.isalnum() else " " for c in letters).split())


def matcher(query: str):
    """For a numeric query, allow separators at transitions between letters and digits.

    Preserve digit blocks (including leading zeroes) and require whole
    outside tokens. S-22 then matches S22 but not 'sites 229'. A name
    without digits still supports an ordinary substring search.
    """
    phrase = searchable(query)
    if not phrase:
        raise ValueError("Supply a name, location, method or study term")
    if not any(c.isdecimal() for c in phrase):
        return lambda text: phrase in searchable(text)
    runs = re.findall(r"[^\d ]+|\d+", phrase)
    pattern = [r"(?<!\S)", re.escape(runs[0])]
    for last, item in zip(runs, runs[1:]):
        pattern.extend((" ?" if last.isdecimal() != item.isdecimal() else " ", re.escape(item)))
    needle = re.compile("".join(pattern) + r"(?!\S)")
    return lambda text: needle.search(searchable(text)) is not None


def path_for(value, folder, suffix):
    require(
        isinstance(value, str) and value.startswith(folder + "/") and value.endswith(suffix),
        f"Expected a {suffix} below data/{folder}",
    )
    require(
        all(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", part) for part in value.split("/")),
        "Unexpected path in the registry",
    )
    return "data/" + value


def local(root, name, *, optional=False):
    """Require a plain file with no symlink components below the checkout."""
    path = root
    parts = name.split("/")
    for i, part in enumerate(parts):
        path = path / part
        try:
            item = path.lstat()
        except FileNotFoundError:
            if optional:
                return None
            raise ValueError(f"Missing registered path {name}") from None
        ok = stat.S_ISREG(item.st_mode) if i == len(parts) - 1 else stat.S_ISDIR(item.st_mode)
        require(ok, f"Not a plain local path {name}")
    require(item.st_size <= MAX_BYTES, f"Oversize table or metadata file {name}")
    return path


def payload(root, name):
    with local(root, name).open("rb") as stream:
        b = stream.read(MAX_BYTES + 1)
    require(len(b) <= MAX_BYTES and b"\0" not in b, f"Invalid size or binary content in {name}")
    return b


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def metadata(blob):
    result = json.loads(blob.decode("utf-8-sig"), object_pairs_hook=unique)
    require(isinstance(result, dict), "Expected a metadata object")
    return result


def registry(root):
    raw = payload(root, REGISTRY)
    doc = metadata(raw)
    require(doc["schema_version"] == 1 and isinstance(doc["datasets"], list), "Check registry version")
    cases = {}
    for case in doc["datasets"]:
        slug = case["slug"]
        require(
            isinstance(slug, str) and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug) and slug not in cases,
            "Need unique case slugs",
        )
        cases[slug] = case
    require(cases, "No registered cases")
    return doc, cases, digest(raw)


def scope(case):
    paths = {}
    if "reported_file" in case:
        paths["reported"] = path_for(case["reported_file"], "inputs", ".csv")
    paths["input"] = path_for(case["file"], "inputs", ".csv")
    if "audit" in case:
        paths["audit"] = path_for(case["audit"], "audits", ".json")
        require(isinstance(case["audit_case"], str) and case["audit_case"], "Missing audit case")
        directory = paths["audit"].rsplit("/", 1)[0]
        for name in LEDGERS:
            paths[name] = directory + "/" + name
    else:
        require("audit_case" not in case, "Missing audit path")
    require(len(set(paths.values())) == len(paths), "One path has multiple roles")
    return paths


def read_csv(data, name):
    """Record ordinal (header is 1) and physical line span, even for quoted newlines."""
    text = data.decode("utf-8-sig")
    require(
        not text.startswith("version https://git-lfs.github.com/spec/"),
        f"Unresolved Git LFS pointer in {name}",
    )
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    columns = next(reader, None)
    require(
        columns and all(x.strip() for x in columns) and len(set(columns)) == len(columns),
        f"Missing, blank or duplicate header in {name}",
    )
    rows = []
    while True:
        start = reader.line_num + 1
        cells = next(reader, None)
        if cells is None:
            break
        require(len(cells) == len(columns), f"Uneven record at {name} line {start}")
        rows.append((start, reader.line_num, dict(zip(columns, cells, strict=True))))
    return columns, rows


def pseudo(row):
    return row.get("Pseudo", "").strip().casefold() in {"yes", "true", "1", "1.0"}


def check_fitting(doc, reported, fitting, hashes):
    """Reconstruct the canonical bytes, independently of the scientific package."""
    require(doc["observation_fitting_policy"]["id"] == POLICY, "Unrecognized fitting policy")
    fields, rows = reported
    other, actual = fitting
    require(len(rows) == len(actual), "Reported and fitting row counts differ")
    changed = False
    for n, ((_, _, original), (_, _, used)) in enumerate(zip(rows, actual, strict=True), 2):
        expected = original.copy()
        if not pseudo(original) and original.get("Kind", "").strip().casefold() == "lower_limit":
            limit = original["Limit_cm"]
            require(
                limit.strip()
                and not any(original.get(key) for key in (MARKER, "Thickness", "Lower_cm", "Upper_cm"))
                and 0 < float(limit) < float("inf"),
                f"Check reported lower limit at record {n}",
            )
            expected[MARKER] = limit
            expected.update(Kind="measurement", Thickness=limit, Limit_cm="")
            changed = True
        if MARKER in other:
            expected.setdefault(MARKER, "")
        require(used == expected, f"Reported and fitting fields disagree at record {n}")
    expected_fields = fields + [MARKER] if changed and MARKER not in fields else fields
    require(other == expected_fields, "Reported and fitting columns disagree")
    # With no changes the scientific writer keeps every byte, including any BOM.
    wanted = hashes["reported"]
    if changed:
        body = io.StringIO(newline="")
        writer = csv.DictWriter(body, expected_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(row for _, _, row in actual)
        wanted = digest(body.getvalue().encode("utf-8"))
    require(wanted == hashes["input"], "Noncanonical fitting table bytes")


def check_limits(audit, case, rows):
    bounds = audit.get("principal_limits", []) if case == "principal" else []
    require(isinstance(bounds, list), "Check principal limit metadata")
    for item in bounds:
        ref = item["evidence_id"]
        matched = [row for _, _, row in rows if row.get("EvidenceID") == ref]
        require(isinstance(ref, str) and ref.strip() and len(matched) == 1, "Ambiguous interpreted limit")
        row = matched[0]
        level = item["interpreted_upper_cm"]
        require(
            not pseudo(row)
            and row["Kind"] == "upper_limit"
            and not row["Thickness"]
            and type(level) in (int, float)
            and 0 < level < float("inf")
            and float(row["Limit_cm"]) == level,
            "Interpreted upper limit disagrees with input",
        )
    return len(bounds)


def selection(root, case, doc, paths):
    files = {}
    tables = {}
    checks = dict(
        source=None,
        audit_case=None,
        principal_limits=None,
        fitting_hash=False,
        fitting_from_report=False,
        scientific_validation=False,
    )
    for role, name in paths.items():
        if role in LEDGERS and local(root, name, optional=True) is None:
            continue
        raw = payload(root, name)
        files[role] = digest(raw)
        if role == "audit":
            audit = metadata(raw)
        else:
            fields, rows = read_csv(raw, name)
            if role in ("input", "reported"):
                require(
                    rows and {"Lat", "Lon", "Thickness"}.issubset(fields),
                    f"Need an observation table in {name}",
                )
            tables[role] = (fields, rows)
    if "audit" in files:
        source = "reported" if "reported" in files else "input"
        require(
            files[source] == audit["cases"][case["audit_case"]]["sha256"],
            f"Audit hash disagrees with {source}",
        )
        n = check_limits(audit, case["audit_case"], tables["input"][1])
        checks.update(source=source, audit_case=case["audit_case"], principal_limits=n)
        if "fitting_sha256" in audit:
            require(files["input"] == audit["fitting_sha256"], "Audit fitting hash disagrees with input")
            checks["fitting_hash"] = True
    if "reported" in tables:
        check_fitting(doc, tables["reported"], tables["input"], files)
        checks["fitting_from_report"] = True
    return files, tables, checks


def scan(columns, rows, matches, exact):
    keys = [k for k in KEYS if k in columns]
    ids = {}
    for key in keys:
        values = [row[key] for _, _, row in rows if row[key].strip()]
        ids[key] = dict(blank=len(rows) - len(values), repeated=len(values) - len(set(values)))
    hits = []
    search = keys if exact else columns
    for n, (lo, hi, row) in enumerate(rows, 2):
        selected = [key for key in search if matches(row[key])]
        if selected:
            hits.append(dict(record=n, first_line=lo, last_line=hi, columns=selected, pseudo=pseudo(row)))
    return dict(
        rows=len(rows),
        ids=ids,
        searched=bool(search),
        pseudo_rows=sum(pseudo(r) for _, _, r in rows),
        hits=hits,
    )


def locate(root, slug, *, exact=None, phrase=None, registered_only=False):
    doc, cases, reg_hash = registry(root)
    require(slug in cases, "Unknown case. Use --list to see registered slugs.")
    paths = scope(cases[slug])
    if registered_only:
        paths = {role: name for role, name in paths.items() if role not in LEDGERS}
    result = dict(case=slug, registry_sha256=reg_hash, files=[], registered_only=registered_only)
    if exact is None and phrase is None:
        for role, name in paths.items():
            result["files"].append(
                dict(
                    role=role,
                    path=name,
                    registered=role not in LEDGERS,
                    present=local(root, name, optional=True) is not None,
                )
            )
        return result
    require(exact is None or phrase is None, "Choose an exact key or a search phrase")
    if exact is not None:
        require(exact.strip(), "Supply an exact identifier")
        lookup = exact.__eq__
    else:
        lookup = matcher(phrase)
    hashes, tables, checks = selection(root, cases[slug], doc, paths)
    result.update(
        mode="id" if exact is not None else "find",
        checks=checks,
        query=exact if exact is not None else phrase,
    )
    for role, name in paths.items():
        entry = dict(role=role, path=name, registered=role not in LEDGERS, present=role in hashes)
        if role in hashes:
            entry.update(sha256=hashes[role])
        if role in tables:
            entry.update(scan(*tables[role], lookup, exact is not None))
        result["files"].append(entry)
    return result


def describe(info):
    print(f"{info['case']}   {REGISTRY}   SHA-256 {info['registry_sha256']}")
    if "mode" not in info:
        print("Planned scope only. No observation table, ledger or audit opened.")
        for f in info["files"]:
            print(
                f"  {'present' if f['present'] else 'missing'}   {'registered' if f['registered'] else 'candidate'}   {f['role']}   {f['path']}"
            )
        return
    checks = info["checks"]
    if checks["source"]:
        print(f"Matched {checks['source']} SHA-256 to audit case {json.dumps(checks['audit_case'])}.")
        if checks["principal_limits"]:
            print(f"Matched interpreted upper limits to {checks['principal_limits']} input rows.")
        if checks["fitting_hash"]:
            print("Matched the separate fitting hash.")
    else:
        print("No audit registered.")
    if checks["fitting_from_report"]:
        print("Fitting bytes match the reported table under the registered lower-limit policy.")
    else:
        print("No separate reported table registered.")
    print("Run the scientific reader separately for observation validation.")
    total = 0
    for f in info["files"]:
        role = f["role"]
        if not f["present"]:
            print(f"  absent   {f['path']}")
            continue
        print(f"{role}   {f['path']}   SHA-256 {f['sha256']}")
        if "rows" not in f:
            continue
        hits = f["hits"]
        total += len(hits)
        for key, counts in f["ids"].items():
            print(f"   {key}   blank {counts['blank']}   repeated {counts['repeated']}")
        if not f["searched"]:
            print(f"   {f['rows']} records skipped. No primary ID column recognized. Try --find.")
            continue
        print(f"   {len(hits)}/{f['rows']} matching records   {f['pseudo_rows']} marked pseudo")
        for hit in hits:
            span = str(hit["first_line"])
            if hit["last_line"] != hit["first_line"]:
                span += f"-{hit['last_line']}"
            cols = ", ".join(json.dumps(x) for x in hit["columns"])
            print(
                f"   record {hit['record']}   lines {span}   {cols}" + ("   pseudo" if hit["pseudo"] else "")
            )
    print(f"{total} matching table records. The same observation can appear more than once.")
    print("Nearby ledgers are search leads. Check edition, identity, units and decision in the source.")
    print("Earlier editions, other ledgers and papers may contain additional evidence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--list", action="store_true", help="List current slugs from the registry alone")
    target.add_argument("--case", metavar="SLUG", help="Search one exact registry slug")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--files", action="store_true", help="Show the paths without opening the listed files")
    mode.add_argument(
        "--id", metavar="ID", help="Exact case-sensitive primary identifier, including punctuation"
    )
    mode.add_argument("--find", metavar="PHRASE", help="Search all CSV fields for a normalized phrase")
    parser.add_argument(
        "--registered-only", action="store_true", help="Omit candidate ledgers outside the registry"
    )
    parser.add_argument("--json", action="store_true", help="Return structured file and record locations")
    args = parser.parse_args()
    try:
        if args.list:
            if args.registered_only or args.files or args.id is not None or args.find is not None:
                parser.error("Use a case for file checks")
            _, cases, h = registry(ROOT)
            print(json.dumps(dict(registry_sha256=h, cases=list(cases))) if args.json else "\n".join(cases))
            return
        if not args.files and args.id is None and args.find is None:
            parser.error("Choose --files, --id or --find")
        info = locate(ROOT, args.case, exact=args.id, phrase=args.find, registered_only=args.registered_only)
        if args.json:
            print(json.dumps(info, sort_keys=True))
        else:
            describe(info)
    except (csv.Error, KeyError, TypeError, OSError, ValueError, RecursionError) as error:
        parser.error(f"Cannot check the requested evidence. {ascii(str(error))}")


if __name__ == "__main__":
    main()
