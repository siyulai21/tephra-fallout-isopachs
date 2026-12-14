"""Lock the existing map packets and assign old geometric masks without fitting."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from subprocess import run


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"comparisons/wrapped-angular-covariance/proximal-dilution"
SURVEYS = STUDY.parent/"proximal-surveys"
COMMIT = "6888b9d71894f46ac6c8352ff9f99aaf3bcdee97"
ROSTER = "0dc542d09275156363b12c5fae857ef410d31ac85714c0f3fbadca6382a9e0b4"
MASKS = "c3da8952fd966531020bbf98cc7ae0379c89fec7754f7bf1c13901cc2fd32e7f"
ARCHIVE = "eruptions/{}/results/wrapped-angular-covariance/{}"
FILES = {"report":"report.json", "posterior":"posterior.npz", "earth":"earth-integrals.json"}


def require(reason, message):
    if not reason:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    require(sha(raw) == expected, f"Changed registration file {path.name}")
    return raw


def payload(slug, asset, expected=None):
    """Use the requested catalogue edition even after replacement of a current fit."""
    path = ARCHIVE.format(slug, FILES[asset])
    current = ROOT/path
    if expected and current.is_file():
        raw = current.read_bytes()
        if sha(raw) == expected:
            return raw
    command = ["git", "show", f"{COMMIT}:{path}"]
    answer = run(command, cwd=ROOT, capture_output=True)
    require(answer.returncode == 0, f"Recover {path} at {COMMIT}")
    if expected:
        require(sha(answer.stdout) == expected, f"Wrong packet {path}")
    return answer.stdout


def rows(raw):
    return list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))


def check_masks():
    survey = json.loads(checked(SURVEYS/"registered.json", ROSTER))
    require(survey["commit"] == COMMIT, "Catalogue date")
    hashes = json.loads(checked(SURVEYS/"geometry.json", MASKS))["outputs"]
    panels = rows(checked(SURVEYS/"designs.csv", hashes["designs.csv"]))
    chosen = [r for r in panels if r["radius_m"] == "3000" and r["policy"] == "measured"]
    masks = {r["slug"]:r for r in chosen}
    require(len(chosen) == len(masks) == len(survey["surveys"]) == 31, "Incomplete disk roster")
    require(Counter(r["status"] for r in chosen) == {"no-stations":20, "eligible":9, "bounds-only":2},
            "Changed mask membership")
    require(sum(int(r["measurement"]) for r in chosen if r["slug"] != "fuji-1707") == 153 and
            sum(int(r["measured_groups"]) for r in chosen if r["slug"] != "fuji-1707") == 58, "Primary totals")
    return survey, masks


def roster(verify=None, deep=False):
    survey, masks = check_masks()
    result = []
    for item in survey["surveys"]:
        slug = item["slug"]
        mask = masks[slug]
        raw = payload(slug, "report", verify[slug]["report_sha256"] if verify else None)
        report = json.loads(raw)
        meta = report["fit"]
        require(report["input_sha256"] == survey["source_sha256"][item["fitting"]], f"Fitting input for {slug}")
        require(meta["covariance"] == "wrapped" and meta["continuation"] in ("crosswind-polar", "local-direction"),
                f"Unexpected field {slug}")
        info = dict(slug=slug, longitude=report["vent_lonlat"][0], latitude=report["vent_lonlat"][1],
                    input_sha256=report["input_sha256"], report_sha256=sha(raw),
                    engine_sha256=report["engine_sha256"], protocol=report["protocol"],
                    mode=meta["continuation"], retained=meta["retained"], inner_km=meta["inner_radius_km"],
                    n_complete=len(meta["training_rows"]), status=mask["status"], unit=mask["unit"],
                    n_train=mask["n_train"], targets=mask["targets"], measured=mask["measurement"],
                    groups=mask["measured_groups"])
        for asset in ("posterior", "earth"):
            checksum = report["artifacts_sha256"][FILES[asset]]
            info[asset+"_sha256"] = checksum
            if deep:
                payload(slug, asset, checksum)
        result.append(info)
    require(Counter(x["mode"] for x in result) == {"crosswind-polar":26, "local-direction":5} and
            sum(x["retained"] for x in result) == 246328, "Training packet roster")
    out = StringIO(newline="")
    writer = csv.DictWriter(out, list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    return out.getvalue().encode()


def verify_roster(deep=False):
    raw = (STUDY/"packets.csv").read_bytes()
    verify = {r["slug"]:r for r in rows(raw)}
    require(len(verify) == 31 and raw == roster(verify, deep=deep), "Changed roster")
    return verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--check-artifacts", action="store_true")
    args = parser.parse_args()
    if args.build:
        result = roster()
        STUDY.mkdir(parents=True, exist_ok=True)
        with (STUDY/"packets.csv").open("xb") as stream:
            stream.write(result)
    print(len(verify_roster(args.check_artifacts)), "registered packets")


if __name__ == "__main__":
    main()
