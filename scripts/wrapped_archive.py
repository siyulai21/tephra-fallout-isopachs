"""Restore signed Wrapped maps, their historical surveys and the numerical replay."""

import argparse
from contextlib import contextmanager
from hashlib import sha1, sha256
import os
import posixpath
import re
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import sys
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/siyulai21/tephra-fallout-isopachs"
EDITION = "c00cc436ec2b43e17f998d075ac5e4f38ca95a0f"
# Last change to the comparison tree, including subsequent documentation fixes.
COMPARISON_EDITION = "e089e855ebfebc36828be804f9df4eeaeec69ff4"
# Last replay compatible with the published archive links. The older benchmark
# release predates some surveys and cannot reproduce the current receipts.
REPLAY_EDITION = "15ddfac177b02ea5a233d791fbbda6ffe7fff860"
# These surveys were current at REPLAY_EDITION. Restore those original
# blobs under the historical names used by the newer registry.
PRIOR_SURVEYS = {}
for _slug, _survey, _edition in (
    ("mazama", "expanded", "deschutes"),
    ("calbuco-2015", "field-review", "romero"),
    ("shikotsu-1", "expanded", "chitose"),
    ("toya", "expanded", "higashino"),
    ("aira-osumi", "ulleung", "yamato"),
    ("mount-st-helens-1980", "chatcolet", "cutler"),
    ("cordon-caulle-2011", "expanded", "samore"),
):
    for _role in ("phases", "reported", "fitting"):
        _key = _slug if _role == "phases" else f"{_slug}-{_survey}"
        PRIOR_SURVEYS[f"data/inputs/{_key}-{_role}.csv"] = f"data/replay/{_slug}-pre-{_edition}-{_role}.csv"
# Driftwood first entered the catalogue after the historical replay closed.
DRIFTWOOD_EDITION = "815f20d49435d62e877b513f346eacced81519de"
# Snapshot of the seven surveys immediately before the Irpinia batch.
# Earlier editions can use identical paths but contain different observations.
IRPINIA_EDITION = "249ce780bcf1d332772f42a193146e7992c42eb2"
BAIKOVO_EDITION = "200b75524666b9193bc31258cbb6a37900d64d4e"
FENNER_EDITION = "21b711e583f92485311db9a3957161a497ab3cd6"
HESSE_EDITION = "087d0e69beea28c2211b87bc95275f6eda10cbf6"
KAGOSHIMA_EDITION = "bb9e0cd8e3077c2d956faf05f3087a1f28e83b70"
KODIAK_EDITION = "d763f775184f7421e044f7c6899a9d7f4da1599c"
TOKACHI_EDITION = "12cc05849f21596559eb24d18d4d1d60aebe6d0d"
LAKE_EDITION = "ecd19d9b042d6d702d07dd120a3fc203e53c2bfb"
CHURUI_EDITION = "6fbcc53afae1814123b9690014b47303861fa506"
OHRID_EDITION = "d9b2fd7a97667dd0424d68138be385a6cad6041d"
KAMISATSUNAI_EDITION = "31e2fdd06990ab8cfdcd5aaa7cc7c8a7d1844037"
TAIKI_EDITION = "061d0c0479e127b239055031968db0f29a6a7781"
ANAFI_EDITION = "35f0601b5848a77fc39baaedd4b3903b13a362a7"
ISLAND_EDITION = "43a4a2eb89bd00ee6dfd3ae8cb670f8911916226"
BOREHOLE_EDITION = "0da40736e8bf73a73e6bc0af6c7d543f88983109"
TSUYA_EDITION = "0b8a42a9f7e4e5f6d40649a024b9cda5441c97cb"
HAWKE_EDITION = "8c9edf5aa7ce589e8d106fa9f659616cd2ef5842"
RAINIER_EDITION = "44ef0aba33b09bad4a7ebe8d7b120b6e35e326e1"
SURVEY_PATHS = {
    RAINIER_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("mazama", "-palmer", "rainier-guide"),
            ("monte-burney-mb2", "-tamar", "basin"),
            ("taupo-oruanui", "-hawke", "paoanui"),
            ("toya", "-nopporo", "iwanai"),
        )
        for role in ("phases", "reported", "fitting")
    },
    HAWKE_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("aira-osumi", "-kozushima", "iyo"),
            ("cordon-caulle-2011", "-ruta215", "angostura"),
            ("taupo-oruanui", "-chatham", "hawke"),
        )
        for role in ("phases", "reported", "fitting")
    },
    TSUYA_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("b-tm", "-transect", "shimokita"),
            ("fuji-1707", "-expanded", "tsuya"),
            ("laacher-see", "-hesse", "buchholz"),
            ("mazama", "-two-rivers", "palmer"),
            ("toya", "-tsugaru", "nopporo"),
        )
        for role in ("phases", "reported", "fitting")
    },
    BOREHOLE_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("aira-osumi", "-joetsu", "kozushima"),
            ("aso-4", "-nojiri", "umagaeshi"),
            ("sakurajima-anei", "-soil-pits", "seto"),
            ("sakurajima-bunmei", "-oiwata", "futamata"),
            ("toya", "-ichinohe", "tsugaru"),
        )
        for role in ("phases", "reported", "fitting")
    },
    ISLAND_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("aguilera-a1", "", "chiquita"),
            ("campanian-ignimbrite", "-ohrid", "aegean398"),
            ("lower-pumice-2", "", "anafi"),
            ("mazama", "-peat-cores", "two-rivers"),
            ("mount-st-helens-1980", "-paradise", "freezer"),
        )
        for role in ("phases", "reported", "fitting")
    },
    ANAFI_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("cape-thera", "", "anafi"),
            ("middle-pumice", "", "anafi"),
            ("taupo-oruanui", "", "chatham"),
            ("upper-scoriae-1", "", "anafi"),
            ("upper-scoriae-2", "-iodp398", "anafi"),
        )
        for role in ("phases", "reported", "fitting")
    },
    TAIKI_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("cape-tripiti", "", "iodp398"),
            ("mazama", "-kweo", "peat-cores"),
            ("shikotsu-1", "-kamisatsunai", "taiki"),
            ("upper-scoriae-2", "", "iodp398"),
        )
        for role in ("phases", "reported", "fitting")
    },
    KAMISATSUNAI_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("hudson-1991", "-ibanez", "fissure"),
            ("kolumbo-1650", "", "iodp398"),
            ("milos-firiplaka", "", "iodp398"),
            ("shikotsu-1", "-tokachi", "kamisatsunai"),
            ("toya", "-takanosu", "ichinohe"),
        )
        for role in ("phases", "reported", "fitting")
    },
    OHRID_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("campanian-ignimbrite", "-occurrence-review", "ohrid"),
            ("novarupta-1912", "-griggs", "kashvik"),
            ("shikotsu-1", "-churui", "tokachi"),
            ("ytt", "-unit2", "sonne"),
        )
        for role in ("phases", "reported", "fitting")
    },
    CHURUI_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("aira-osumi", "-basin", "joetsu"),
            ("aso-4", "-expanded", "nojiri"),
            ("monte-burney-mb2", "-bahamondes", "tamar"),
            ("mount-st-helens-1980", "-steward", "paradise"),
            ("novarupta-1912", "-rieger", "griggs"),
            ("shikotsu-1", "-obihiro", "churui"),
        )
        for role in ("phases", "reported", "fitting")
    },
    LAKE_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("b-tm", "-expanded", "transect"),
            ("calbuco-2015", "-ensenada", "huechulafquen"),
            ("mazama", "-blues", "kweo"),
            ("sakurajima-bunmei", "-kagoshima", "oiwata"),
        )
        for role in ("phases", "reported", "fitting")
    },
    TOKACHI_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("minoan", "-aegean", "poseidon"),
            ("shikotsu-1", "-terraces", "obihiro"),
            ("toya", "-terraces", "takanosu"),
            ("whakamaru-rangitawa", "", "wu"),
        )
        for role in ("phases", "reported", "fitting")
    },
    KODIAK_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("aira-osumi", "-outcrops", "basin"),
            ("calbuco-2015", "-field-review", "ensenada"),
            ("hudson-1991", "-magdalena", "ibanez"),
            ("kurile-lake-ko", "-baikovo", "lavrentyev"),
            ("mount-st-helens-1980", "-bilderback", "steward"),
            ("novarupta-1912", "-fenner", "rieger"),
            ("oldoinyo-lengai-2007", "-fieldmarks", "naiyobi"),
        )
        for role in ("phases", "reported", "fitting")
    },
    KAGOSHIMA_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("aniakchak-1931-t1", "-expanded", "field"),
            ("hudson-ho", "", "pollux"),
            ("kikai-akahoya", "-unit-a", "kagoshima"),
            ("mentolat-men1", "", "edita"),
            ("sakurajima-bunmei", "-expanded", "kagoshima"),
        )
        for role in ("phases", "reported", "fitting")
    },
    HESSE_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("laacher-see", "-nussbaumer", "hesse"),
            ("mazama", "-paulina", "blues"),
            ("monte-burney-mb2", "-stewart", "bahamondes"),
            ("reclus-r1", "-uribe", "hambre"),
            ("shikotsu-1", "-outcrops", "terraces"),
            ("sunset-crater-1085", "", "prairie"),
            ("toya", "-outcrops", "terraces"),
        )
        for role in ("phases", "reported", "fitting")
    } | {
        "data/audits/Laacher-See/second-review/archive-core-probes.json":
        "data/replay/laacher-see-pre-hesse-probes.json",
    },
    FENNER_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("aira-osumi", "-yamato", "outcrops"),
            ("cordon-caulle-2011", "-samore", "ruta215"),
            ("mount-st-helens-1980", "-cutler", "bilderback"),
            ("novarupta-1912", "-pike", "fenner"),
            ("ytt", "-marine", "unit2"),
        )
        for role in ("phases", "reported", "fitting")
    },
    BAIKOVO_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("hudson-1991", "-expanded", "magdalena"),
            ("oldoinyo-lengai-2007", "-sequence", "fieldmarks"),
            ("minoan", "-occurrence-review", "aegean"),
            ("kurile-lake-ko", "", "baikovo"),
        )
        for role in ("phases", "reported", "fitting")
    },
    IRPINIA_EDITION: {
        f"data/inputs/{slug}{suffix if role != 'phases' else ''}-{role}.csv":
        f"data/replay/{slug}-pre-{edition}-{role}.csv"
        for slug, suffix, edition in (
            ("mazama", "-expanded", "paulina"),
            ("novarupta-1912", "-expanded", "pike"),
            ("monte-burney-mb2", "", "stewart"),
            ("shikotsu-1", "-expanded", "outcrops"),
            ("toya", "-expanded", "outcrops"),
            ("vesuvius-pollena-472", "-di-vito-2024", "irpinia"),
            ("reclus-r1", "", "uribe"),
        )
        for role in ("phases", "reported", "fitting")
    },
    REPLAY_EDITION: PRIOR_SURVEYS,
    DRIFTWOOD_EDITION: {
        f"data/inputs/makushin-driftwood-{role}.csv":
        f"data/replay/makushin-driftwood-pre-lerner-{role}.csv"
        for role in ("phases", "reported", "fitting")
    },
}
PLATES = {
    path: checksum for checksum, path in (
        line.split("  ", 1) for line in Path(__file__).with_name("audit-plates.sha256").read_text().splitlines()
    )
}
REPLAY_PATHS = (
    *PLATES,
    "benchmarks/wrapped_angular", "data/replay", "data/eruptions",
    "data/audits/chaiten-2008/teo/PLAN.md", "comparisons/phase-fields",
)
WRAPPED = "wrapped-angular-covariance"
CAMPANIAN = frozenset((
    "wrapped-black-sea-201", "wrapped-northern-bounds-200", "wrapped-northern-flank-195",
    "wrapped-two-reach",
))


def plate_link(folder, name):
    """Keep the same audit link in a clean checkout and a restored workspace."""
    relative = Path(folder).relative_to(ROOT).as_posix()
    path = posixpath.normpath(posixpath.join(relative, name))
    if path not in PLATES:
        return name
    return f"https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/{REPLAY_EDITION}/{quote(path)}"


def plate_links(folder, text):
    return re.sub(r"(?<=\]\()[^()\s]+\.png(?=\))", lambda m: plate_link(folder, m[0]), text)


def is_archived(path):
    parts = PurePosixPath(path).parts
    return (len(parts) >= 4 and parts[0] == "eruptions" and parts[2] == "results"
            and (parts[3] == WRAPPED
                 or (parts[1] == "campanian-ignimbrite" and parts[3] in CAMPANIAN)))


def archive_url(path, *, raw=False, fragment=""):
    """Link to the immutable edition outside the live results tree."""
    if not is_archived(path):
        raise ValueError(f"Not a wrapped archive path: {path}")
    if raw:
        base = f"https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/{EDITION}"
    else:
        base = f"{REPOSITORY}/blob/{EDITION}"
    return f"{base}/{quote(str(path), safe='/')}" + (f"#{fragment}" if fragment else "")


def _cmd(repo, *args):
    return ("git", "--no-lazy-fetch", "--no-replace-objects", "-C", str(repo), *args)


def _git(repo, *args, payload=None, check=True):
    return subprocess.run(_cmd(repo, *args), input=payload, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, check=check)


@contextmanager
def _source(root, offline, revision):
    if _git(root, "cat-file", "-e", f"{revision}^{{tree}}", check=False).returncode == 0:
        yield root, False
        return
    if offline:
        raise FileNotFoundError(f"Wrapped archive revision {revision} is unavailable locally")
    # A shallow checkout needs the pinned tree and just the archived files.
    # Keep its refs, shallow state and object database outside the checkout.
    with tempfile.TemporaryDirectory(prefix="tephra-wrapped-archive-") as tmp:
        bare = Path(tmp)
        _git(bare, "init", "--bare", "--quiet")
        _git(bare, "remote", "add", "origin", REPOSITORY + ".git")
        _git(bare, "config", "remote.origin.promisor", "true")
        _git(bare, "config", "remote.origin.partialclonefilter", "blob:none")
        _git(bare, "fetch", "--quiet", "--depth=1", "--filter=blob:none", "--no-tags",
             "--no-write-fetch-head", "origin", revision)
        yield bare, True


def _entries(repo, revision, slugs):
    remap = SURVEY_PATHS.get(revision, {})
    folders = {EDITION: ("eruptions",), COMPARISON_EDITION: (f"comparisons/{WRAPPED}",),
               REPLAY_EDITION: REPLAY_PATHS}.get(revision, ())
    folders = (*folders, *remap)
    if not folders:
        raise ValueError(f"Unknown archive revision {revision}")
    listing = _git(repo, "ls-tree", "-r", "-z", revision, "--", *folders).stdout
    entries = {}
    for record in listing.split(b"\0"):
        if not record:
            continue
        info, path = record.decode().split("\t", 1)
        mode, kind, oid = info.split()
        if revision == EDITION and (not is_archived(path) or (slugs is not None and path.split("/")[1] not in slugs)):
            continue
        if mode not in {"100644", "100755"} or kind != "blob":
            raise ValueError(f"Unexpected archived file type for {path}")
        path = remap.get(path, path)
        if path in entries:
            raise ValueError(f"Duplicate archive destination for {path}")
        entries[path] = oid
    if not set(remap.values()) <= entries.keys():
        raise ValueError("Missing survey inputs in the historical revision")
    if not entries:
        raise ValueError("No wrapped archive files for the requested eruptions")
    return entries


def restore(*, root=ROOT, output=None, slugs=None, offline=False, comparisons=False):
    """Materialize only missing archived files. Existing fits are never replaced."""
    root = Path(root).resolve()
    output = Path(output).resolve() if output is not None else root
    slugs = set(slugs) if slugs is not None else None
    count = _restore_tree(root, output, offline, EDITION, slugs)
    if slugs is None or comparisons:
        for revision in SURVEY_PATHS:
            count += _restore_tree(root, output, offline, revision, None)
    if comparisons:
        count += _restore_tree(root, output, offline, COMPARISON_EDITION, None)
        if root == output == ROOT:
            _legacy_terrain(offline)
    return count


def _legacy_terrain(offline):
    # The frozen verifier hashes literal package paths. Only an explicit
    # historical replay needs those copies. Wheels always exclude them.
    from src.empirical_isopach.visualization.relief import ASSETS, REGIONAL_BYTES, tile_path

    for name in REGIONAL_BYTES:
        path = tile_path(name, offline=offline)
        target = ASSETS / name
        if path == target:
            continue
        with tempfile.NamedTemporaryFile(dir=ASSETS) as tmp:
            tmp.write(path.read_bytes())
            tmp.flush()
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                pass
            tile_path(name, offline=True)


def _restore_tree(root, output, offline, revision, slugs):
    with _source(root, offline, revision) as (repo, partial):
        all_entries = _entries(repo, revision, slugs)
        missing = {}
        for name, oid in all_entries.items():
            dst = output / name
            if dst.resolve() != dst:
                raise ValueError(f"Archive path escapes the output directory: {name}")
            if not dst.is_file():
                missing[name] = oid
            elif revision in SURVEY_PATHS:
                # The historical commands import Python from this tree. Require
                # the exact published Git blob on every reuse, even offline.
                data = dst.read_bytes()
                expected = sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
                if expected != oid:
                    raise ValueError(f"Local replay file differs from {revision}: {name}")
        if revision == REPLAY_EDITION and not PLATES.keys() <= all_entries.keys():
            raise ValueError("Missing review plates in the historical revision")
        if not missing:
            return 0
        if partial:
            oids = "\n".join(sorted(set(missing.values()))) + "\n"
            _git(repo, "fetch", "--quiet", "--no-tags", "--no-write-fetch-head",
                 "--stdin", "origin", payload=oids.encode("ascii"))
        # Pipe one verified Git object at a time, avoiding a second in-memory archive.
        with tempfile.TemporaryFile() as request:
            request.write("".join(f"{oid}\n" for oid in missing.values()).encode("ascii"))
            request.seek(0)
            with subprocess.Popen(_cmd(repo, "cat-file", "--batch"), stdin=request,
                                  stdout=subprocess.PIPE) as batch:
                for name, oid in missing.items():
                    header = batch.stdout.readline().decode("ascii").split()
                    if len(header) != 3 or header[:2] != [oid, "blob"]:
                        raise FileNotFoundError(f"Missing archive object {oid} for {name}")
                    size = int(header[2])
                    data = batch.stdout.read(size)
                    if len(data) != size or batch.stdout.read(1) != b"\n":
                        raise OSError(f"Incomplete archive object for {name}")
                    if name in PLATES and sha256(data).hexdigest() != PLATES[name]:
                        raise ValueError(f"Review plate differs from the release: {name}")
                    dst = output / name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=dst.parent) as tmp:
                        tmp.write(data)
                        tmp.flush()
                        try:
                            os.link(tmp.name, dst)
                        except FileExistsError:
                            if dst.is_symlink() or dst.read_bytes() != data:
                                raise ValueError(f"Archive path changed during restoration: {name}")
                if batch.wait():
                    raise RuntimeError("Wrapped archive replay failed")
        return len(missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="Restore only these eruption slugs")
    parser.add_argument("--output", type=Path, help="Workspace for the historical results; defaults to the checkout")
    parser.add_argument("--offline", action="store_true", help="Use local Git history only")
    parser.add_argument("--comparisons", action="store_true", help="Include legacy numerical test fixtures")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    count = restore(output=args.output, slugs=args.case, offline=args.offline, comparisons=args.comparisons)
    print(f"Restored {count} archived files")


if __name__ == "__main__":
    main()
