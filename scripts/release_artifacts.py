"""Restore the published fits and atlas without replacing local work."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("release-artifacts.sha256")
SOURCE = "f9da69d001011a9e3653ea4afd4e78e09833502c"
DOWNLOADS = "https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/"
ARCHIVE_RELEASE = DOWNLOADS + "atlas-contour-bands/"
RELEASE = DOWNLOADS + "atlas-fuji-nishifutatsuzuka-v2/"
# Each earlier posterior stays on its original release when the atlas gains a plate.
POSTERIORS = {
    "vesuvius-1631-posterior.npz": DOWNLOADS + "artifacts-vesuvius-1631/",
    "soufriere-st-vincent-2021-posterior.npz": DOWNLOADS + "artifacts-soufriere-st-vincent-2021/",
    "tambora-posterior.npz": DOWNLOADS + "artifacts-tambora-1815/",
}
ATLAS = "comparisons/three-scale-atlas.pdf"


def artifact_name(path):
    if path == ATLAS:
        return "three-scale-atlas.pdf"
    match = re.fullmatch(r"eruptions/([a-z0-9-]+)/results/wrapped-angular-covariance/posterior\.npz", path)
    if not match:
        raise ValueError(f"Unexpected release path {path}")
    return match[1] + "-posterior.npz"


def manifest():
    records = {}
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ")
        artifact_name(name)
        if not re.fullmatch("[0-9a-f]{64}", digest) or name in records:
            raise ValueError(f"Invalid release entry for {name}")
        records[name] = digest
    if ATLAS not in records or len(records) < 2:
        raise ValueError("Incomplete release manifest")
    return records


def _history(name):
    # A full clone normally has the original blob. Do not fetch other Git history.
    if not (ROOT / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "--no-lazy-fetch", "--no-replace-objects", "cat-file", "blob", f"{SOURCE}:{name}"],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError:
        return None
    return result.stdout if result.returncode == 0 else None


def _fetch(url, name):
    for delay in (0, 1, 3):
        if delay:
            time.sleep(delay)
        try:
            with urlopen(url, timeout=90) as response:
                return response.read(64 * 1024**2)
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code == 404:
                raise
            if delay == 3:
                raise RuntimeError(f"Could not restore {name}") from error


def _download(name, digest):
    try:
        asset = artifact_name(name)
        base = RELEASE if name == ATLAS else POSTERIORS.get(asset, DOWNLOADS + "artifacts-latest/")
        data = _fetch(base + asset, name)
    except HTTPError as error:
        if error.code != 404:
            raise
        reason = "missing"
    else:
        if sha256(data).hexdigest() == digest:
            return data
        reason = "SHA-256 mismatch"
    # The moving release may be newer than the checkout. The archived
    # revision is admissible only for the exact requested bytes.
    print(f"Release asset {reason}. Checking the pinned source for {name}", flush=True)
    base = "https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs"
    data = _fetch(f"{base}/{SOURCE}/{name}", name)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def _restore(name, digest, offline):
    target = ROOT / name
    if target.is_symlink() or target.resolve() != target:
        raise ValueError(f"Refusing redirected release path {name}")
    if target.exists():
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Local {name} differs from the release. Preserve it before restoring.")
        return
    data = _history(name)
    if data is None or sha256(data).hexdigest() != digest:
        if offline:
            raise FileNotFoundError(f"No matching local artifact {name}. Run python scripts/release_artifacts.py")
        data = _download(name, digest)
    # A concurrent restore or a local fit must never be overwritten.
    with tempfile.NamedTemporaryFile(dir=target.parent) as temp:
        temp.write(data)
        temp.flush()
        try:
            os.link(temp.name, target)
        except FileExistsError:
            if target.is_symlink() or sha256(target.read_bytes()).hexdigest() != digest:
                raise


def ensure_relief(*, offline=False):
    """Prefetch terrain for the source checkout and installed package cache."""
    from src.empirical_isopach.visualization import relief

    relief.verify_assets(offline=offline)
    return len(relief.REGIONAL_BYTES)


def ensure_artifacts(*, offline=False, case=None):
    """Restore and verify a single posterior or the complete publication."""
    records = manifest()
    if case is not None:
        name = f"eruptions/{case}/results/wrapped-angular-covariance/posterior.npz"
        if name not in records:
            raise ValueError(f"No published posterior for {case}")
        records = {name: records[name]}
    for name, digest in records.items():
        _restore(name, digest, offline)
    return len(records)


def render_atlas(records, destination, *, replacement=None):
    """Render only the primary plates, optionally substituting a new fit."""
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from scripts.publish_catalogue import folder_for
    from src.empirical_isopach.publication import LABELS, MODEL

    title = f"{LABELS[MODEL]} isopach atlas"
    with PdfPages(destination, metadata={"Title": title, "CreationDate": None, "ModDate": None}) as pdf:
        for record in records:
            folder = replacement[1] if replacement and record["slug"] == replacement[0] else folder_for(record)
            receipt = json.loads((folder / "deposit.json").read_text())
            outer, inner = receipt["outer_contour"], receipt["inner_contour"]
            caption = f"{outer['level_cm']:g} cm outer level covers {outer['inside']} of {outer['accepted_rows']} modeled records"
            if not outer["target_met"]:
                caption += " (below the 90% target)"
            if inner["level_cm"] is not None:
                noun = "record" if inner["inside"] == 1 else "records"
                caption += f"  ·  {inner['level_cm']:g} cm inner level contains the vent and {inner['inside']} modeled {noun}"
            raster = plt.imread(folder / "deposit.png")
            height, width = raster.shape[:2]
            page_height = height / 170 + 0.30
            margin = 0.30 / page_height
            fig = plt.figure(figsize=(width / 170, page_height))
            try:
                ax = fig.add_axes((0, margin, 1, 1 - margin))
                ax.imshow(raster, interpolation="none")
                ax.set_axis_off()
                fig.text(0.075, margin * 0.62, caption, fontsize=8, color="#203d47", va="center")
                pdf.savefig(fig)
            finally:
                plt.close(fig)


def build_case(slug, output):
    """Stage release assets and their review inputs. Atlas-only builds reuse published plates."""
    from src.empirical_isopach.core.catalog import datasets
    from src.empirical_isopach.core.audit import audited_data
    from src.empirical_isopach.core.numerics import using_numerics
    from src.empirical_isopach.publication.packet import identity, verified, verified_volumes
    from scripts.publish_catalogue import folder_for, read_reviews, reviewed_identity
    from scripts.upload_release_assets import digest

    records = sorted(datasets(), key=lambda r: r["slug"])
    atlas_only = slug == "atlas-only"
    if not atlas_only and (not re.fullmatch("[a-z0-9][a-z0-9-]*", slug)
                           or sum(r["slug"] == slug for r in records) != 1):
        raise ValueError("Expected one registered eruption or atlas-only")
    output.mkdir(parents=True, exist_ok=False)
    packet, assets = output / "packet", output / "assets"
    assets.mkdir()
    replacement = None
    if atlas_only:
        packet.mkdir()
    else:
        subprocess.run([sys.executable, "-m", "src.empirical_isopach.cli", "fit", slug,
                        "--numerics", "accelerated",
                        "--output", str(packet.resolve())], check=True, cwd=ROOT)
        replacement = (slug, packet)
    reviews = read_reviews(records)
    figures = {}
    for record in records:
        folder = packet if replacement and record["slug"] == slug else folder_for(record)
        _, meta = audited_data(record["path"])
        with using_numerics("accelerated"):
            if folder == packet:
                expected = identity(record["path"], meta, record["name"])
            else:
                expected = reviewed_identity(folder, record, meta, reviews[record["slug"]])
        if not verified(folder, expected) or not verified_volumes(folder, folder / "volume-methods"):
            raise ValueError(f"Invalid primary release for {record['slug']}")
        receipt = json.loads((folder / "deposit.json").read_bytes())
        checksum = digest(folder / "deposit.png")
        if receipt["presentation"] != record["presentation"] or checksum != receipt["figure_sha256"]:
            raise ValueError(f"Review the map for {record['slug']}")
        figures[record["slug"]] = checksum
    render_atlas(records, assets / "three-scale-atlas.pdf", replacement=replacement)
    if atlas_only:
        (packet / "atlas-figures.json").write_text(json.dumps(figures, indent=2) + "\n")
    manifest = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(assets.iterdir()))
    (assets / "SHA256SUMS").write_bytes(manifest.encode("ascii"))
    print(manifest, "Manifest SHA-256", digest(assets / "SHA256SUMS"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relief", action="store_true", help="Verify all terrain and cache regional grids only")
    parser.add_argument("--offline", action="store_true", help="Use only existing files and local Git history")
    parser.add_argument("--case", help="Restore only this eruption's posterior, for example b-tm")
    parser.add_argument("--build-case", help="Stage a fresh fit, or pass atlas-only to use the published figures")
    parser.add_argument("--output", type=Path, help="New directory for a build")
    args = parser.parse_args()
    if args.relief:
        if args.case or args.build_case or args.output:
            parser.error("Use --relief alone or with --offline")
        sys.path.insert(0, str(ROOT))
        print(f"Regional elevation archives verified: {ensure_relief(offline=args.offline)}")
        raise SystemExit
    if args.build_case is not None or args.output is not None:
        if not args.build_case or not args.output or args.offline or args.case:
            parser.error("Use --build-case SLUG --output NEW_DIRECTORY alone")
        build_case(args.build_case, args.output)
        raise SystemExit
    count = ensure_artifacts(offline=args.offline, case=args.case)
    print(f"Release files verified: {count}")
