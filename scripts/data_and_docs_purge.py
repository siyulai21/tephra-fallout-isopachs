#!/usr/bin/env python3
"""Idempotent, scoped data & retired-methods purge script for GitHub Actions."""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import tarfile
from pathlib import Path

COPYRIGHTED_FOUR = [
    "data/sources/aira-osumi/osumi_thickness_text.docx",
    "data/sources/b-tm/costa2024-supplement.pdf",
    "data/sources/mazama/buckland2020.pdf",
    "data/sources/mazama/chadde1998.pdf",
]

EXTRA_FIVE_PAPERS = [
    "data/sources/mazama/buckland2022-esm1.docx",
    "data/sources/mazama/leidy1993.pdf",
    "data/sources/mazama/lemke1975.pdf",
    "data/sources/mazama/monteath2025.pdf",
    "data/sources/sakurajima-historical/Nishihara-Fig-S1.pdf",
]

RUNTIME_GRIDS = [
    "data/sources/novarupta-1912/relief.npz",
    "data/sources/spurr-1992/spurr-elevation.npy",
]

BORDERLINE_2MB = [
    "data/audits/aira-osumi/figures/fukushima-numbered.png",
]

HEAVY_DATA_BINARIES = [
    "data/sources/mazama/mullineaux1974.pdf",
    "data/sources/spurr-1992/usgs-ofr-01-370.pdf",
    "data/sources/mazama/crandell1967.pdf",
    "data/sources/spurr-1992/usgs-b2139-p082.png",
    "data/sources/mazama/usgs1995-workshop.pdf",
    "data/sources/salak-orange-tuff/figure-5.png",
    "data/audits/salak-orange-tuff/visual/figure-5-indexed.png",
    "data/sources/spurr-1992/tyonek-b6-1958.tif",
    "data/audits/mount-st-helens-1980/reinspection/figures/numbered-261.jpg",
    "data/audits/mount-st-helens-1980/reinspection/figures/numbered-244.jpg",
    "data/sources/fuji-holocene/plate-review/TA16/numbered.png",
    "data/sources/mount-st-helens-1980/reinspection/usgs-pp1397.pdf",
    "data/sources/hudson-1991/Streeter-F1.png",
    "data/audits/shikotsu-1/figures/oka-numbered.png",
    "data/sources/mocho-choshuenco/fontijn/s3-numbered.png",
    "data/audits/spurr-1992/plates/straight.png",
    "data/sources/mocho-choshuenco/liquine/figure-3-index.png",
    "data/audits/mount-st-helens-1980/reinspection/figures/numbered-355.jpg",
    "data/sources/fuji-holocene/plate-review/TA16/original.png",
    "data/audits/askja-1875/numbered.png",
    "data/audits/tajogaite-2021/figures/romero-cards.jpg",
]

# Strictly the 7 full retired-model .md files + 8 orphaned .png files.
# Existing ~200-byte archive-link stubs are intentionally excluded and double-guarded below.
RETIRED_METHODS_AND_PNGS = [
    "docs/methods/advective-settling.md",
    "docs/methods/log-radius-gp.md",
    "docs/methods/directional-thinning.md",
    "docs/methods/regional-overlap.md",
    "docs/methods/censored-gp.md",
    "docs/methods/dispersed-transport.md",
    "docs/methods/gaussian-overlap.md",
    "docs/methods/vesuvius-angular-reach.png",
    "docs/methods/vesuvius-log-radius.png",
    "docs/methods/gaussian-overlap.png",
    "docs/methods/gp-contour-turns.png",
    "docs/methods/regional-overlap.png",
    "docs/methods/regional-shapes.png",
    "docs/methods/nested-isopachs.png",
    "docs/methods/footprint-error.png",
]


def is_archive_stub(path: Path) -> bool:
    if path.suffix != ".md" or not path.is_file():
        return False
    if path.stat().st_size >= 1000:
        return False
    return "v0-legacy-docs-archive" in path.read_text(encoding="utf-8", errors="ignore")


def existing(paths: list[str], *, skip_stubs: bool = False) -> list[str]:
    out = []
    for rel in paths:
        p = Path(rel)
        if not p.is_file():
            continue
        if skip_stubs and is_archive_stub(p):
            print(f"SKIP_STUB: {rel}")
            continue
        out.append(rel)
    return out


def build_tar(tar_path: Path, files: list[str]) -> None:
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in files:
            tf.add(rel)


def ensure_release_and_upload(repo: str, tag: str, title: str, notes: str, asset: Path) -> None:
    view = subprocess.run(
        ["gh", "release", "view", tag, "--repo", repo],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if view.returncode != 0:
        subprocess.run(
            ["gh", "release", "create", tag, str(asset), "--repo", repo, "--title", title, "--notes", notes],
            check=True,
        )
    else:
        # Never pass --clobber so existing release assets are preserved untouched.
        subprocess.run(
            ["gh", "release", "upload", tag, str(asset), "--repo", repo],
            check=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--extra-five-papers", choices=["delete_only", "archive_and_delete", "keep"], default="delete_only")
    ap.add_argument("--keep-runtime-grids", action="store_true")
    ap.add_argument("--include-fukushima-2mb", action="store_true")
    args = ap.parse_args()

    delete_only = existing(COPYRIGHTED_FOUR)
    archive_data_candidates = list(HEAVY_DATA_BINARIES)
    if not args.keep_runtime_grids:
        archive_data_candidates += RUNTIME_GRIDS
    if args.include_fukushima_2mb:
        archive_data_candidates += BORDERLINE_2MB

    if args.extra_five_papers == "delete_only":
        delete_only += existing(EXTRA_FIVE_PAPERS)
    elif args.extra_five_papers == "archive_and_delete":
        archive_data_candidates += EXTRA_FIVE_PAPERS

    archive_data = existing(archive_data_candidates)
    archive_docs = existing(RETIRED_METHODS_AND_PNGS, skip_stubs=True)

    print(f"DELETE_ONLY ({len(delete_only)}):", delete_only)
    print(f"ARCHIVE_DATA ({len(archive_data)}):", archive_data)
    print(f"ARCHIVE_DOCS ({len(archive_docs)}):", archive_docs)

    all_to_remove = delete_only + archive_data + archive_docs
    if not all_to_remove:
        print("NOTHING_TO_DO: all scoped files are already cleaned up.")
        return 0

    if args.dry_run:
        print("DRY_RUN: no releases created and no files removed.")
        return 0

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if archive_data:
        tar_data = Path(f"/tmp/heavy-data-sources-archive-{ts}.tar.gz")
        build_tar(tar_data, archive_data)
        ensure_release_and_upload(
            args.repo,
            "v0-data-sources-archive",
            "Heavy Source Scans & Audit Binaries Archive (> 2 MB)",
            "Timestamped archive of >2 MB data/sources and data/audits binaries.",
            tar_data,
        )

    if archive_docs:
        tar_docs = Path(f"/tmp/retired-methods-and-pngs-{ts}.tar.gz")
        build_tar(tar_docs, archive_docs)
        ensure_release_and_upload(
            args.repo,
            "v0-legacy-docs-archive",
            "Legacy Research Work & Method Essays Archive (Dec 2026)",
            "Timestamped archive of retired model docs and orphaned PNGs.",
            tar_docs,
        )

    subprocess.run(["git", "rm", "-f", "--", *all_to_remove], check=True)
    print(f"REMOVED {len(all_to_remove)} files cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
