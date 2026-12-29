"""Hydrate the regional terrain cache and verify its signed inventory."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Imported by the pinned field-validation catalogue for historical citations.
ARCHIVE_RELEASE = "https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/atlas-contour-bands/"


def ensure_relief(*, offline=False):
    """Prefetch terrain for the source checkout and installed package cache."""
    from src.empirical_isopach.visualization import relief

    relief.verify_assets(offline=offline)
    return len(relief.REGIONAL_BYTES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relief", required=True, action="store_true", help="Verify all regional DEM tiles")
    parser.add_argument("--offline", action="store_true", help="Require already available tiles")
    args = parser.parse_args()
    print(f"Verified {ensure_relief(offline=args.offline)} regional grids")
