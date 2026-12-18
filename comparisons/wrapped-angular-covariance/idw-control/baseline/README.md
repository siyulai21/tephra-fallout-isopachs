# Historical sources used after the catalogue changed

These seven files preserve exact bytes at [61df518f](https://github.com/siyulai21/tephra-fallout-isopachs/commit/61df518fd05b28c0ea04cea0beaa04af0586c3d4), including original gzip metadata. They occupy their original relative paths under this folder. The [manifest](../manifest.json) identifies the original 29 fitting tables, wrapped forecast products and registry by SHA-256.

- [Registry](data/datasets.json) for 29 surveys. Paths refer to the original repository. This is a historical copy, outside the active catalogue.
- [Report](eruptions/mount-st-helens-1980/results/wrapped-angular-covariance/report.json), [partitions](eruptions/mount-st-helens-1980/results/wrapped-angular-covariance/partitions.json) and [held-out predictions](eruptions/mount-st-helens-1980/results/wrapped-angular-covariance/heldout.csv.gz) for the 180-site St. Helens edition. Its [fitting input](../../../../data/inputs/mount-st-helens-1980-durant-2009-fitting.csv) remains in the field archive.
- [Report](eruptions/fuji-1707/results/wrapped-angular-covariance/report.json), [partitions](eruptions/fuji-1707/results/wrapped-angular-covariance/partitions.json) and [held-out predictions](eruptions/fuji-1707/results/wrapped-angular-covariance/heldout.csv.gz) for Fuji before the Speedway correction. The [original fit input](../../../../data/inputs/fuji-1707-unit-a-fitting.csv) records 4 cm.

The [replay](../README.md#reproduce) first checks bytes in the main repository, then this historical copy, then the original Git object if necessary. A new release can occupy the active results directory without replacing any held-out prediction in the historical comparison. The tests independently require the seven hashes while disabling Git lookup.

To recover the bundle in a full checkout from the repository root use

```sh
b=comparisons/wrapped-angular-covariance/idw-control/baseline
p=eruptions/mount-st-helens-1980/results/wrapped-angular-covariance
mkdir -p "$b/data" "$b/$p"
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 data/datasets.json \
    "$p/report.json" "$p/partitions.json" "$p/heldout.csv.gz" | tar -x -C "$b"
p=eruptions/fuji-1707/results/wrapped-angular-covariance
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 "$p/report.json" "$p/partitions.json" "$p/heldout.csv.gz" | tar -x -C "$b"
python -m benchmarks.wrapped_angular.idw_control --verify --check-pin
python -m pytest -q tests/test_idw_control.py
```
