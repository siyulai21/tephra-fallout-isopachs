# Repeat or resume a detection-limit comparison

Use the [fixed design](PLAN.md) and [calculation](../../../../../benchmarks/wrapped_angular/volume_reporting_study.py). This study generates fresh errors on three exposed geometries. Never read the trials directory to supply a measurement, model or fitted outcome. Record the tested revision and use an isolated scratch path. No network service, GPU or external job runner is needed.

## Test the calculation

From the project root with [scientific dependencies](../../../../../requirements-tested.txt) set one numerical thread per process.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_volume_reporting.py
python -m benchmarks.wrapped_angular.volume_reporting_study --profiles
```

The profile command recomputes 108 fixed cases without drawing a noisy survey. The tests cover likelihood direction, exact threshold ties, omitted tails, label symmetry, directional counts, uncertainty and damaged or incomplete units. Check the archived inputs first if a guard fails.

## Budget one or more complete blocks

```sh
w=results/reporting-replication
python -m benchmarks.wrapped_angular.volume_reporting_study --work "$w/units" --limit 1
python -m benchmarks.wrapped_angular.volume_reporting_study --work "$w/units" --limit 0
```

The first command adds at most one missing block. The second verifies the completed subset without adding any. Both compare the noiseless profiles. For a longer allocation change the first limit, up to 192. Checkpoints are additive, in the order of the three layouts and their 64 zero-indexed batches. Retain `inputs.json` together with all closed `layout-batch.json` files. File names beginning with a dot are temporary and never count as evidence. Do not share a writable working directory with other runs. In a different numerical environment, keep the original directory intact and start a separate repeat.

The receipt fixes script hashes, versions of Python, NumPy and SciPy, ordered geometry and the analytic study. Each completed block holds both truths, all rules and masks, diagnostics, report totals, a hash of the unscaled standard-normal array (row-major little-endian binary64), and the decisions. A block is written only after its checks. A failed block warrants a documented diagnosis before retrying with the same seed.

## Assemble and audit

Complete all remaining blocks and check the output in a separate directory.

```sh
python -m benchmarks.wrapped_angular.volume_reporting_study --work "$w/units" --limit 192 --output "$w/study"
python -m benchmarks.wrapped_angular.volume_reporting_study --verify "$w/study"
```

`blocks.jsonl` retains the immutable envelopes. Within each truth, `wrong` is the Base64 encoding of the strict-decision error bits. Read bytes most significant bit first in the receipt's condition order, 1,024 survey bits per condition. The sparse `ties` and `unresolved` lists use zero-based offsets in this flattened array. For truth 1 a tie goes to shape 0 and sets the nominal error bit. All unresolved bits are free in the conservative count bounds regardless of the nominal choice. The order of the bits preserves paired contrasts. A packet with a repeated noise hash, a missing condition, an invalid tie or a different generator block fails verification.

The archive verifier regenerates the noise hashes, checks block identities, reconstructs paired counts and intervals, and compares all derived bytes. It does not repeat the likelihood integrations. A full calculation should use a fresh directory. Compare every decision and the numerical checks, separating floating-point variation from disagreements in classification or interpretation. The nominal geometric layouts and their uncertainties remain those of the [original study](../README.md).
