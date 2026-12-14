# Recover the paired transport experiment

The [design](design.md) fixes the original survey inputs. The [index](inputs.json) records the identities and native receipt digests of the 29 reference fits. The two candidate laws give 58 additional fits. One case in one mode is the unit of recovery. A later catalogue update must never silently replace an observation in this experiment.

## Inspect existing work

From the repository root use the [tested dependencies](../../../requirements-tested.txt). Set `work` to the parent directory of your existing run. In this layout `transport` contains the two candidate directories and `reference` contains the fixed historical edition.

```bash
work="$PWD/results/transport-trial"
python -m benchmarks.wrapped_angular.transport_status --run "$work/transport"
python -m benchmarks.wrapped_angular.transport_status --run "$work/transport" --reference "$work/reference" --json
```

The [reader](../../../benchmarks/wrapped_angular/transport_status.py) does not start, stop or overwrite jobs. On POSIX systems it attempts a shared nonblocking lock on the existing publication lock file and reports a competing writer as `writing`. Where this is unavailable it reports the lock as unknown. A missing file or an unlocked file cannot establish the state of a worker processing a queue. Check active jobs before launching anything.

A stale or malformed receipt fails verification. An interrupted working folder may contain a hidden temporary stage but no public receipt. Leave that evidence intact. A verified result matches the expected evidence, transport protocol, solver identity, inventory, native files and volume-method receipts. With a reference directory the reader also requires byte-identical reference manifests. `--require-complete` returns a failure status unless every requested slot verifies. Passing these checks says nothing about numerical convergence or scientific reliability. Preserve failures of the numerical checks in the paired comparison.

## Recreate the frozen inputs on another machine

These commands assume a checkout containing the full referenced commits. Use a **new** directory for the extracted snapshots.

```bash
root=$PWD
work="$root/results/transport-replay"
model=8d94fc059fb97d7c1b5330801848731edc29dcab
base=61df518fd05b28c0ea04cea0beaa04af0586c3d4
mkdir -p "$work"
mkdir "$work/engine" "$work/reference"
git archive "$model" src data | tar -xf - -C "$work/engine"
git archive "$base" eruptions data/datasets.json | tar -xf - -C "$work/reference"
git diff --exit-code "$base" "$model" -- data
export PYTHONPATH="$work/engine" MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(
  cd "$work/engine"
  python -c 'from src.empirical_isopach.models.wrapped_angular.report import engine_sha256 as h
assert h() == "f104a51ba67da750a11540bbcc0d5792bba14d3eff5cfaca8c2699b728581d29"'
)
```

The accelerated backend was added after this experiment was fixed. Use the engine above. In a checked, available slot, a single fit can be recovered as follows.

```bash
mode=normalized-transport
slug=mocho-enco
(
  cd "$work/engine"
  python -m src.empirical_isopach.cli fit "$slug" --transport "$mode" --resume \
    --output "$work/transport/$mode/$slug"
)
unset PYTHONPATH
python -m benchmarks.wrapped_angular.transport_status --run "$work/transport" --reference "$work/reference"
```

Keep `normalized-transport` and `tapered-advection` separate. Use the published [input index](inputs.json) for the remaining slugs. For the second command return to the current checkout's reader. The historical solver and current reader have different jobs. Save any anomalous case, its console output and the discrepancy before attempting a repair.
