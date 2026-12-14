# Replay one independent stream or verify a complete study

The [design](DESIGN.md) and [original generator](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a47853d060e0523dec5dffb6d23d307efe79fb08) fix the independent streams. The later selector and recovery checks leave the seeds, sampling, likelihood, integration and comparison set unchanged. Each fresh draw belongs to one of 24 predeclared blocks of 16,384. A short session can handle one block. All blocks remain necessary for the planned comparison.

## Verify the released results

The [completed study](README.md) is available in a source checkout. From its repository root, use the following levels of verification.

1. **Read-only, standard library.** Run `python -IS benchmarks/wrapped_angular/volume_records.py`. Expect 24 fresh streams, 27 model records and 189 interval decisions. Check the two above, 24 below and one unresolved at 100 km³. This independent check verifies input and archive identities, shared proposal use, recorded margins, pool arithmetic including underflows, table consistency and decision logic. It does not evaluate a model.
2. **Numerical replay.** In the pilot environment use the commands below. The second line regenerates the label choices, normal variates and stored scalar conditionals. It omits spatial integration. The third regenerates all 27 [model records](models/) from scalar draws, including every interval and test margin, and compares all four CSV tables. For a short session add `--only enco-local-direction-reference` to the third command. This skips the other 26 variants and the combined tables. Cross-platform differences in the underlying math libraries can fail exact replay.
3. **Complete regeneration.** Use the [fresh destination](#before-computing) and [fixed blocks](#pick-a-fixed-unit) below. A full check includes comparing the regenerated integration arrays. Never write to the release.

```sh
study=comparisons/wrapped-angular-covariance/volume-prior/replication
python -m benchmarks.wrapped_angular.volume_replication --output "$study/draws" --verify --conditionals
python -m benchmarks.wrapped_angular.volume_uncertainty --verify
python -m pytest -q tests/test_volume_records.py tests/test_volume_uncertainty.py
```

To run the last stage elsewhere after verifying the 24 pairs, set `work` to their directory and `out` to an empty directory. The first command writes one JSON per comparison and the four combined tables. It can reuse a saved comparison with the expected input identifiers. The second recomputes each result before checking. For an interrupted JSON or altered record preserve the file separately and start a fresh output directory. The last command redraws the published figure using the released tables.

```sh
out=$(mktemp -d)
python -m benchmarks.wrapped_angular.volume_uncertainty --draws "$work" --output "$out"
python -m benchmarks.wrapped_angular.volume_uncertainty --draws "$work" --output "$out" --verify
for f in estimates sensitivity intervals comparisons
do
    cmp "$out/$f.csv" "$study/$f.csv" || exit 1
done
python -m benchmarks.wrapped_angular.volume_interval_plot --output "$out/enco-intervals.png"
```

Exact publication comparisons use one BLAS thread. The two numerical implementations agree to the [fixed tolerance](DESIGN.md#checks) on the archived draws. Agreement between estimates does not independently certify the test inversion. The [finite examples](../../../../tests/test_volume_betting.py) check the expectation and inversion logic on smaller problems.

## Before computing

Check for a newer result or a review that already contains the blocks. For a new replay use the [pilot environment](../REPLAY.md) and one quiet destination. Check ownership and space. Use one writer per directory. Never work in a published archive. Retain both files of each completed pair together, with their source revision. Do not rely on private scratch existing for the next session. These development files are distinct from the [protected forecast study](../../calibration/RUNS.md).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -q tests/test_volume_replication.py tests/test_volume_betting.py
work=$(mktemp -d)
python -m benchmarks.wrapped_angular.volume_replication --output "$work" --check-only
```

Every invocation starts by reconstructing the 27 pilot estimates with the second implementation, retaining their discrepancies in `pilot_replay.csv`. Verification reads this file without creating it. If the pilot comparison fails, investigate the revisions and input bytes before touching a fresh stream.

## Pick a fixed unit

Use `--only` with one of `enco-local-direction`, `enco-tapered-advection`, `pollena-local-direction`, `pollena-tapered-advection`, `caulle-local-direction` or `caulle-tapered-advection`. Use `--stream` with 0, 1, 2 or 3. Omitting the stream runs the four blocks for that shape. For example, in the same shell and fresh destination as above,

```sh
python -m benchmarks.wrapped_angular.volume_replication --output "$work" --only enco-local-direction --stream 1
python -m benchmarks.wrapped_angular.volume_replication --output "$work" --only enco-local-direction --stream 1 --verify
```

The NPZ is written before its JSON receipt. A partial file, unpaired archive, changed hash or invalid receipt blocks reuse. Preserve the questionable bytes, investigate them and regenerate that unit in a fresh directory. Byte-identical duplicates can represent one block. Reconcile differences from the generator before using either. A resume verifies existing pairs and generates only missing ones. An interruption can leave both files present with an incomplete receipt.

## Finish the roster

```sh
python -m benchmarks.wrapped_angular.volume_replication --output "$work"
python -m benchmarks.wrapped_angular.volume_replication --output "$work" --verify
```

Verification checks file identity, input, seed, dimension, labels, finite arrays, refinement flags, precision and plateau diagnostics. It regenerates the proposal probabilities and the original and fresh label sequences. Exact replay checks can expose a different environment. Investigate any failure before interpretation. Matching these checks alone cannot independently recover field coefficients or prove spatial accuracy. For a complete reproduction generate a second set from scratch and compare the underlying arrays, including the coarse and final integrals.

Keep the pilot separate and report every combination, including failures. No single-stream result can answer the question about simultaneous uncertainty.
