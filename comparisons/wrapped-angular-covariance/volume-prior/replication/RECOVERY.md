# Replay one independent stream or verify a complete study

The [design](DESIGN.md) and [original generator](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a47853d060e0523dec5dffb6d23d307efe79fb08) fix the independent streams. The later selector and recovery checks leave the seeds, sampling, likelihood, integration and comparison set unchanged. Each fresh draw belongs to one of 24 predeclared blocks of 16,384. A short session can handle one block. All blocks remain necessary for the planned comparison.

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
