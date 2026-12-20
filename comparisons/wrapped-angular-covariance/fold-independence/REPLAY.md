# Replaying the held-out report challenge

[Results and limits](README.md) · [Direct calculation](../../../benchmarks/wrapped_angular/holdout_challenge.py) · [Independent geometry](../../../benchmarks/wrapped_angular/holdout_support.py) · [Reduction](../../../benchmarks/wrapped_angular/holdout_results.py) · [Comparison](../../../benchmarks/wrapped_angular/holdout_portability.py)

All commands assume the root of the study checkout and the same input edition. No original field data need to be downloaded. Record the full Git revision. The [first plan](https://github.com/siyulai21/tephra-fallout-isopachs/commit/44eba16a042de78f2c9918e0b94dc0ae0d5e2c35) preceded the [direct scripts](https://github.com/siyulai21/tephra-fallout-isopachs/commit/d67ce8850e35fcda19e6349fea3a5d5ebfc80b60). The [collective design](https://github.com/siyulai21/tephra-fallout-isopachs/commit/b48dce9dcc4922a84c77d00cc72bd7b9f7ea3178) came during that experiment. The [portable comparison](https://github.com/siyulai21/tephra-fallout-isopachs/commit/2009b72d15dae878b191cbd0c98dcda41e62f288) followed the first census and preceded repetition of the perturbations on the second installation. These tests diagnose a known rule in a historical catalogue.

For the two checks below use [03ab85fc](https://github.com/siyulai21/tephra-fallout-isopachs/tree/03ab85fc0ffcedf40027d333d0c6ead04f1fcde5). Both replay there with the original registry and all 31 sets of partitions. The later [Speedway correction](../../../data/audits/fuji-1707/speedway/README.md) changes the registry and Fuji partition digest even though the membership is identical. The `--tambora` example works there without Git. In the current catalogue it reads the [historical partitions from Git](../idw-control/README.md#reproduce) and checks their original digest. The test suite independently rebuilds all nine ordered splits from the supplied input even in a shallow checkout.

## Read the saved evidence

~~~bash
python -IS benchmarks/wrapped_angular/holdout_receipts.py
python -S -m benchmarks.wrapped_angular.holdout_portability
~~~

The [first check](../../../benchmarks/wrapped_angular/holdout_receipts.py) reads the hashes, sealed responses and released files without the scientific packages. It reconstructs the survey, design and collective tables, including the one unsupported nonempty test. Expect 4,231 reports, 12,693 interventions, 262 available blocks and 9,408 supported report entries. For a [historical handover](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/SHORT.md) use only the first command with `--tambora`. It follows one stress case through the archived splits and the identified CSV lines. The second command checks the two complete histories. Neither command repeats the partition calculations.

The first challenge stored two validation module digests under the same basename. Both were checked against distinct constants before the experiment. Only the core value survives under `validation.py` in each sealed file. The [reduction](evidence.json) identifies both modules by full path and rechecks both hashes. A per-survey record alone is incomplete provenance. Keep the code, protocol, reduction and version information together.

## Recompute in a matching checkout

Use the scientific package from this checkout. See [environment details](PORTABILITY.md) for the two installations. Keep the command shell open for a given run or record the absolute working directory as private state. The code checks for a fixed registry and source digests. After a catalogue or implementation change, use the historical checkout for an exact replay. Routine unit tests check the paired records, counts, Tambora example and manufactured cases. The explicit commands above also require the original 31-case registry, implementation and released partitions. Keep those strict checks at the historical edition when adding a survey.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=comparisons/wrapped-angular-covariance/fold-independence
python -m pytest -q tests/test_holdout_response.py
python -m benchmarks.wrapped_angular.holdout_challenge --output "$study/cases" --verify
python -m benchmarks.wrapped_angular.holdout_results
~~~

These last two commands require the first installation to reproduce the complete input identities. For the second use `"$study/python311/cases"` with `--verify`. Put any new reductions in a fresh directory, as below. The independent check reconstructs a spacing proposal, recursively divides coordinate pairs, tests triangles separately from matrix rank, recalculates distances and rebuilds linked exclusions by original line number. It shares the audited projected positions, the linkage specification and the geodetic library with the direct calculation. It cannot check vent choice, site identity or the correctness of the projection itself.

## Run all perturbations

~~~bash
work=$(mktemp -d)
printf '%s\n' "$work"
python -m benchmarks.wrapped_angular.holdout_challenge --output "$work/cases" --run
python -m benchmarks.wrapped_angular.holdout_challenge --output "$work/cases" --verify
python -m benchmarks.wrapped_angular.holdout_results --cases "$work/cases" --write-new "$work/reduction"
python -S -m benchmarks.wrapped_angular.holdout_portability --cases "$work/cases" --results "$work/reduction" --compare-only
~~~

The first direct census took 43 minutes on a shared worker. A smaller session can append `--survey tambora` to the direct run and verification. The unit of recovery is a complete survey. Reissue the direct run with the **same** working directory and unchanged environment to resume. A valid file is checked and reused. An unfinished survey is run afresh. If a seal fails, preserve the evidence and investigate. Use a separate directory for a second environment or a new source version. The reduction requires all 31 surveys and a new destination. Its independent geometry and stress check take much less time than the full direct census.

For the first exact replay compare the 31 case files and four reduction outputs byte for byte against [the original results](README.md). For the second use [its records](python311/evidence.json). The comparison mode checks every direct event, group and change of membership. It allows only a buffer length difference up to 10⁻⁹ km, reports the largest discrepancy and verifies all inputs to that comparison. To save a new distance table, replace `--compare-only` with `--write-new "$work/distances.csv"`. Never use that tolerance to decide which side of the threshold a site lies on. Inspect even a single membership discrepancy before using conclusions on another system.
