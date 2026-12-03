# Replay wrapped angular covariance

From the repository root, install the package with its tested numerical dependencies. Limit BLAS to one thread per worker when fitting several independent eruptions concurrently.

```sh
tephra-isopachs global b-tm --geometry wrapped-angular-covariance --output results/millennium-wrapped
python -m benchmarks.wrapped_angular.verify
tephra-isopachs volumes ytt --fit eruptions/ytt/results/second-review-2026-11-28/wrapped-angular-covariance --output /tmp/ytt-volumes
python -m benchmarks.wrapped_angular.current_volumes
python -m benchmarks.wrapped_angular.distal_volume_check --output /tmp/volume-validation
python -m benchmarks.wrapped_angular.source_check --output /tmp/source-cutoffs.csv
python -m benchmarks.wrapped_angular.ytt_audit_sensitivity --output /tmp/ytt-audit-sensitivity.csv
python -m benchmarks.wrapped_angular.known --output /tmp/wrapped-known.csv
python -m benchmarks.wrapped_angular.known_volume_laws --output /tmp/wrapped-known-volume-laws.csv
python -m benchmarks.wrapped_angular.thickness_area --output /tmp/wrapped-thinning --draws
python -m pytest -q tests/test_wrapped_angular.py
```

The public runner refits all geographic blocks, populated compass quadrants and the buffered outer-distance holdout. It repeats the full fit with a three-harmonic spectrum. The verifier checks posterior and observation identities, input row membership, event scores, full-field site replays and all three map integrals. The original paired study used the pinned input editions at commit `49aaaa448ec2e9ab8f017873a4aba62190ce71fa`. Rerun the existing global families with their own entry points to obtain new comparator fits on a later edition.

The synthetic benchmark fits only the frozen observation rows. It opens the independent known-truth field after fitting, evaluates complete coefficient draws on two signed global quadratures, then reports volume coverage, intersection over union and latent coverage. The thickness–area benchmark reads the signed cumulative areas and in-contour volumes, then refits every admissible segment count, the power law and the Weibull. It reports unsupported ranks and divergent tails. [Scientific results and checks](../../comparisons/wrapped-angular-covariance/evidence.md)

## Updating the geographic controls

The original nine-case comparison is immutable. The updated comparison replaces only its 46-site Toba folds. The registered 109-site CSV, the four training and held-out row sets, every selected posterior and all site scores are recorded in the new comparison.

The separate within-hull regional comparison is reproducible with `python -m benchmarks.regional --dataset ytt --skip-synthetic --output WORK/regional`. Its summary and held-out rows are published alongside the global controls.

The directional controls use `multiscale.validation.run_partition` with `kind="geographic"`, `fold=0..3` and `power=8`. Put their native folders under `WORK/directional/`. Use `python -m benchmarks.nested_growth_production ytt fold-N --fits WORK/nested` for nested footprints. The reader accepts independent fold roots named `WORK/nested-part-N` as well. Preserve the successive attempts. The first production fit that passes the prescribed checks determines the selected nested posterior.

Download the spherical sampling artifacts into `WORK/spherical/posteriors`. The Actions workers used NumPy 2.4.6 and pyproj 3.7.2. The exact projected training-array checksum must match in the scoring environment. Score the saved draws with the same bearing and finite-spread mixture used in the native principal fit. Then combine the estimates with the directional and nested controls in their native environment. [Sampling run and immutable input revision](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/46208818624)

```sh
python -m benchmarks.wrapped_angular.current_validation --work WORK --spherical-only
python -m benchmarks.wrapped_angular.current_validation --work WORK
python -m benchmarks.wrapped_angular.source_crossings --case ytt --level 256 --max-radius 105 --output /tmp/toba-source.csv
```

For the current Toba visual comparison, run the full directional partition, the full nested production fit and the spherical baseline on the 109-site edition. Use the spherical sampling projection to generate its map. Each native fit supplies the median field on matching physical windows. The final command verifies the full grids, copies the fit diagnostics and renders the plate.

```sh
python -m benchmarks.wrapped_angular.ytt_controls_map --work WORK --family directional
python -m benchmarks.wrapped_angular.ytt_controls_map --work WORK --family nested-isopachs
python -m benchmarks.wrapped_angular.ytt_controls_map --work WORK --family spherical-mixture
python -m benchmarks.wrapped_angular.ytt_controls_map --work WORK
```

## Replaying the source-continuation comparison

Use the registered rows for twelve eruptions and the signed 0.1 cm Lake Malawi edition in the study for YTT. Reuse the native packets for the four targeted or re-audited fits. The study command independently fits each other eruption and each buffered training fold. The map windows and levels come from the preceding publication.

```sh
work=/tmp/wrapped-source-replay
study=comparisons/wrapped-angular-covariance/source-continuation
for case in aso-4 b-tm campanian-ignimbrite ilopango-tbj laacher-see mazama minoan pinatubo-1991-layer-c sakurajima-anei sakurajima-bunmei sakurajima-satsuma tambora ytt; do
  python -m benchmarks.wrapped_angular.source_continuation "$case" original --output "$work"
  case "$case" in
    pinatubo-1991-layer-c|sakurajima-bunmei|sakurajima-anei|ytt)
      python -m benchmarks.wrapped_angular.source_continuation "$case" upwind-continuation --output "$work" --native "eruptions/$case/results/wrapped-source-continuation" ;;
    *)
      python -m benchmarks.wrapped_angular.source_continuation "$case" upwind-continuation --output "$work" ;;
  esac
done
python -m benchmarks.wrapped_angular.continuation_scores --work "$work" --output "$work/evaluation"
python -m benchmarks.wrapped_angular.continuation_atlas --work "$work" --output "$work/maps" --pdf "$work/thirteen-eruptions.pdf"
python -m benchmarks.wrapped_angular.continuation_detail --work "$work" --output "$work/target-contours.png"
python -m benchmarks.wrapped_angular.known --continuation upwind-continuation --output "$work/known-volume.csv"
python -m benchmarks.wrapped_angular.continuation_numerics --output "$work/fold-numerics.csv"
python -m benchmarks.wrapped_angular.verify_continuation
```

The four recent directional, spherical and nested controls are read from Git revision `de84842fbcd3ba473407c97f0c151c9409557097`. Fetch that revision first in a shallow clone. The unchanged eight surveys reuse the signed historical event scores. To reproduce the five-family comparison on the earlier 2 cm Malawi edition, export its 109-row file and refit the revised wrapped model on its four geographic deletions.

```sh
git show f4168ee6271659e5e0d8ee8651addf54fbabfe0a:data/eruptions/YTT_second_review_minimum_fit.csv > "$work/ytt-malawi-2cm.csv"
python -m benchmarks.wrapped_angular.continuation_scores --preceding-ytt "$work/ytt-malawi-2cm.csv" --output "$work/evaluation"
```

For a fresh native packet, run the public command with a registered case or the signed study input. It writes the posterior, held-out site forecasts, contour decisions, whole-Earth integrals and thickness–√area curves together.

```sh
tephra-isopachs global sakurajima-anei --geometry wrapped-angular-covariance --wrapped-continuation upwind-continuation --output "$work/anei-native"
tephra-isopachs global "$study/inputs/YTT_second_review_minimum_fit.csv" --geometry wrapped-angular-covariance --wrapped-continuation upwind-continuation --output "$work/ytt-native"
python -m benchmarks.wrapped_angular.continuation_sections sakurajima-anei --label revised --posterior "$work/anei-native/posterior.npz" --output "$work/anei-sections.csv"
```

The [all-bearing continuation study](../../comparisons/wrapped-angular-covariance/crosswind/README.md) includes the An-ei meridian test, all thirteen paired survey fields, the current European and YTT peer deletions and both European archive omission tests. Rebuild its geographic scores with `python -m benchmarks.wrapped_angular.crosswind_evaluation` and replay the deposited records with `python -m benchmarks.wrapped_angular.verify_crosswind`.
