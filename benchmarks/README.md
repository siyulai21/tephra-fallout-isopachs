# Reproduce the current evidence

Run from the repository root with `.[test]` installed. The [publication tools](../scripts/README.md#publish-the-reviewed-reconstructions) check Steered Phase Shapes. The wrapped replay and research-status checks retain the earlier model’s own evidence and warnings.

For standalone historical commands, run `python -m scripts.wrapped_archive --comparisons` first. The source verifier and pytest restore the archived code and inputs automatically. These ignored files come from the last compatible [replay revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/15ddfac177b02ea5a233d791fbbda6ffe7fff860). The original Lago Teo plan accompanies its two frozen survey controls. To inspect the old model scores use the pinned links in the [comparison index](../comparisons/README.md).

The [legacy release](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-archive) preserves historical studies. The [last comparison tree](https://github.com/siyulai21/tephra-fallout-isopachs/tree/e089e855ebfebc36828be804f9df4eeaeec69ff4/comparisons/wrapped-angular-covariance) includes later documentation fixes. Tests and source replay restore the signed comparison fixtures to an ignored directory. To prepare them manually from full local history, run `python -m scripts.wrapped_archive --offline --comparisons`. Shallow clones can omit `--offline`. Older one-off commands run at the [pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5a3f69f0288d586536c63357e11900b2c3789a7a/benchmarks).

Keep the two terrain grids in `data/sources` available for live verification. The [Spurr geodesy checks](spurr_1992_geodesy.py) read `spurr-elevation.npy` and [Novarupta terrain](novarupta_terrain.py) reads `relief.npz`. Both supply [principal input maps](principal_input_geography.py).

```sh
python -m pytest -q
python scripts/check_repository_navigation.py
python -m benchmarks.verify_sources
python -m scripts.publish_catalogue --verify
python -m scripts.build_catalogue --verify
python -m benchmarks.wrapped_angular.verify
python -m benchmarks.wrapped_angular.field_validation --verify
python -S -m benchmarks.wrapped_angular.coverage_weights --verify
python -m benchmarks.wrapped_angular.survey_extent --verify
python -m benchmarks.research_status --verify
```

The source replay checks cover the reported inputs, bounds and field decisions. Use `python -m benchmarks.verify_sources --list` for the exact commands. Select a case with `--case SLUG`. This includes shared source checks and verifies the catalogue-wide minimum policy. The wrapped replay checks portable fits, maps, partitions, recorded forecasts and volume estimates. [Wrapped checks and rebuild commands](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/README.md) · [Publication workflow](../docs/maintenance/README.md) · [Research priorities and recovery](../docs/research/README.md)

The [source audits](../data/audits/README.md) also include commands that rebuild files. Check the edition and arguments before running a builder on existing outputs.

For the Aira and Shikotsu additions, replay the native GIS points, field records, map registration and spatial coverage with `python -m benchmarks.japanese_caldera_airfall --verify`. Rebuild the numbered source plates with `python -m benchmarks.japanese_caldera_maps`. Run `python -m benchmarks.wrapped_angular.japanese_caldera_sensitivity SLUG` to repeat the five field-interpretation fits for either eruption. [Ōsumi decisions](../data/audits/aira-osumi/README.md) · [Spfa-1 decisions](../data/audits/shikotsu-1/README.md)

For Cordón Caulle and Tōya, replay the published section and GIS tables, original observations, station positions and accepted inputs with `python -m benchmarks.toya_caulle_airfall --verify`. The optional `--station-maps` flag redraws the MD179 station evidence. Refit the field alternatives with `python -m benchmarks.wrapped_angular.toya_caulle_sensitivity` or check the saved scenario identities and numerical diagnostics with `--verify`. [Cordón Caulle field audit](../data/audits/cordon-caulle-2011/README.md) · [Tōya field audit](../data/audits/toya/README.md)

## Fixed-edition checks

Use a clone with the cited revisions in its history. Each study includes commands to extract its own evidence under `results/`. Keep the fixed comparison separate from tests that use the live registry.

- [Separate the exponential tail from beds thinner than 1 cm on the same maps](../comparisons/novarupta-1912/EXPONENTIAL.md#calculation-and-checks)
- [Compare rain corrections, near-vent observations and outer predictions for El Reventador](../data/audits/reventador-2002/DISTAL.md#reproduction)
- [Recheck Cotopaxi section links and the two transects](../data/audits/cotopaxi/README.md#replay)
- [Check Novarupta’s three additive thickness fields, sector exclusions and integration over unknown shares](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/comparisons/phase-fields/novarupta/README.md#reproduce)
- [Compare Novarupta layer integrals, coherent draws and survey omissions](../comparisons/novarupta-1912/README.md#reproduce-the-comparison)
- [Reconstruct geographic partitions and refit the Hudson clusters](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/field/README.md#reproduce), [check shared locations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/overlap/README.md#reproduce) and [classify each measured forecast by its training geometry](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/extrapolation/README.md#reproduce).
- [Test spatial quadrature on analytic contours and circular-lens overlaps](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/resolution/README.md#verification-and-replay).
- [Reproduce the upper-tail diagnostics](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/enco-tail/reproduce.md), including separate checks of sampling, spatial integration and mixture screening.

For all-site sensitivity studies, record the actual mode of each survey with `effective_mode(data.xy, latitude)` in [the packet module](../src/empirical_isopach/models/wrapped_angular/packet.py). Pass that value to `protocol` when checking a signed reference fit. The local-direction adjustment falls back to the polar representation when a survey lacks two independent directions near the vent. A changed set of observations can change the mode.

## Replaying the twelve additional surveys

Use the local sources and registrations to reconstruct the decisions before checking the sensitivity inputs.

```sh
python -m benchmarks.askja_airfall --verify
python -m benchmarks.chichon_airfall --verify
python -m benchmarks.fuji_airfall --verify
python -m benchmarks.fuji_speedway --verify
python -m benchmarks.helens_airfall --verify
python -m benchmarks.helens_reinspection --verify --figures
python -m benchmarks.helens_davis
python -m benchmarks.helens_loading --verify
python -m benchmarks.helens_montana --verify --figures
python -m benchmarks.helens_wood --verify --figures --fit
python -m benchmarks.hudson_airfall --verify
python -m benchmarks.kikai_airfall --verify
python -m benchmarks.mediterranean_airfall --verify
python -m benchmarks.nz_airfall --verify
python -m benchmarks.fontijn_airfall --verify
python -m benchmarks.liquine_registration --verify
python -m benchmarks.mocho_airfall --verify
python -m benchmarks.wrapped_angular.survey_sensitivity --verify
```

The [sensitivity definitions](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/survey_sensitivity.py) identify the exact rows, alternative interpretations and fixed prediction sites. Verification reconstructs every variant input and checks its hash and numerical diagnostics. To repeat the fits, omit `--verify` and provide a case slug. For an existing signed reference fit, the following command reuses the checked posterior and its whole-Earth quadrature and refits each alternative.

```sh
python -m benchmarks.wrapped_angular.survey_sensitivity askja-1875 \
    --principal eruptions/askja-1875/results/wrapped-angular-covariance
```

These CSVs contain integrals of the pointwise 25th, 50th and 75th percentiles from the independent quadrature in `earth-integrals.json`. The case tables use the published grid integrals in `deposit.json`. Small differences reflect the integration rules. The last location in each list defines a fixed geodesic. Reach is the farthest 5 km sample at or above the stated thickness, with zero when no positive-distance sample qualifies. The observation plates retain field qualifiers. A reported minimum enters the fit and the modeled map at its endpoint and is scored as a one-sided event on held-out folds.
