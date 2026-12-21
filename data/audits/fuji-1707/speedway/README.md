# Fuji Speedway and the 1707 opening fall

**Adopt 3.5 cm once at HO-A-028.** On 18 December 2026 we corrected the opening Unit A reading at Fuji Speedway, maintaining all 69 stations, the reference vent, 27 archive probes and the seven validation splits. The [previous survey](../README.md) remains the source for all other decisions. [Current map and volumes](../../../../eruptions/fuji-1707/README.md) · [Reported data](../../../inputs/fuji-1707-unit-a-speedway-reported.csv) · [Fitting data](../../../inputs/fuji-1707-unit-a-speedway-fitting.csv) · [Localities](localities.csv) · [Receipt](provenance.json)

## One exposure, two publications

[Miyaji, Kanamaru, Kan’no, Yatabe and Mannen (March 2011)](https://nihon-u.repo.nii.ac.jp/records/2003942), p. 220 §2 and Fig. 1 F, locate the outcrop at 35.37754° N, 138.93058° E. This matches only SPEED in [Supplement 2](https://doi.org/10.1016/j.jvolgeores.2011.06.013). The [original label](../layer-table.csv) is `4kg/m^2`. The [survey-wide unit check](../README.md#why-the-unit-a-numbers-represent-centimetres) supports interpreting the numeral as centimetres.

We rechecked the [paper](https://nihon-u.repo.nii.ac.jp/record/2003942/files/046_P219.pdf) against the archived digest and read the right-hand thickness column of Table 2, p. 232. The basal **A is 3.5 cm**, with 1 cm of B above it. The separate 3.5 cm interval in C is higher in the section. Keep the A/B distinction despite a gradational contact. Both [measured axes in Magill et al.](../../fuji-hoei-revision/magill-review/README.md) agree with the more precise reading. They reuse the survey. The [Nihon review](../../fuji-hoei-revision/nihon-review/README.md) also checks the other surveyed positions and layer readings.

Only thickness and citation change in the two input rows. The [east sector](sector-support.csv) now has 39 observations reaching 4 cm, down from 40. HO-A-052 remains the farthest of them. [Site coverage](../coverage.csv) and [omitted localities](../archive-sites.json) are unchanged. The [wider survey search](../../fuji-hoei-revision/opening-candidate/README.md) adds potential stations and questions the two thickest assignments. The 67-, 93- and 98-site alternatives change other evidence as well. Keep those comparisons in development and [qualify the near-vent estimate](../../fuji-hoei-revision/opening-profiles/README.md).

## What changed in the reconstruction?

The control uses the [previous 4 cm input](../../../inputs/fuji-1707-unit-a-fitting.csv) with the same reference engine as the new fit. It reproduces the [earlier release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/03ab85fc0ffcedf40027d333d0c6ead04f1fcde5/eruptions/fuji-1707) at the precision below. Both map integrals use the same whole-Earth domain.

| Result | 4 cm | 3.5 cm |
|---|---:|---:|
| Integral of median grid (km³) | 0.243263 | 0.243579 |
| Independent annular quadrature (km³) | 0.243883 | 0.244200 |
| Geographic negative log score, equal blocks | 1.26624 | 1.25501 |
| Readings inside the geographic 50% intervals | 33/69 | 32/69 |
| Readings inside the geographic 95% intervals | 62/69 | 62/69 |

Compare like integrals. The difference between numerical rules exceeds the change from the correction. [Reversing the correction](wrapped-sensitivity.csv) recovers the old quadrature. The corrected result agrees with the [earlier sensitivity test](../wrapped-sensitivity.csv), whose input omitted the new citation.

The geographic score improves on average, although the held-out SPEED reading itself fits worse. Its forecast is unchanged when block 2 is withheld. Its cumulative probability falls from 0.3024 to 0.2232. Blocks 0 and 3 improve when SPEED is in training. The 18 distal tests repeat geographic block 3 exactly. The [distance controls](../../../../comparisons/wrapped-angular-covariance/idw-control/README.md) beat the wrapped bed in that band. None of these comparisons is fresh independent validation.

## Reading the figures

The [observation index](../../../../eruptions/fuji-1707/observations/README.md) includes all 69 sites. We checked the overview, near-vent locator and four detail plates. In [plate 4](../../../../eruptions/fuji-1707/observations/detail-04.png), row 26 shows the 3.5 cm measurement. We also checked the thickness–area curve and all three isopach views. The proximal, intermediate and wide frames show 17, 62 and 67 sites respectively. The two farthest sites lie outside the wide frame and remain in the fit. The 1 cm contour contains 66 sites. The small 64 cm ring around the vent has no room for a label and contains just row 38 (MK-4). Its assignment to A remains uncertain. Only page 9 changed in a raster comparison of all 31 [atlas](https://github.com/siyulai21/tephra-fallout-isopachs/releases/download/artifacts-latest/three-scale-atlas.pdf) pages with the previous edition.

## How stable is the upper limit?

The standard runs stopped at different numbers of draws per population. The conditional 97.5th percentile rose from 1.1562 (4,096 draws) to 1.2054 km³ (1,024 draws). In a follow-up [matched calculation](refinement.csv), the two estimates were 1.1562 and 1.1705 at 4,096 draws, then 1.1501 and 1.1508 at 16,384. At the last step the two simulation populations for the corrected fit gave 1.1659 and 1.1351. Their separation exceeds the difference between editions. The apparent increase in the standard endpoint is sensitive to sampling. Retain the standard interval for consistency and avoid attributing that increase to the measured bed.

## Replay

Use the [tested environment](../../../../requirements-tested.txt) and a new destination. The [source reader](../../../../benchmarks/fuji_speedway.py) replays both surveys from archived evidence. Omit `--verify` to rebuild the corrected inputs. The [maps and release workflow](../../../../docs/maintenance/README.md) also covers the atlas and catalogue.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.fuji_airfall --verify
python -m benchmarks.pacific_hoei_nihon --verify
python -m benchmarks.fuji_speedway --verify
python -m benchmarks.verify_sources --case fuji-1707
python -m benchmarks.wrapped_angular.verify --case fuji-1707
python -m benchmarks.wrapped_angular.idw_control --verify --published fuji-1707
python comparisons/wrapped-angular-covariance/idw-control/crosscheck.py --published fuji-1707
mkdir -p results
out=$(mktemp -d results/fuji-speedway.XXXXXX)
tephra-isopachs fit --model wrapped-angular-covariance data/inputs/fuji-1707-unit-a-fitting.csv --output "$out/control"
tephra-isopachs fit --model wrapped-angular-covariance fuji-1707 --output "$out/corrected"
python -m benchmarks.fuji_speedway --compare "$out/control" "$out/corrected" > "$out/refinement.csv"
```

Compare the table with [refinement.csv](refinement.csv) and the diagnostics with each packet's `report.json`, `partitions.json`, `heldout.csv.gz` and `deposit.json`. The two reference fits took about 50–55 seconds each on one thread here. The matched calculation took 17 seconds. To regenerate the five sensitivity alternatives alongside the reference, run `python -m benchmarks.wrapped_angular.survey_sensitivity fuji-1707 --principal "$out/corrected"`. This replaces the current sensitivity table.
