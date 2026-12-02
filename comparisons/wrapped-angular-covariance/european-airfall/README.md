# Laacher See and Campanian Ignimbrite

These two site-rich explosive eruptions extend the wrapped angular covariance draft. The estimates are volumes of bulk primary airfall. The bounds integrate the pointwise 25th and 75th thickness percentiles across the same Earth domain.

| Eruption | Observations | Median map (km³) | Integrated quartiles (km³) | Geographic 95% coverage |
|---|---:|---:|---:|---:|
| [Laacher See, VEI 6](../../../eruptions/laacher-see/README.md) | 136 | 19.87 | 14.09–28.71 | 91.3% |
| [Campanian Ignimbrite, VEI 7](../../../eruptions/campanian-ignimbrite/README.md) | 128 | 440.86 | 326.71–627.69 | 70.2% |

## Checks against the field record

Laacher See has a broad northeastern sampling fan and thin distal observations in other directions. Glees lies outside the source-local partition, so the independently documented crater dimensions leave the source-local component prior-driven. The six alternative field readings give median quadrature estimates from 19.79 to 20.77 km³. The sensitivity that uses one named shelter at the common regional coordinate is conditional on that placement. [All alternative readings and original IDs](laacher-see-sensitivity.json) · [Three map scales](../../../eruptions/laacher-see/results/wrapped-angular-covariance/three-scales.png)

For the Campanian Ignimbrite, the geographic fold containing the eastern European tail has 32 held-out records and 6.5% coverage for point observations. Each pair of duplicated, rounded Italian coordinates stays in the same geographic holdout. Using one observation per rounded cell gives 435.1 km³. Omitting the two historical basal-pumice assignments gives 425.8 km³. Across the six field alternatives the medians range from 425.8 to 452.0 km³. The power-law extrapolation from the accepted contours gives 5,089 km³ on Earth and has a divergent infinite-plane tail. It is especially sensitive to continuation beyond the field data. [All alternatives](campanian-ignimbrite-sensitivity.json) · [Held-out memberships](../../../eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/partitions.json) · [Volume-law diagnostics](../../../eruptions/campanian-ignimbrite/results/wrapped-angular-covariance/volume-methods/volume-methods.csv)

The native field quadrature independently integrates the same three percentile surfaces. Its full-input medians are 19.86 and 440.98 km³. The principal map values in the table come from the published grid integration. Each alternative refits the wrapped model at the native settings with the principal source geometry held fixed. The JSON files preserve the edited evidence IDs, input hashes, estimates and refinement checks.

## Numerical qualification

The conditioned source process uses finite draws to correct each regional percentile separately. At two locations on the Campanian publication grid the estimated upper quartile fell below the native median by less than 0.8% in thickness. For the integrated map band, a crossed endpoint takes the median value. The underlying posterior and the map median at both nodes retain their native values. Both positive-area integration and an independently scrambled quadrature check passed. Laacher See had no conditioned source cells. [Campanian grid-node evidence](campanian-ignimbrite-map-quartiles.json) · [Laacher See grid check](laacher-see-map-quartiles.json)

## Reproduction

Run from this branch with the repository’s tested dependencies. Replace the slug to repeat the commands for the other eruption.

```sh
tephra-isopachs global campanian-ignimbrite --geometry wrapped-angular-covariance --output results/campanian-replay
python -m benchmarks.wrapped_angular.verify --case campanian-ignimbrite
python -m benchmarks.wrapped_angular.european_field_checks campanian-ignimbrite /tmp/campanian-readings.json
python -m benchmarks.wrapped_angular.european_field_checks --map-band campanian-ignimbrite /tmp/campanian-quartiles.json
```
