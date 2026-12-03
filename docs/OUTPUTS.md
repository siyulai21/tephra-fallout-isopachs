# Read the map and its volume

The case page gives the accepted observations, their audit and atlas, geographic prediction, medians at three scales and the thickness–√area extrapolations. [Eruption catalogue](../eruptions/README.md)

## Read the map and its volume

`deposit.png` shows solid median isopachs at proximal, intermediate and full-deposit scales on shaded DEM relief. Measured thicknesses and reported minima share the point symbol, upper limits use downward triangles or diamonds for interpreted limits, and ranges use squares. The outer line in the full panel is the thickest doubling level enclosing at least 95% of accepted sites, with a 1 cm minimum. The caption gives the actual count. `deposit.json` records all three frames, DEM resolution, the displayed levels and the median-map volume. The contours continue through unsurveyed areas according to the fitted model. Use `support.json.gz` to inspect station bracketing, support gaps and alternative screens. [Contour support](methods/supported-isopachs.md)

The median volume integrates the median primary thickness over Earth, including thinner fallout beyond the plotted footprint. The pointwise quartile integrals use the same domain. The conditional 95% whole-deposit interval follows coherent draws from the fitted field. All values are bulk volume. [Source geometry and whole-deposit calculation](methods/wrapped-volume.md)

## Thickness–√area extrapolations

`volume-methods/thickness-area.png` shows the directly integrated field, the accepted contour ranks and the three continuations. `volume-methods/volume-methods.csv` reports the four estimates, fitting screen and distal contributions. `contour-selection.csv` includes rejected ranks and their numeric and support checks. If a source-local component is present, each continuation counts its integrated excess once. [Selection rules and equations](methods/wrapped-volume.md)

## Trace the fit back to the observations

| File | Contents |
|---|---|
| `report.json` | Input and geometry identity, fit diagnostics, draw checks and grouped scores |
| `posterior.npz` | Portable model field and any source contribution |
| `median-grid.npz` | Polar grid for map reproduction and area integration |
| `partitions.json`, `heldout.csv.gz` | Training and held-out row IDs and predictive events |
| `measured-sites.csv.gz`, `archive-probes.json` | Site fits and location-specific archive predictions |
| `artifacts.json` | Signed hashes for the native outputs |

Lower geographic negative log scores indicate better held-out prediction. Reported coverage counts point events. A numerical warning identifies an unresolved fit, quadrature, or draw check. [Validation](VALIDATION.md)
