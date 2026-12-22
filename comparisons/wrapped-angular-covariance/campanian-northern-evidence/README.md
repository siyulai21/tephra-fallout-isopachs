# Campanian Ignimbrite’s northern boundary

A single field constraint from the central Adriatic reduces the area above 1 cm in the northern and northwestern sectors by **36%**. The median 1 cm reach on the northeastern axis changes by less than 1%. All thirteen eruptions use the released all-bearing wrapped covariance, including An-ei, whose 1 cm reach due west is **16.7 km**. Its map, fit, folds and volumes are identical to the preceding principal edition, as are those for the other eleven transfer cases. [Field constraint and Figure 1 review](../../../data/audits/Campanian-Ignimbrite/northern-flank/README.md) · [195-observation three-scale packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-northern-flank-195/README.md) · [An-ei principal map](../../../eruptions/sakurajima-anei/README.md)

![Matched Campanian median contours with the PRAD1-2 ceiling and with the core omitted. Italy and the Adriatic are enlarged on the right.](northern-flank.png)

Circles include measured thicknesses and reported minima, squares denote ranges, and downward triangles denote upper limits. Crosses mark additional field archives. Vienna and the central Baltic are geographic reference locations. The same 194 readings, 13 km source footprint, Earth domain, priors and 193 × 240 contour quadrature are used in all three fits, with the following treatment of PRAD1-2. [Source profile](../../../data/audits/Campanian-Ignimbrite/northern-flank/prad-profile.csv) · [All contour ranks and reaches](sector-reaches.csv)

| Treatment at PRAD1-2 | NW and N area ≥1 cm (million km²) | NW / N / NNE / NE 1 cm reach (km) | Verona / Vienna / central Baltic median (cm) | Whole-Earth volume (conditional 95%, km³) |
|---|---:|---|---|---|
| Omitted | 1.362 | 681 / 1,634 / 2,459 / 2,928 | 2.51 / 6.01 / 1.38 | 473 (355–1,740) |
| 40 cm upper limit, half retention | 1.059 | 575 / 1,406 / 2,322 / 2,914 | 1.62 / 4.37 / 1.03 | 444 (347–1,338) |
| 20 cm upper limit, principal | **0.869** | **508 / 1,237 / 2,219 / 2,903** | **1.18 / 3.45 / 0.84** | **428 (343–1,217)** |

Sector area follows bearings 292.5° clockwise through 022.5°. The NNE and NE transects also track the shoulder towards the main dispersal axis. At PRAD1-2 the median moves from 20.79 to 12.68 cm. At the Baltic reference (56° N, 18° E), the probability of ≥1 cm changes from 60% to 44% and the new 95% thickness interval is 0.04–7.90 cm. A crossing of the median contour leaves substantial probability on both sides of that threshold. Verona and Vienna still lie inside the new 1 cm outline. [Site medians, intervals and exceedance probabilities](sites.csv) · [Conditional whole-Earth integrals](volumes.csv)

## Geographic validation

The four buffered geographic splits were drawn once on the 195-reading edition. In each training set we changed only the PRAD1-2 treatment and predicted the same withheld observations. The score averages fold mean negative log probabilities. Lower values are better. Point coverage counts reported minima with measured points, and the new upper limit is scored as its reported event. All numerical checks passed. [Predictions, training counts, folds and numerical status](matched-geographic.csv)

| Treatment | Geographic score ↓ | 95% point coverage | Eastern holdout point coverage |
|---|---:|---:|---:|
| Omitted | 2.298 | 79.0% | 91.3% |
| Half retention | 2.344 | 70.9% | 58.7% |
| Principal | 2.382 | 67.6% | 47.8% |

When the Adriatic core and its geographic region are withheld, all three training sets give a 46.4% probability for the ≤20 cm observed-bed event. When Russia and part of Romania are withheld together (fold 3), training with the ceiling underpredicts eastern beds more frequently. The constraint affects how the model extrapolates across bearings. It improves the evidential basis for the northern boundary at the cost of geographic score and coverage on this eruption. The distal eastern measurements remain essential for identifying its broad fan. The 194-row native edition used its own partitions and scored 2.316 with 78.7% coverage. [New native validation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/campanian-ignimbrite/results/wrapped-northern-flank-195/report.json) · [Earlier native validation](../campanian-flank/reference/report.json)

The high proximal loops stay closed and nested, the intermediate northern arc moves smoothly towards the vent and the full-deposit northeast axis persists. Site-poor central Europe supplies little direct evidence for contour position. This revision adds no Baltic observation. An alternative transport geometry previously shortened the Campanian flank but extended An-ei’s western 1 cm crossing to 55.3 km. The common catalogue geometry addresses this comparison through the new field evidence. [Earlier two-reach comparison and thirteen-eruption visual atlas](../campanian-flank/README.md) · [All principal volumes and fits](../../wrapped-volumes.csv)

## Reproduction

The old Campanian source and fitting tables, fitted field, median grid, partitions and receipts are frozen at the preceding release. The necessary reference files are also present with the earlier study. The numerical comparison uses the same validated model entry points as the catalogue and the original positive Earth quadrature. The map uses the shoreline source and checksum from the field audit. [Earlier release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/75a2b0c875c756cbc102b57f2f63e39a53231abd) · [Field sources](../../../data/audits/Campanian-Ignimbrite/northern-flank/README.md)

```sh
python -m benchmarks.wrapped_angular.northern_evidence folds --output results/ci-northern-checks
python -m benchmarks.wrapped_angular.northern_evidence fields --output results/ci-northern-checks
python -m benchmarks.wrapped_angular.northern_evidence verify --output results/ci-northern-checks
python -m benchmarks.wrapped_angular.northern_maps --coastline ne_50m_coastline.geojson --output results/ci-northern-checks/northern-flank.png
```
