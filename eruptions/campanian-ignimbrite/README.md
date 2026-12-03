# Campanian Ignimbrite eruption (Campi Flegrei)

**Eruption age** 39.85 ± 0.14 ka · **Mapped fallout** Plinian and co-ignimbrite airfall (Y-5). [Dating reference](https://doi.org/10.1038/srep45940)

A central Adriatic core 212 km north-northeast of the vent constrains the western side of the distal fan. Adding its conditional upper limit to the common wrapped model moves the 1 cm crossing due north from 1,634 to 1,237 km. The northeast crossing moves from 2,928 to 2,903 km. The location of the boundary across central Europe is still uncertain. [Matched maps and preservation sensitivity](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/README.md)

## Principal thickness dataset

| Accepted observations | Measured thicknesses | Reported minima | Upper limits | Ranges |
|---:|---:|---:|---:|---:|
| 195 | 135 | 53 | 2 | 5 |

The 195 observations occupy 193 positions. At PRAD1-2, the two peak samples and their two shoulders span 20 cm of recovered marine mud. That yields an upper limit if this package retained the local fallout in comparable bulk volume. Fucino and the Eifel maars independently confirm ash arrival northwest of the vent. [Reported CSV](../../data/eruptions/Campanian_Ignimbrite_northern_flank.csv) · [Fitting CSV](../../data/eruptions/Campanian_Ignimbrite_northern_flank_fit.csv) · [Field audit and Figure 1 localities](../../data/audits/Campanian-Ignimbrite/northern-flank/README.md) · [Observation maps and site index](observations/README.md)

## Volumes and geographic prediction

| Reconstruction | Median map (km³) | Q25–Q75 map integrals (km³) | Conditional 95% volume interval (km³) | Geographic score ↓ | 95% predictive coverage |
|---|---:|---:|---:|---:|---:|
| [Wrapped angular covariance](results/wrapped-angular-covariance/README.md) | **428** | 302–640 | 343–1,217 | 2.382 | 67.6% |

The quartile maps and coherent whole-deposit draws both extend across Earth. Nominal 95% observation intervals cover 67.6% of held-out point readings. On identical geographic folds, omitting PRAD1-2 gives 79.0% coverage. Most of the loss comes from the fold withholding eastern European deposits. [Case summary](results/principal-volumes.csv) · [Numerical diagnostics](results/wrapped-angular-covariance/report.json) · [Native held-out predictions](results/wrapped-angular-covariance/heldout.csv.gz) · [Paired geographic forecasts](../../comparisons/wrapped-angular-covariance/campanian-northern-evidence/matched-geographic.csv)

## Isopachs at three scales

![Campanian Ignimbrite. Median isopachs at full, proximal and intermediate scales from the catalogue's wrapped reconstruction.](results/wrapped-angular-covariance/deposit.png)

The 1 cm outline encloses 193 of 195 accepted records. The proximal source loops remain nested. At intermediate scale the 16 cm northern arc retreats past PRAD1-2 with a continuous bend. At full scale the fan still reaches the Russian observations, and its northwestern side crosses northern Italy and central Europe. At 56° N, 18° E the median is now 0.84 cm, with a conditional 95% latent interval of 0.04–7.90 cm. [Median grid](results/wrapped-angular-covariance/median-grid.npz) · [Map record](results/wrapped-angular-covariance/deposit.json) · [Contour support](results/wrapped-angular-covariance/support.json.gz)

## Thickness–√area extrapolations

| Bulk volume calculation | km³ |
|---|---:|
| Whole-Earth integration | 428 |
| Multi-segment exponential | 376 |
| Power law | 14,742 |
| Weibull | 257 |

The three fitted laws use the same seven eligible thickness ranks and source-local contribution. The finite-Earth power-law calculation puts 14,614 km³ beyond the fitted band. Its infinite-plane tail diverges. [Contour selection](results/wrapped-angular-covariance/volume-methods/contour-selection.csv) · [Fits and distal contributions](results/wrapped-angular-covariance/volume-methods/volume-methods.csv) · [Volume rules](../../docs/methods/wrapped-volume.md)

![Campanian Ignimbrite. Thickness versus square root of area for the four volume calculations.](results/wrapped-angular-covariance/volume-methods/thickness-area.png)

## Evidence and checks

All thirteen case maps use the same all-bearing continuation. The earlier two-reach experiment expanded An-ei’s western 1 cm reach from 16.7 to 55.3 km. It remains available on its original 194-reading Campanian audit. [Thirteen-eruption comparison](../../comparisons/wrapped-angular-covariance/campanian-flank/README.md) · [Historical two-reach packet](results/wrapped-two-reach/README.md) · [Previous principal edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/75a2b0c875c756cbc102b57f2f63e39a53231abd/eruptions/campanian-ignimbrite/results/wrapped-angular-covariance)

[Site predictions](results/wrapped-angular-covariance/measured-sites.csv.gz) · [Additional archive predictions](results/wrapped-angular-covariance/archive-probes.json) · [Eruption catalogue](../README.md)
