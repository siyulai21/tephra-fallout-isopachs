# Steered Phase Shapes for the publication catalogue

Use `tephra-isopachs fit aso-4 --output results/aso` for the primary single field. Use a fresh output directory for each fit. [Browse maps](../../eruptions/README.md) · [Download volumes, diagnostics and reviews](../../comparisons/principal-volumes.csv) · [Earlier Regional Reach edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c494a31a826e40affeac36cdbec86d88bb882677/eruptions)

## What the surface represents

The [single-survey SPS fit](steered-survey.md) uses the accepted fitting table for the named target. That target can be a single layer or a composite. No unmeasured phase is added. The [joint reconstruction](phase-transport.md) remains experimental. Regional Reach stays available with `--model angular-reach+regional-flanks`.

Steering allows the axis and angular width to change with distance. The shape fit penalizes unsampled flanks where forward evidence continues. A single monotone radial adjustment and a positive log contrast preserve the angular order at any given radius. Neither the previous map nor a published volume enters the fit. Reported minima enter at threshold and count separately as exceedance events in testing. The likelihood retains upper limits and ranges. A fold too sparse for a directional shape gets a radial prediction and a flag. A full survey this sparse cannot produce a directional map.

The [map rule](../OUTPUTS.md) chooses the thickest doubling contour enclosing at least 90% of modeled records, with a floor of **0.5 cm**. All three frames show the same family of levels. This display choice has no influence on the volume estimate. For example, Aso-4 shows a 2 cm outline but its volume changes from mapped to extrapolated thickness at 2.378 cm.

## Terminal exponential

Use the fitted median on the WGS84 equal-area grid. For each quarter-octave level within the observed range, find the complete superlevel area including every component. Count distinct station coordinates whose fitted and observed values agree on the side of the contour. An upper bound can establish the thin side, a range must put both endpoints on the same side, and reported minima use the accepted point-at-threshold convention. These are fitting brackets. A reported minimum below a level cannot establish that the original deposit was thinner.

Reject nonpositive areas, contours reaching the antipodal rim and changes of more than 5% when the grid is coarsened in both directions. Apply the following tiers in order. Within the first tier that works, take the run starting at the thinnest eligible level. Each quarter-octave step must be present and area must strictly decrease toward thicker contours.

| Support tier | Perimeter within survey hull | Distinct sites on each side | Minimum consecutive levels | Cases |
|---|---:|---:|---:|---:|
| quarter-perimeter | 25% | 3 | 5 | 54 |
| limited-perimeter | 10% | 2 | 5 | 6 |
| sparse-brackets | unrestricted | 1 | 5 | 4 |
| short-brackets | unrestricted | 1 | 3 | 1 |

Five levels cover one doubling. The last tier allows at least half a doubling in a narrow thickness range. Hunga has four levels. Flag every fallback tier. If no tier qualifies, withhold the terminal estimate. The hull can bridge unsampled sea, and neighboring ranks are strongly dependent. These are exploratory support rules, with no claim of calibrated coverage.

Let $x=\sqrt{A}$ in km, $t$ in cm and $(x_0,t_0)$ the outermost accepted rank. Fit at most the outer nine levels, spanning two doublings, by least squares through the anchor. With $d_i=x_0-x_i$ the positive rate per km is

$$k=\frac{\sum_i d_i \ln(t_i/t_0)}{\sum_i d_i^2}.$$

This window limits the leverage of thick proximal levels while averaging over changes in slope near the boundary. The complete mapped columns inside the contour give $V_{\rm core}$. Replace the entire remaining integral by the exponential continuation up to the area of Earth.

$$V_{\rm bulk}=V_{\rm core}+2\times10^{-5}\int_{x_0}^{\sqrt{A_{\rm Earth}}} x\,t_0\exp[-k(x-x_0)]\,dx \quad (\mathrm{km}^3).$$

The factor $2x$ comes from the area differential. No slab at the anchor is added to the core. The tail describes area ranks only, so it cannot specify where ash fell. All plotted lines, station predictions, angular gap fractions and quartile integrals describe the original SPS field. The map can show contours below the volume anchor. The two quartile surfaces do not bound the terminal volume.

**Read the sensitivity alongside the estimate.** The [algorithm](../../src/empirical_isopach/thickness_area/terminal.py) also fits one doubling over the same outer anchor. The segmented exponential, power law and Weibull use the entire selected run. The older [screens](wrapped-volume.md) remain available for comparison. In each SPS volume CSV, `principal` marks only the terminal estimate and `selected_band` identifies the group of matched estimates including direct integration. The [catalogue table](../../comparisons/principal-volumes.csv) reports `principal_volume_km3`, `terminal_cm`, `mapped_core_km3`, `tail_km3` and `one_octave_km3`.

## What changes across 65 surveys

The median grid remains a diagnostic for tail behavior. Exponential continuation reduces 61 of 65 direct integrals. It increases both Cotopaxi estimates, Aso-4 and Monte Burney MB2. There is no cap at the direct volume. Ten estimates derive more than half their volume from continuation, including Tambora, Hunga and Taupō. Such volumes depend strongly on an extrapolation assumption.

| Bulk km³ | Direct SPS | Terminal level (cm) | Core | Exponential tail | Primary | One doubling |
|---|---:|---:|---:|---:|---:|---:|
| [Aso-4](../../eruptions/aso-4/README.md) | 500.3 | 2.38 | 280.5 | 249.1 | 529.6 | 635.6 |
| [Taupō](../../eruptions/taupo-232/README.md) | 298.2 | 3.36 | 10.57 | 16.29 | 26.86 | 32.11 |
| [Satsuma](../../eruptions/sakurajima-satsuma/README.md) | 50.03 | 4.76 | 4.402 | 2.701 | 7.102 | 7.845 |
| [Tambora](../../eruptions/tambora/README.md) | 132.5 | 3.36 | 24.29 | 26.99 | 51.28 | 53.15 |
| [Hunga](../../eruptions/hunga-2022/README.md) | 2.966 | 1.41 | 0.5444 | 1.561 | 2.105 | 2.105 |
| [Monte Burney MB2](../../eruptions/monte-burney-mb2/README.md) | 9.312 | 3.36 | 2.84 | 8.57 | 11.41 | 11.41 |

For Aso-4 a majority-perimeter screen previously selected a run starting at 13.45 cm and gave about 151 km³ by segmented exponential. The new anchor captures the broader footprint through the turn toward the northeast. The initial slope of the extrapolation matters substantially even with 122 stations. The western closure of the Hunga survey and the Pacific flank of Aso-4 warrant independent evidence. None of the volume comparisons establishes ground truth.

## Prediction and geological review

The [paired evidence](../../comparisons/steered-survey.csv) covers all 538 populated folds with identical input and partition hashes. Twenty-one use radial forecasts. These development comparisons weight each **measured bed** equally within each design. Separate events retain their own scores. Each case page instead averages eligible folds equally, then the catalogue averages cases.

| Design | Beds | Regional loss → SPS | Regional 95% coverage → SPS | SPS mean absolute log error |
|---|---:|---:|---:|---:|
| Geographic | 3,502 | 1.367 → 1.348 | 93.1% → 95.8% | 0.867 |
| Quadrant | 3,451 | 1.967 → 1.852 | 88.6% → 94.2% | 1.425 |
| Distal | 1,006 | 1.530 → 1.394 | 93.8% → 94.6% | 0.838 |

Distal upper-limit loss **worsens** from 0.337 to 0.450 on 141 events. Distal minimum loss is essentially unchanged at 1.210. Averaging by case, quadrant loss worsens in 32 surveys and improves in 28. Santa María has the largest deterioration. These tests assess prediction at sites. They cannot validate the terminal slope or unseen deposit volume.

The [three-scale reviews](../../eruptions/map-reviews.csv) cover every case. At a 2% chord length, the matched 195 thin levels (0.1, 0.25 and 0.5 cm) have zero inward turns of at least 20° and zero outward turns of at least 90°, against 13 and 3 for Regional Reach. All 387 displayed levels resolve as single loops with neither flag. Thirteen maps use the half-centimetre floor. It raises the number meeting the enclosure target from 52 to 57 on the same SPS grids. Smoothness can conceal excess width, as at Spurr, or unresolved secondary directions, as at Laacher See. Mount St. Helens retains a narrow 1 cm tongue but only 141 of 216 modeled records lie within the 0.5 cm contour.
