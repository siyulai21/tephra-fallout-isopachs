# Steered Phase Shapes for the publication catalogue

Use `tephra-isopachs fit aso-4 --output results/aso` for the primary single field. Use a fresh output directory for each fit. [Browse maps](../../eruptions/README.md) · [Download volumes, diagnostics and reviews](../../comparisons/principal-volumes.csv) · [Earlier Regional Reach edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c494a31a826e40affeac36cdbec86d88bb882677/eruptions)

## What the surface represents

The [single-survey SPS fit](steered-survey.md) uses the accepted fitting table for the named target. That target can be a single layer or a composite. No unmeasured phase is added. The [joint reconstruction](joint-sps.md) provides additional maps for eruptions with multiple supported packages. Regional Reach stays available with `--model angular-reach+regional-flanks`.

Steering allows the axis and angular width to change with distance. The shape fit penalizes unsampled flanks where forward evidence continues. A single monotone radial adjustment and a positive log contrast preserve the angular order at any given radius. Neither the previous map nor a published volume enters the fit. Reported minima enter at threshold and count separately as exceedance events in testing. The likelihood retains upper limits and ranges. A fold too sparse for a directional shape gets a radial prediction and a flag. A full survey this sparse cannot produce a directional map.

The [map rule](../OUTPUTS.md) chooses the thickest doubling contour enclosing at least 90% of modeled records, with a floor of **0.5 cm**. All three frames show the same family of levels. This display choice has no influence on the volume estimate. For example, Aso-4 shows a 2 cm outline but its volume changes from mapped to extrapolated thickness at 2.378 cm.

## Anchored segmented exponential

Use the fitted median on the WGS84 equal-area grid. For each quarter-octave level within the observed range, find the complete superlevel area including every component. Count distinct station coordinates whose fitted and observed values agree on the side of the contour. An upper bound can establish the thin side, a range must put both endpoints on the same side, and reported minima use the accepted point-at-threshold convention. These are fitting brackets. A reported minimum below a level cannot establish that the original deposit was thinner.

Reject nonpositive areas, contours reaching the antipodal rim and changes of more than 5% when the grid is coarsened in both directions. Apply the following tiers in order. Within the first tier that works, take the run starting at the thinnest eligible level. Each quarter-octave step must be present and area must strictly decrease toward thicker contours.

| Support tier | Perimeter within survey hull | Distinct sites on each side | Minimum consecutive levels | Cases |
|---|---:|---:|---:|---:|
| quarter-perimeter | 25% | 3 | 5 | 57 |
| limited-perimeter | 10% | 2 | 5 | 6 |
| sparse-brackets | unrestricted | 1 | 5 | 4 |
| short-brackets | unrestricted | 1 | 3 | 1 |

Five levels cover one doubling. The last tier allows at least half a doubling in a narrow thickness range. Hunga has four levels. Flag every fallback tier. If no tier qualifies, withhold the volume estimate. The hull can bridge unsampled sea, and neighboring ranks are strongly dependent. These are exploratory support rules, with no claim of calibrated coverage.

Let $x=\sqrt{A}$ in km, $t$ in cm and $(x_0,t_0)$ the outermost accepted rank. Fit at most the outer nine levels, spanning two doublings, by least squares through the anchor. With $d_i=x_0-x_i$ the positive rate per km is

$$k=\frac{\sum_i d_i \ln(t_i/t_0)}{\sum_i d_i^2}.$$

This window limits the leverage of thick proximal levels while averaging over changes in slope near the boundary. The complete mapped columns inside the contour give $V_{\rm core}$. Beyond it, integrate a continuous sequence of exponential segments. Set $k_j=k/2^{j/2}$ and $t_j=t_0/4^j$. Each segment starts at $x_j$ and ends at $x_{j+1}=x_j+\ln(4)/k_j$. Stop at $X=\sqrt{A_{\rm Earth}}$, truncating the last segment.

$$V_{\rm bulk}=V_{\rm core}+2\times10^{-5}\sum_{j:x_j<X}\int_{x_j}^{\min(x_{j+1},X)}x\,t_j\exp[-k_j(x-x_j)]\,dx \quad (\mathrm{km}^3).$$

The factor $2x$ comes from the area differential. Do not add another slab under the mapped core. Thickness quarters as the segment length grows by $\sqrt{2}$, so distant segment volumes asymptotically halve. These are prescribed breakpoints, chosen in development after observing distal underprediction. The initial slope and join alone come from the supported band.

### From the same curve to the map

The core retains its fitted thickness at every point. Outside it, find the total area of the native SPS field at least as thick as the location of interest, including all separate patches and excluding holes. Evaluate the segmented curve at the square root of that area. This single monotone transformation preserves the ordering of thickness and lets the plume bend with distance.

To draw a line at $t$ in segment $j$, solve $x=x_j+\ln(t_j/t)/k_j$. Then find the native SPS threshold enclosing $x^2$ and trace it on the original interpolant. An outer label can therefore move to a different native contour. Its outline, position, orientation and any detached patches come from SPS at the new area. A level below the Earth-wide minimum has no finite ring. The method never stretches a lobe or changes a bearing independently.

[The implementation](../../src/empirical_isopach/publication/segmented.py) tabulates 4,097 log thresholds with extra resolution near the join. It interpolates native log thickness before applying the transformation. The publication checks the resulting areas at the doubling levels and independently integrates mapped thickness with four Gauss nodes per dimension in every polar cell. Both must agree with the curve within 0.01% relative error. The PDF and web map use the same thresholds. Exported lines are simplified for viewing.

Contour limits, station enclosure, gap volumes and bend checks use the continued field. Held-out forecasts and quartile integrals still describe the native fit. The quartile surfaces do not bound the segmented estimate. [Joint SPS](joint-sps.md) transforms each component’s outer ranks separately before adding their thicknesses.

**Read the sensitivity alongside the estimate.** The [algorithm](../../src/empirical_isopach/thickness_area/terminal.py) also gives a single slope using up to one doubling. The historical whole-profile multi-segment exponential, power law and Weibull fit the selected run and can change the core too. In the volume CSV, `principal` selects only the anchored segmented estimate. The [catalogue](../../comparisons/principal-volumes.csv) retains `terminal_cm` for the join, `terminal_rate_per_km` for its initial rate and `one_octave_km3` for the single-slope diagnostic.

**Check the distal measurements.** Matching the volume curve can worsen local agreement. At [Kurile Lake](../../eruptions/kurile-lake-ko/README.md) the 1 cm loop has 54% less area. It misses 24 of 42 measured beds at least 1 cm thick, up from four on the native grid. The 20 additional misses cluster across the Sea of Okhotsk. Two lake cores may reflect [sediment focusing](../../data/audits/kurile-lake-ko/README.md), but 18 other beds measure 1–4 cm. At [Veiðivötn](../../eruptions/veidivotn-1477/README.md) the 1 cm loop misses five of 21 such beds, up from zero. These are in-sample checks. Compare `mapped_sps_cm` with `interpolated_median_cm` in each station table. The mapped values govern enclosure.

## What changes across 68 surveys

The segmented estimate exceeds the native median integral in 8 surveys. In 19 cases more than half the estimate comes from the extrapolation. Neither quantity is a physical bound.

| Bulk km³ | Direct SPS | Join (cm) | Core | Segmented tail | Primary | One doubling |
|---|---:|---:|---:|---:|---:|---:|
| [Aso-4](../../eruptions/aso-4/README.md) | 494.8 | 2.378 | 278.9 | 349.2 | 628.1 | 636.2 |
| [Taupō](../../eruptions/taupo-232/README.md) | 298.2 | 3.364 | 10.57 | 24.19 | 34.76 | 32.11 |
| [Satsuma](../../eruptions/sakurajima-satsuma/README.md) | 50.03 | 4.757 | 4.402 | 3.855 | 8.257 | 7.845 |
| [Tambora](../../eruptions/tambora/README.md) | 132.5 | 3.364 | 24.29 | 39.28 | 63.57 | 53.15 |
| [Hunga](../../eruptions/hunga-2022/README.md) | 4.814 | 1.414 | 0.4904 | 3.042 | 3.532 | 2.409 |
| [Monte Burney MB2](../../eruptions/monte-burney-mb2/README.md) | 9.897 | 3.364 | 2.797 | 16.24 | 19.03 | 13.10 |

For Aso-4 a majority-perimeter screen previously selected a run starting at 13.45 cm and gave about 151 km³ by segmented exponential. The new anchor captures the broader footprint through the turn toward the northeast. The initial slope of the extrapolation matters substantially even with 125 records. The western closure of the Hunga survey and the Pacific flank of Aso-4 warrant independent evidence. None of the volume comparisons establishes ground truth.

## Prediction and geological review

The following comparison covers the original 65-survey edition.

The [paired evidence](../../comparisons/steered-survey.csv) covers all 538 populated folds with identical input and partition hashes. Twenty-one use radial forecasts. These development comparisons weight each **measured bed** equally within each design. Separate events retain their own scores. Each case page instead averages eligible folds equally, then the catalogue averages cases.

| Design | Beds | Regional loss → SPS | Regional 95% coverage → SPS | SPS mean absolute log error |
|---|---:|---:|---:|---:|
| Geographic | 3,502 | 1.367 → 1.348 | 93.1% → 95.8% | 0.867 |
| Quadrant | 3,451 | 1.967 → 1.852 | 88.6% → 94.2% | 1.425 |
| Distal | 1,006 | 1.530 → 1.394 | 93.8% → 94.6% | 0.838 |

Distal upper-limit loss **worsens** from 0.337 to 0.450 on 141 events. Distal minimum loss is essentially unchanged at 1.210. Averaging by case, quadrant loss worsens in 32 surveys and improves in 28. Santa María has the largest deterioration. These tests assess prediction at sites. They cannot validate the terminal slope or unseen deposit volume.

The earlier 65-survey comparison found no inward turns of at least 20° or outward turns of at least 90° at the 2% chord scale across 195 thin levels, against 13 and 3 for Regional Reach.

The [current three-scale reviews](../../eruptions/map-reviews.csv) cover 68 surveys. Of 409 displayed contours, 60 across 42 surveys lie outside the supported anchor. All 409 and the 204 separate checks at 0.1, 0.25 and 0.5 cm resolve as single loops with neither bend flag. The largest relative area discrepancy across 193 extrapolated doubling levels is 0.00020%. Integrating the mapped fields reproduces all 68 segmented volumes within 0.00013%. These checks concern the continuous field before rendering and simplification.

Recomputing enclosure on the mapped surface moves five outer limits down one doubling step. Fourteen surveys use the 0.5 cm floor. In nine of the 68 surveys even that line falls short of 90% enclosure. Smoothness can conceal excess width, as at Spurr, or unresolved secondary directions, as at Laacher See. Mount St. Helens retains a narrow 1 cm tongue but only 141 of 216 modeled records lie within the 0.5 cm contour.
