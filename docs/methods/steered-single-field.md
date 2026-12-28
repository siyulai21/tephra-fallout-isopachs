# Steered Phase Shapes for the publication catalogue

Use `tephra-isopachs sections aso-4 --output results/aso` for the primary [whole-section field](section-evidence.md). Use `tephra-isopachs fit aso-4 --output results/survey` to reproduce the signed source survey. Use a fresh output directory for each fit. [Browse maps](../../eruptions/README.md) · [Download volumes, diagnostics and reviews](../../comparisons/principal-volumes.csv) · [Earlier Regional Reach edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c494a31a826e40affeac36cdbec86d88bb882677/eruptions)

## What the surface represents

The primary **Single field** targets the whole sequence. Reduce the phase register by physical section. Fit one [SPS template](steered-survey.md), without phase decomposition, then apply the [conditional amount update](section-evidence.md#conditional-fit) to the segmented field. A partial section supplies at most a floor. Only explicit observations or bounds constrain missing material. Compare [Joint phases](joint-sps.md) where the register supports components.

The signed **Source survey** uses the original fitting table. Its target can be a single layer or a composite. The survey comparisons and case diagnostics below retain that target. Regional Reach stays available with `--model angular-reach+regional-flanks`.

Steering allows the axis and angular width to change with distance. The shape fit penalizes unsampled flanks where forward evidence continues. A single monotone radial adjustment and a positive log contrast preserve the angular order at any given radius. Neither the previous map nor a published volume enters the fit. Use minima at threshold for the initial template. In the primary section update they contribute an exceedance probability. Report held-out log distances separately by kind. The signed survey keeps point fitting and reports separate exceedance scores. Both preserve upper limits and ranges. A survey fold too sparse for a directional shape gets a radial prediction and a flag. A full survey this sparse cannot produce a directional map.

The [map rule](../OUTPUTS.md) chooses the thickest doubling contour enclosing at least 90% of modeled records, with a floor of **0.5 cm**. All three frames show the same family of levels. This display choice has no influence on the volume estimate. For example, the Aso-4 source survey shows a 2 cm outline but its volume changes from mapped to extrapolated thickness at 2.378 cm.

## Anchored segmented exponential

Use the fitted median on the WGS84 equal-area grid. For each quarter-octave level within the observed range, find the complete superlevel area including every component. Count distinct station coordinates whose fitted and observed values agree on the side of the contour. An upper bound can establish the thin side, a range must put both endpoints on the same side, and the **initial** bracket uses a minimum at threshold. Keep this separate from extension support and conditional fitting. A reported minimum below a level cannot establish that the original deposit was thinner.

Reject nonpositive areas, contours reaching the antipodal rim and changes of more than 5% when the grid is coarsened in both directions. First establish a continuous band. Apply the following tiers in order. The counts describe this initial selection, before extending it. Within the first tier that works, take the run starting at the thinnest eligible level. Each quarter-octave step must be present and area must strictly decrease toward thicker contours.

| Support tier | Perimeter within survey hull | Distinct sites on each side | Minimum consecutive levels | Cases |
|---|---:|---:|---:|---:|
| quarter-perimeter | 25% | 3 | 5 | 57 |
| limited-perimeter | 10% | 2 | 5 | 6 |
| sparse-brackets | unrestricted | 1 | 5 | 4 |
| short-brackets | unrestricted | 1 | 3 | 1 |

Five levels cover one doubling. The last tier allows at least half a doubling in a narrow thickness range. Hunga has four levels. Flag every fallback tier. If no tier qualifies, withhold the volume estimate. The hull can bridge unsampled sea, and neighboring ranks are strongly dependent. These are exploratory support rules, with no claim of calibrated coverage.

### Follow the evidence beyond the initial band

For a catalogue **single field**, step outward from a quarter-perimeter or limited-perimeter band one quarter-octave at a time. At each step require all the following.

- Area increases strictly, the next rank is present, and the area still passes the resolution and Earth-rim checks.
- The station hull contains at least **5%** of the perimeter.
- At least **three distinct coordinates on each side** have a compatible native SPS value and an observation that establishes that side. A minimum can support the thick side. On the thin side a measured value or upper endpoint must fall strictly below the rank. The column `bounded_thinner_sites` records this stricter count.

Stop at the first failure. The extension cannot initiate an isolated run or rescue an unbracketed survey. It moves the join in 28 of 68 surveys. Report these as `extended-perimeter` with a limited-support warning. SPS already uses [angular gaps and sampled flanks](../../src/empirical_isopach/models/footprints.py) to limit unsupported spread. Requiring broad hull coverage again can truncate a lobe with measured distal fallout. A narrow group of sites can establish continued transport along one bearing while leaving most of a loop unconstrained. Sparse fallback bands keep their original selection. [Joint SPS](joint-sps.md) applies the same extension independently to each named field, the conditional excess and the single field fitted to the section register. Their anchors can differ. The survey tests below concern single fields only.

### Fit and integrate the continuation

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

**Kurile Lake motivates the extension.** The [KO survey](../../eruptions/kurile-lake-ko/README.md) includes a cluster of beds across the Sea of Okhotsk. Stopping at 4.76 cm put 24 of 42 measured beds at least 1 cm thick outside the 1 cm line. The 10% alternative reached 1.19 cm and gave 79.4 km³. With continuous evidence down to 0.707 cm, the native 1 cm outline encloses 38 of those 42 beds. Estimated bulk volume rises from 46.0 to 81.3 km³, including 26.3 km³ beyond the new join. The 0.5 cm rank has only two thinner sites and does not qualify. Only 6.2% of the perimeter at the join lies inside the hull. Closely spaced lakes and possible [sediment focusing](../../data/audits/kurile-lake-ko/README.md) limit interpretation. Compare `mapped_sps_cm` with `interpolated_median_cm` in each station table.

### What happens when stations are withheld?

This is **development evidence**. KO prompted the change. The 5% and 10% alternatives were compared on the same previously used partitions. We refit SPS on the training coordinates of each of the 565 saved partitions and repeated the support decision without the withheld records. We scored the mapped thickness at each measured test bed on a 193-radius, 720-bearing grid. The native column below uses the untransformed median prediction. Mean absolute natural-log error weights each measured bed equally within a design. Lower is better.

| Withheld set | Paired folds | Paired beds / measured | Native SPS | Original segmented | Extend to 10% | Extend to 5% |
|---|---:|---:|---:|---:|---:|---:|
| Geographic block | 262 | 3,483 / 3,515 | 0.848 | 0.961 | 0.926 | 0.925 |
| Angular quadrant | 210 | 2,892 / 3,464 | 1.346 | 1.655 | 1.628 | 1.621 |
| Outer quarter | 63 | 982 / 1,011 | 0.857 | 1.351 | 1.300 | 1.296 |

Only 535 folds support a paired comparison. Twenty-one training sets require a radial fallback and nine more lack a qualifying band. With the 5% extension, average error falls in each design even after omitting any one eruption. Results on a 129 by 240 grid agree in direction. Directional transfer remains uncertain. Campanian Ignimbrite worsens on quadrant holdouts, and resampling eruptions gives a 95% range of −0.092 to +0.007 for the quadrant change (5,000 draws, seed 10823, distal then geographic then quadrants). The 5% and 10% variants are close. Both still predict measured beds less accurately than native SPS on these pairs.

For 5% versus the original screen, minimum violations change from 1,475 to 1,473 in geographic blocks, stay at 1,665 in quadrants and fall from 304 to 301 distally. Conflicts with upper bounds or ranges change from 469 to 472, 416 to 418 and 187 to 184 respectively. These are point comparisons to observed constraints. The probabilistic scores on the case pages still evaluate the native predictor.

We retained 5% for the single-field publication because it preserves more supported native geometry and gave the smallest mean error of the three segmented options in each design. Eliminating the hull minimum changed only two more joins and did not recover additional missed bed–contour pairs in the full surveys. These checks cannot verify offshore extent or the integrated volume.

## What changes across 68 surveys

The segmented estimate exceeds the native median integral in 9 surveys. In 16 cases more than half the estimate comes from the extrapolation. Neither quantity is a physical bound.

| Bulk km³ | Direct SPS | Join (cm) | Core | Segmented tail | Primary | One doubling |
|---|---:|---:|---:|---:|---:|---:|
| [Aso-4](../../eruptions/aso-4/README.md) | 494.8 | 2.378 | 278.9 | 349.2 | 628.1 | 636.2 |
| [Taupō](../../eruptions/taupo-232/README.md) | 298.2 | 2.378 | 16.58 | 32.96 | 49.54 | 45.70 |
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

The [current three-scale reviews](../../eruptions/map-reviews.csv) cover 68 surveys. Of 407 displayed contours, 44 across 37 surveys lie outside the supported anchor. All 407 and the 204 separate checks at 0.1, 0.25 and 0.5 cm resolve as single loops with neither bend flag. The largest relative area discrepancy across 175 extrapolated doubling levels is 0.00168%. Integrating the mapped fields reproduces all 68 segmented volumes within 0.00013%. These checks concern the continuous field before rendering and simplification.

Recomputing enclosure on the mapped surface moves three outer limits down one doubling step. Thirteen surveys use the 0.5 cm floor. In eight of the 68 surveys even that line falls short of 90% enclosure. Smoothness can conceal excess width, as at Spurr, or unresolved secondary directions, as at Laacher See. Mount St. Helens retains a narrow 1 cm tongue but only 141 of 216 modeled records lie within the 0.5 cm contour.
