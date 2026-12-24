# Which St Vincent predictions miss the measured bed?

**Southwest performance reverses across the two units.** With every location in that quadrant withheld, the 95% preserved-bed interval covers all 15 U1 measurements. It excludes 12 of the 26 U2 measurements, all above the interval. Geographic blocks give nearly the opposite impression. At the same 15 positions available in both units, these two designs change mean absolute log error from 1.670 to 0.856 in U1 and from 0.218 to 1.306 in U2.

**Status**. Provisional diagnostic of two separately verified principal fits. Release of those fits and the survey register is a separate decision. This study is retrospective, outside the [frozen 29-case study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/README.md). The [design](DESIGN.md) was recorded at `cfd623523c59377d9186f759739f4a577bd8d2a8` after seeing headline scores. Its opening adjective “pooled” records the initial interpretation of those scores. Rechecking the archive below established that they actually weight occupied folds equally.

[Survey and observations](../README.md) · [Geographic masks and counts](folds.csv) · [All predictions](predictions.csv) · [Weighting](weighting.csv) · [Training support](groups.csv) · [Matched sites](common-sites.csv) · [Subsequent controlled test design](southwest/DESIGN.md)

![Map of held-out preserved-bed errors in U1 and U2 with the same 15 southwestern Table S1 sites compared under geographic and quadrant splits](holdouts.png)

The geographic and quadrant maps show each field location once per unit and design. The lower plots join forecasts for the same observation. Nearby marks can obscure one another. Ratios below one indicate underprediction. Black rings indicate observations below the 2.5th or above the 97.5th predictive percentile. They concern preserved thickness. A ratio within a factor of two and inclusion in a predictive interval are different tests.

## Independent checks

The signed forecast record preserves actual training and test station IDs. It does not store the projected buffer distances. The [first diagnostic replay](https://github.com/siyulai21/tephra-fallout-isopachs/blob/73e4be820014ba6bb0ecacaa37880028cb1ac00b/data/audits/soufriere-st-vincent-2021/geographic/checks.json) reconstructed both distances. A second environment gave U1 0.569745481915 instead of 0.569745481917 km at 12 significant figures, about 2 nm apart. U2 agreed at that precision. Both selected the first feasible attempt and reproduced all station memberships and forecasts. The verifier now requires those same IDs and the same feasibility path, recomputes each distance to within 1 µm and prints the original diagnostic value. This tolerance applies only to the reconstructed distance in the summary.

A second portability check exposed last-digit changes in derived geodesic columns. Changing CPU math dispatch reproduced 53.6026082007° versus 53.6026082008° and 6659.93019683 versus 6659.93019684 m. The archived predictions, common-site table and southwest support table retain their original SHA-256 hashes. For those three tables only, a difference in the recomputed file triggers a comparison of every cell against the authenticated original. Limits are 10⁻⁹ degree for derived azimuths and gaps and 10⁻⁶ m for derived distances. Row order, observations, coordinates, counts, masks, forecasts, scores and all classifications stay exact. The display and checksums use the original values. On a differing numerical platform retain the three reference tables when rebuilding derivatives.

One control statistic also showed last-digit sensitivity. The two builds printed an effective neighbour count of 4.68702694213 and 4.68702694214. The [original neighbourhoods](neighbours.jsonl) retain all 4,395 inverse-distance contributions for 293 forecasts, including distances in metres, the three derived control values per forecast and every selected ID. The [weight replay](../../../../benchmarks/st_vincent_weights.py) checks the ID order and membership, recomputes each distance to 1 µm and independently sums the original weights, arithmetic and geometric estimates and effective counts to 10⁻¹³ relative tolerance. It compares these three values with the current geodesic calculation within 10⁻¹⁰ relative tolerance. Only then does it use the original control values to rebuild the published scores. The two model medians and forecast probabilities do not pass through this adjustment. Use `python -m benchmarks.st_vincent_weights --output results/independent-neighbours.jsonl` to export local values to a new file for comparison.

An independent calculation started from [U1](../u1/localities.csv) and [U2](../u2/localities.csv) measurement entries and the [22 archived test sets](southwest/fits.json). For all 288 predictions it checked the log and linear medians, the 95% classification by both quantiles and CDF, absolute log errors and interval scores. The four combinations of the other two station groups gave 42 of 48 U1 comparisons worse on adding 74 and 75, and 48 of 48 better for U2. These reuse the fitted forecasts. They are an arithmetic check, with no new independent field evidence.

## How the scores were reconstructed

The 59 U1 and 71 U2 records are all measured point entries, using the [source policy](../PROTOCOL.md). The U1 28 decision, linked grain-sample repeats, exclusions, vent and other positions are identical to the principal editions. The 95% intervals describe a new observed bed at a held-out location. The forecast includes the modelled residual and observational scatter. The primary median instead describes the underlying fallout field. Neither is an independent observation.

The [source export](source.json) records natural-log predictive densities of log thickness, cumulative probabilities at the observations, both medians, training IDs, numerical diagnostics and digests. A point inside the central 95% has CDF in [0.025, 0.975] inclusive. A high observation falls above this interval. A low observation falls below it. Log error is the natural log of the forecast divided by the measured thickness. Mean absolute log error of 1 corresponds to a geometric mean multiplicative discrepancy of about 2.72. Lower mean negative log density and lower absolute log error are better under their separate scoring rules. A point control has no interval or probability density here.

The survey coordinates independently regenerate the archived masks. Each geographic design recursively partitions unique projected locations on their longest coordinate span into four blocks. Quadrants use four 90° sectors clockwise from north with the release axis correction. The distal test withholds the outer quartile by WGS84 surface distance from PEST. Geographic blocks and quadrant tests each use every site once. Distal is an overlapping subset. No score combines designs.

Within each case the three designs use the same geometrical training buffer, the median nearest distinct-site separation of 0.570 km in U1 and 0.593 km in U2, calculated in the model projection. Both satisfy the original nested eligibility rule without reduction. No extra station is masked in U1. In U2, Table S1 71 is outside both train and test in geographic 0, 53 and 66 in geographic 1, and 54 in geographic 3. The northwest quadrant is empty in both units. An absent sector contributes neither a zero loss nor a coverage count. All 16 occupied folds pass the numerical screen. The [two missing slots](folds.csv) are explicit.

### Which average is published?

The original report first computes a mean in each held-out group, then gives the occupied groups equal weight. An observation in a smaller group contributes more. The [group weighting study](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/balance/README.md) uses the same distinction. Here each coordinate has one observation within its unit, so equal-location and equal-row means coincide. They can differ from equal-fold means. These are point forecasts under deleted masks. There are no repeated predictive trials for an identical location within one design.

| Unit and design | Occupied | Covered rows | Row coverage | Equal folds | Negative log score, equal folds |
|---|---:|---:|---:|---:|---:|
| U1 geographic | 4 | 47 / 59 | 79.7% | 78.9% | 2.235 |
| U1 quadrants | 3 | 59 / 59 | 100% | 100% | 1.357 |
| U1 distal | 1 | 15 / 15 | 100% | 100% | 1.327 |
| U2 geographic | 4 | 69 / 71 | 97.2% | 97.2% | 0.532 |
| U2 quadrants | 3 | 59 / 71 | 83.1% | 84.6% | 1.487 |
| U2 distal | 1 | 18 / 18 | 100% | 100% | 0.311 |

For example U1 geographic test coverage is 5/14, 15/15, 12/15 and 15/15 by block, giving the reported 78.9% as their arithmetic mean. Full coverage can accompany large median errors. The [registered follow-up](southwest/DESIGN.md) measures actual interval widths.

### Same support for all comparison methods

Apply the [published IDW controls](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/PROTOCOL.md) separately to each archived set. They use WGS84 distances, the nearest 15 distinct training coordinates and all boundary ties within one micrometre. Weight in inverse proportion to squared distance, in thickness or on the log scale. The constant is the exponential of the median of training locations' mean log thicknesses. There are no censored or lower-only rows in these two editions. The measured-only and fitted-point training policies coincide. The whole study is a held-out comparison with the targets as encoded.

| Equal-fold mean absolute log error | Bed | Primary | Arithmetic IDW | Geometric IDW | Constant |
|---|---:|---:|---:|---:|---:|
| U1 geographic | 0.929 | 0.946 | 1.373 | 1.244 | 1.558 |
| U1 quadrants | 0.715 | 0.768 | 1.616 | 1.496 | 1.335 |
| U1 distal | 0.928 | 0.900 | 2.171 | 1.928 | 1.924 |
| U2 geographic | 0.332 | 0.338 | 1.216 | 1.134 | 0.892 |
| U2 quadrants | 1.009 | 1.021 | 1.111 | 1.002 | 0.761 |
| U2 distal | 0.227 | 0.228 | 1.435 | 1.316 | 1.505 |

In U2 quadrants, even the training constant has lower absolute log error than the preserved-bed median. The ranking on the U2 geographic split is very different. More generally a method can beat the controls across folds while producing large local errors or failing to predict a particular direction.

## Where the failures occur

### U1

Nine of twelve geographic misses occur in **block 0** at 3, 4, 42, 66, 67, 71, 72, 76 and 77. These observations exceed the bed forecasts by a geometric mean factor of 7.73. Bearings are about 245–257° clockwise from grid-independent WGS84 north. Distances from the reference are 3.30–5.79 km, all **inside the training radial range**, although eight points are outside the training convex hull. Each is within 12.2° of a training bearing and the nearest training stations are 0.59–2.05 km away. The southwest training values are 0.2 cm at 48, 2 cm at 74 and 5 cm at 75. Thus a check based only on radial limits or the existence of a nearby bearing misses the problem.

The other three geographic misses, 48, 74 and 51, all come from block 2 and are below the predictive intervals. Here the medians overpredict by a geometric mean factor of 7.53. Two of these sites supplied southwest training information in block 0. The opposite signs warn against extrapolating the entire quadrant from these particular stations. There is no evidence in these scores that any reported value is a transcription error.

Of 37 geographic targets inside their training radial range 11 miss. One of ten inside the smallest training radius misses, and none of twelve beyond the farthest radius do. Ten of 41 outside the projected training hull miss, versus two of 18 inside. Eleven of 45 with a training bearing within ±15° miss, versus one of 14 without. Every U1 geographic target has some training site within ±45°. The 4 km split gives four misses among 15 closer sites and eight among 44 farther sites. These are overlapping strata. Proximity and angular coverage are only partial descriptions of the information available.

### U2

Only 54 and 77 miss in geographic tests, both high observations in block 1. Both are inside the training hull and radial range. Withholding the southwest quadrant instead removes all nearby directional training. All 26 medians there lie below the observations, with mean signed log error −1.865 (a geometric underprediction factor of 6.46). Twelve observations exceed the 95% upper endpoint. The nearest training bearings at these misses differ by about 57–98°. All twelve are beyond 4 km and outside the training hull, but only three exceed the maximum training radius. The simple constant has absolute log error 0.856 in that quadrant, versus 1.865 for the bed.

### Repeated locations, shared strata and source warnings

Use the existing [250 m pair screen](../near-pairs.csv) as an exploratory distance. Join **accepted** coordinates connected by chains of such links separately in each unit. A component can extend farther than 250 m. There are 49 groups in U1 and 59 in U2. The largest have six sites, with maximum diameters 577 and 457 m. No component in either unit straddles a train-test split, even though the mask buffer is calculated differently. This checks leakage from very near training neighbours. It cannot rule out shared field practice, preservation or location error across sites.

Weighting geographic errors equally by these groups gives 81.6% coverage in U1 and 97.5% in U2. The nine high U1 misses occupy six groups, including pairs 3/42, 4/67 and 66/71. Six of all twelve misses belong to a linked group, and six do not. [Leaving out one group at a time](omissions.csv) from the *predictions* gives U1 equal-block coverage of 75.6–80.4%. Removing a whole geographic block gives 71.9–93.3%. Omitting block 0 produces the high end. No omitted-group summary is a refit. An empty remainder contributes no score.

The decision-test tags are pre-existing comparisons of uncertain assignments, locations or field measurements. They are incomplete indicators of exposure quality. Among the nine high U1 misses, 3 has a possible rain or surface association and 4 and 76 have [shoreline concerns](../COAST.md). Nine of the twelve U1 geographic misses occur outside the listed decision tests. Grain-sample repeats at 43/44/46/47 were already excluded. U2 77 has a loading discrepancy. See the [source ledger](../README.md) for the other readings, including 75's colour conflict. Flags are retained without assigning a physical cause to the errors.

## Comparing the same targets

There are [58 common geographic targets](common-sites.csv) with identical coordinates in both units. Only 21 have the same geographic fold number. Every common target has a different set of training locations between units. The quadrant numbers coincide, but their training sets still differ. Eight distal targets are shared. U1 and U2 exposures are different beds with incomplete sections and overlapping evidence, so a location match does not provide paired independent truth about eruption dynamics.

An **additional descriptive comparison**, chosen after the southwestern concentration appeared, fixes the common 15 quadrant targets and each unit's own southwestern subset in geographic 0. These [paired summaries](matched-southwest.csv) give each site one vote. The **same 12** U1 targets from geographic 0 improve in mean absolute log error from 1.649 to 0.768 in quadrant 2. Coverage moves from 3/12 to 12/12. The **same 17** U2 targets change from 0.185 to 2.233 and from 17/17 to 7/17. These two intersections differ between units. The [controlled study](southwest/DESIGN.md) applies common masks to separate station membership from layer differences.

## Do these scores support the volume estimates?

No held-out record tests the large gap northwest of the vent or measures offshore accumulation in this comparison. The [volume diagnostics](volumes.csv) must be judged separately. The [estimation procedure](../../../../docs/methods/wrapped-volume.md) evaluates multiple continuations of the same mapped field. A finite value on a finite planet can reflect the stopping boundary more than the observations.

| Bulk volume in km³ | U1 | U2 |
|---|---:|---:|
| Whole-Earth median field by fit quadrature | 0.008634 | 0.017075 |
| Direct integral of the released median grid | 0.008636 | 0.017082 |
| Conditional 95% interval of coherent volume draws | 0.00505–0.0834 | 0.0134–0.0845 |
| Multi-segment exponential, principal contour screen | 0.00642 | 0.0105 |
| Weibull, principal contour screen | 0.00575 | 0.00954 |
| Power law, principal contour screen | **3.36** | **5.13** |

The two direct calculations approximate the same pointwise median integral with different quadratures. The band between the pointwise 25th- and 75th-percentile field integrals is distinct from a posterior interval on total volume. The grid flag repeats the posterior draw check from the map receipt. Integration refinement has its own check. Computational success does not establish a plausible distal tail.

**Both principal power-law fits diverge on the infinite plane.** Each uses nine contour ranks with a survey-majority screen. Exponents 1.160 and 1.140 describe thickness against square root of area. The area element is proportional to that coordinate times its differential, so convergence requires exponent greater than two. On the finite domain the estimates are 389 and 300 times the direct grid integrals, almost entirely in the extrapolated part. The site-bracket-only screens reduce the power-law estimates to 0.0275 and 0.303 km³. Both still imply divergent infinite-plane tails. U1's 90% screen reaches 18.6 km³. No corresponding U2 90% fit is archived. These extreme changes show sensitivity to how the support is extended. Do not combine, average or rank the extrapolations by numerical finiteness.

## Reproduce the comparison

[Source reduction](../../../../benchmarks/st_vincent_geographic_sources.py) · [Analysis](../../../../benchmarks/st_vincent_geography.py) · [Graphic](../../../../benchmarks/st_vincent_geography_plot.py) · [Checks and file hashes](checks.json)

Run at repository root. Verification uses the pinned [compact record](source.json) and current input CSVs, regenerates the geometry, checks the folds and reported summary scores, and recomputes every control. No numerical fit is needed. Raw CSV line numbers, starting at two after the header, are distinguished from Table S1 numbers. `obs_low` and `obs_high` count observations beyond the interval endpoints when summed across individual predictions. In the grouped tables they give weighted fractions. In `groups.csv`, `angle15` and `angle45` apply to circular separations from the target's forward azimuth. `hull` uses the projected convex hull. `below` and `beyond` describe distances relative to the training range. `misses` is always an unweighted count of records. Blank scores have zero eligible records. Numeric exports retain twelve significant digits for replay.

```sh
python -m benchmarks.st_vincent_geography
python -m benchmarks.st_vincent_geography_plot
python -m pytest -q tests/test_st_vincent_geography.py
```

When both full principal directories are available, set `FIELD` to their parent, the directory containing `soufriere-st-vincent-2021-u1` and `soufriere-st-vincent-2021-u2`. The following checks the manifest, training identities, numerical evidence, forecasts, median grid and contour-volume receipts. The source reduction preserves the scientific artifact digests, independent of map illustrations and README revisions.

```sh
python -m benchmarks.st_vincent_geography --principal "$FIELD"
```

Use `--write` with `benchmarks.st_vincent_geographic_sources --principal "$FIELD"` to regenerate the compact record. The extraction must reproduce its pinned digest. `--write` with the analysis or plot module rebuilds only that module's derivatives. PNG replay can depend on the installed font and rasterizer versions.

The field measurements and archives are credited in the [source notes](../../../sources/soufriere-st-vincent-2021/README.md). The [modified 2020 land-cover coast](../COAST.md) provides geographic context under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived comparison graphic uses the same licence. © ESA WorldCover project 2020 / Contains modified Copernicus Sentinel data (2020) processed by ESA WorldCover consortium.
