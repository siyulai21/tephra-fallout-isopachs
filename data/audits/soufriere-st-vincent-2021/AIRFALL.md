# St Vincent · preserved fallout of the April 2021 explosive sequence

[Localities](localities.csv) · [Reported constraints](../../inputs/soufriere-st-vincent-2021-sequence-reported.csv) · [Fitting points](../../inputs/soufriere-st-vincent-2021-sequence-fitting.csv) · [Evidence outside the fit](archive-sites.json) · [Input hashes](provenance.json)

## Before fitting

Use all 73 distinct positions once each. This tests how far a conventional single-field reconstruction can go when only part of the stratigraphy is resolved. **25 readings represent preserved sequence depths. The other 48 are conditional minima.** Unknown upper units can make these minima poor proxies for the total. Even the whole sections can lack late ash. A southeast tail over the Atlantic or a lobe toward Barbados would have little direct depth control. Look for bias near the vent, a lobe following the island, and loss of crosswind support. Do not use expert contours to select a model.

* Freeze the registry, reported bounds and the [PEST origin](ORIGIN.md). Run the released wrapped angular model on every accepted bearing with its standard three buffered holdouts. Fit minima at their actual subtotal. Withhold and score them as exceedances, separately from measured error and coverage. Inspect the full, intermediate and proximal maps at every plotted level with equal weight. Treat this as development. The U1 and U2 studies and surrounding archive have already been read.
* Compare the direct integral and all three area extrapolations. For evidence sensitivity, refit the same model and compare median volumes on a common grid. Omit XA and 28 separately. Reduce the more vulnerable totals (2, 25, 37, 40, 41, 49 and 62) to early components together. Also test 37 and 62 separately, 28 cm at River Bed, and 11.5 and 13 cm at the Sandy Bay sites instead of Frey's values. Exclude the inner 4 km from PEST and try whole readings only. Treat shifts above 10% or a change of dominant lobe as consequential. None of these variants can establish an unbiased offshore integral.
* Compare field information with the [original numbered maps](figures/README.md), [section readings](section-comparison.csv), [complete component check](sequence/README.md) and [dates](CHRONOLOGY.md). Preserve each disputed tie there. No digitized contour is a station.

## What enters once

[Constantinescu et al. S1](../../sources/soufriere-st-vincent-2021/constantinescu-s1.csv) supplies the metre coordinates (WGS84 UTM 20N) for 72 of 79 rows. Use the [accepted positive components](sequence/stations.csv) at each position. Where no defended total is available, add only the disjoint U1 and U2 thicknesses reported together, or retain the sole positive. This assumes the measured material represents primary fall at the target state of preservation. Cole et al. describe the first flows beyond the crater during U3. Later flow beds, erosion, compaction, local redistribution and disturbed sections remain risks. The fit includes airborne fallout and omits material deposited by ground currents. A zero in one unit supplies no absence constraint on the sequence. Repeated aliquots, mass per area, disputed coordinates and Barbados samples supply no extra thickness.

[Cole et al.](https://doi.org/10.1144/SP539-2022-292), accepted manuscript pp. 4, 11–13, 28 and 46, report the total tephra field in millimetres in Fig. 10e. [Sparks et al.](https://doi.org/10.1144/SP539-2022-286), pp. 10–11, explicitly describe field thickness data for both individual units and the total. Whether each total was read directly or assembled in the field is unknown. The mapped sequence principally records 9–14 April. Weak events through 22 April need not be preserved. Treat U7 identification and completeness as uncertain throughout.

1. Read the **black site numbers** in e at the [registered groups](sequence/panels.csv). Divide mm by ten. Use clear compatible totals at 1, 5, 6, 8, 9, 20, 21, 25, 28, 31, 33, 35, 38, 40, 41, 51, 55 and 68. At 25 the 10 mm label differs from four rounded parts by 2 mm. At 28 the earlier 4 mm U1 map reading resolves an otherwise impossible S1 subtotal. Count 40 and 41 once apiece with their linked repeats. Retain 30 at 2 and 98 at 49 as qualified readings after separate inspection of the overprints and comparison with section scales. Count the isolated western 5 mm numeral XA once at its panel e position (native pixel 752, 910, approximately 691073 E, 1465093 N inside the control hull). Its closest S1 point is over a kilometre away. Position and identity remain approximate.
2. Prefer the explicit Fig. 3c caption at River Bed. C2-602 at S1-62 shows roughly 289–304 mm. The photograph shows stratified units above soil, including both U3 layers, without a labelled current bed. The section is only 1.8 km from the rim so mixing remains possible. At Dark View Falls the Fig. 3e caption and possible e numeral agree on 38 mm near 37. The caption says Loc 38, a different numbering system or exposure from S1-38 across the island. C2-37 suggests about 53 mm. Accept one qualified locality total.
3. Use [Frey et al. S1](../../sources/soufriere-st-vincent-2021/frey-s1.csv) row 12 and rows 7, 8, 13 and 18 at Old Sandy Bay and Sandy Bay School. The corresponding positions differ by 0.90 and 1.03 m. Prefer the explicit locality depth to the map. Hold the 70 cm at Jacob’s Well because of interbedded currents and unresolved site ties. The Bench lacks a unique position. Tabletop subsamples, profile drawings and contested late labels remain comparisons. See the [decision at each S1 row](localities.csv), including 7/27, 10/50, 11/16, 17 and 26.

[Full source credits, licences and modifications](../../sources/soufriere-st-vincent-2021/README.md) · [Shoreline controls](COAST.md). The separate early-unit editions remain available for stratigraphic analysis. Their observations overlap this edition.

## Sensitivity to section choices

Use the registered fit as the reference. Refit each variant with `registry()["wrapped-angular-covariance"]`, `using_numerics("accelerated")` and the same vent latitude. Match `row_ids` to physical lines of the fitting CSV before subsetting. For a downgrade, replace log thickness with the natural log of the positive component sum in [stations.csv](sequence/stations.csv) in cm and mark the result as a reported minimum. Keep all other sites fixed. Apply `sample_field(Median(fit), data, latitude)` on the standard 193 × 240 grid using the retained sites for each fit. Read the volume from `within_cells` and the longest 1 cm radius from `outer_crossings` in 1.5° steps clockwise from north. The reference reproduces the signed median integral and all five plotted radii. These are sensitivity refits of the central map, without new uncertainty or calibration claims.

| Retained evidence | Positions | Million m³ | 1 cm reach (km) | Bearing |
|---|---:|---:|---:|---:|
| Registered | 73 | 30.14 | 17.31 | 73.5° |
| Seven vulnerable totals reduced to early minima | 73 | 31.30 | 18.32 | 75° |
| Sequence totals only | 25 | 39.74 | 18.43 | 261° |
| Exclude sites within 4 km of PEST | 57 | 30.57 | 16.75 | 73.5° |
| Omit isolated XA | 72 | 30.27 | 17.23 | 72° |
| Omit S1-28 | 72 | 30.12 | 17.34 | 73.5° |
| Reduce Dark View Falls (37) to the early minimum | 73 | 30.68 | 17.22 | 73.5° |
| Reduce River Bed (62) to the early minimum | 73 | 30.98 | 18.22 | 73.5° |
| Use 28 cm at River Bed | 73 | 30.20 | 17.39 | 73.5° |
| Use 11.5 and 13 cm at S1-11 and 15 | 73 | 30.16 | 17.39 | 72° |

The outer 1 and 2 cm contours reach farthest west-southwest with only the whole sections, yet 4–16 cm still extend farthest east (85.5–87°). Even within one fit the dispersal axis depends on the level. Removing the proximal cluster alone does little to the volume. The totals-only fit loses wide stretches of the eastern survey as well as many proximal constraints.

**Exploratory follow-up.** Keep all 25 totals fixed. Adding just the 15 minima within 4 km gives 33.59 million m³ and a longest 1 cm radius of 19.10 km at 84°. Adding just the 33 minima at or beyond 4 km gives 31.09 million m³ and 15.95 km at 73.5°. Either subset restores an eastward maximum reach. Omitting the seven vulnerable totals from the full fit leaves 30.07 million m³ and 17.58 km at 73.5°.

To compare the two competing directions directly, evaluate each fit at the 193 radii of the full survey on the same two bearings. With totals alone the 1 cm line reaches 16.83 km at 73.5° and 18.43 km at 261°. With all sites it reaches 17.31 and 12.59 km respectively. Most of the difference is a contraction to the west. The change in longest radius is poor evidence for a reversal of transport.

**Keep the full input but qualify the outer geometry.** A future phase model could condition each observation on the sum of the units actually measured. Do not add the present full-field estimate to either early-unit estimate.

## Geometry and evidence checks after fitting

Three stations with more than 32 cm in just U1 and U2 fall below 26 cm on the map. S1-58, 59 and 65 give 23.47, 25.53 and 25.03 cm respectively. The 16 cm line captures these sites but misses their concentration southeast of the origin. The longest axes of all five levels vary by only 1.5°. Compare the [separate transport directions](soundings/README.md) with the weak westward reach at 4 and 8 cm. For nominal 9–11 April UTC profiles, 19 of 22 reported 1000 and 925 hPa winds point toward 225–315°, while 38 of 44 winds at 250, 200, 150 and 100 hPa point toward 45–135°. These [regional observations](soundings/wind-vectors.csv) share profiles and sample different heights. They cannot define one upwind sector at the vent.

To check the footprint independently of the survey hull, take the non-water centres in the [2020 crop](COAST.md), at 12,000 pixels per degree. Project them about the registered vent and sample the [signed grid](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f/eruptions/soufriere-st-vincent-2021/results/wrapped-angular-covariance/median-grid.npz) by bilinear interpolation of log depth in polar coordinates. Weight by WGS84 meridional radius times prime vertical radius times cosine of latitude times the angular pixel area in radians squared. Of 344.15 km² of local non-water cells, 177.07 km² reach 1 cm. The land integral is 0.013844 km³. Taking every second or fourth row and column with rescaled cell area changes the integral by less than 0.001 million m³. Land outside this crop, marine deposition and later redistribution remain distinct. This diagnostic never clips the estimator.

### Further locality checks

Follow-up searches of DataCite, citing papers and the survey aliases yielded no additional securely located sequence thickness. [Howe et al.](https://doi.org/10.30909/vol/odlf5080), Table 1, pp. 234–235, place LS21-98 at 6.2 km and LS21-89 and 83 at 1.6 km. Frey’s LS21-98sc shares the Jacob’s Well total with 89sc and 83sc. Identity across sample suffixes is unproven. Do not transfer the 70 cm between sites. [Förster et al.](https://doi.org/10.1038/s41598-026-38388-9), Table 1, locate T4 ash at Georgetown on 11 April. They give no deposit depth there. Their later T1–3 material includes remobilised deposits and a density current. Keep it separate from fallout. [Barbados trap histories and conversion limits](BARBADOS.md) still preclude an observed distal thickness.
