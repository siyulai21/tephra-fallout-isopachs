# Orientation, location and cover of preserved tephra

[Main audit](README.md) · [Sources and replay](../../sources/grimsvotn-2011/README.md) · [Exploratory design](DESIGN.md)

**Measurement direction matters.** At Kálfafell the reported thickness normal to the layer base has little linear association with slope within the higher vegetation cover group. An illustrative conversion to vertical depth produces an appreciable trend using exactly the same plots. Because the conversion itself depends on angle, it can mechanically create or amplify such a relationship. Keep geometry in the observation record before comparing field surveys.

## The four Dugmore tables

[The census](dugmore-census.csv) indexes every published record by source line, ID, event, observation period, replication, geometry and use. These 101 records describe **5,919 reported measurements**. Sums here count the printed samples across study tables, which can include dependent, selected and reused data. S1 has no numerical thickness column. S2–S4 supply group statistics. The [original supplements](../../sources/grimsvotn-2011/inventory.json) can be used to recreate a detailed local ledger with the source values.

| Source | Rows | Reported measurements | Scope and unresolved issues |
|---|---:|---:|---|
| S1 | 2 | 664 | Hamragarður replication transects, 320 and 344. [Conflicting transect numbers and scale](FIGURE.md). |
| S2 | 12 | 903 | Eight G2011 or Ey2010 transects, one H1947 transect, one K1918 core grid and two May 1980 Mount St Helens transects sampled in 2015. |
| S3 | 54 | 2,696 | Grímsvötn 2011, Kálfafell, June 2012. Unequal field counts and repeated coordinates. |
| S4 | 33 | 1,656 | Eyjafjallajökull 2010 and Grímsvötn 2011 vegetation plots, 2013. Reversed geographic column labels. |

The 903 measurements in S2 comprise 260 at Fossdalur, 500 at Langanes, 75 at Hamragarður, 29 at Heiðarsel and 39 at Ritzville. The K1918 bed was too deeply buried for the same open-trench protocol. S2 gives 29 cores at He, 63.798° N, 18.188° W, in June 2014, mean 10.8 mm, SD 5 mm. The text describes 30 cores at 6 m intervals and Table 2 specifies a 30 × 18 m grid. A complete rectangular lattice spanning those boundaries would contain 24 positions. No geometry can be recovered uniquely. See [other Katla studies](../katla-1918/SEARCH.md).

S2 `R a` and `R b` are two August 2015 transects near Ritzville. The 21 and 18 readings, under tall shrubs, have mean depths of 27.4 and 29.3 mm. The reported start and end coordinates are the same on both transects, 47.091° N, 118.661° W. Another survey of the 1980 layer, [Cutler et al. (2018)](https://doi.org/10.1007/s00445-018-1251-z), has R01 at 47.09090° N, 118.66449° W, about 265 m away. The offset exceeds straightforward rounding to the published decimals. A common 2015 field campaign and broader site are possible. Avoid pooling the transects or treating them as independent observations of the initial 1980 thickness.

[Position checks](location-extents.csv) use WGS84 geodesic distances between supplied **starts**, including point locations as starts. A shared start does not necessarily imply a shared exposure, especially in rounded coordinates. The span is for the recorded coordinates, without an added extent for transect length or position error. Table S4 prints `Long, Lat`, but the first column is near +63 and the second near −19 or −17. Reversing these headers agrees with Iceland and with the named areas in Table 2. Only S4 uses this axis interpretation. The census flags every affected row.

## Slope and apparent thickness

Dugmore et al., §§2.1 and 2.4, measured thickness at right angles to the base to ±1 mm. S3 covers short sections of about 0.75 m with measurements at 15 mm intervals. The text gives 2,700 readings, while k1 has 47, k6 has 49 and the other 52 plots each have 50. A mean over the 54 plot means gives 46.089 mm. Weighting by reading count gives 46.099 mm. The reported average of 42 mm is close to the 42.1 mm **median**. Its derivation is unresolved. None of these summaries is a correction to the field records.

The 53 located plots occupy 41 printed positions, spanning 1.882 km. The position of k1 is explicitly absent. Several plots have differing measurements at the same printed position. Examples include k21 and k22 with the same slope of 34°, cover code 4 and means 54.4 and 106.8 mm, and k27 with k41–46, a cluster of seven plots. The pair k33 and k34 crosses a cover class boundary. We retain each source summary. Repeats are grouped for sensitivity by exact printed coordinates. The climate, terrain profile and disturbance around those positions may vary on shorter scales than the GPS rounding.

### Results at a common plot weight

For comparison with the paper, group DOMIN codes 1–2 and 3–5 as higher and lower cover. S3 places 66% in the adjacent descriptions of both categories. The source codes determine assignment. Each ordinary regression includes an intercept. The robust comparison is the median of pairwise slopes over unequal angles. In the second orientation, suppose the surface slope equals the dip `θ` of two parallel bedding planes. Then the vertical thickness is `tₙ / cos(θ)`, for reported normal thickness `tₙ`. Neither the local bedding dip nor parallel contacts were verified at each plot. This second response is a geometric sensitivity only.

| Cover | Response | Plots | Slope, mm per degree | R² | Nominal two-sided p | Median pairwise slope |
|---|---|---:|---:|---:|---:|---:|
| Higher | Normal | 34 | 0.121 | 0.016 | 0.471 | −0.036 |
| Lower | Normal | 20 | 1.260 | 0.210 | 0.042 | 0.892 |
| Higher | Hypothetical vertical | 34 | 0.417 | 0.142 | 0.028 | 0.172 |
| Lower | Hypothetical vertical | 20 | 1.708 | 0.268 | 0.019 | 1.292 |

The two normal-response regressions reproduce the reported R² and p to printed precision. The conventional Student t reference assumes independent residuals with common variance and a suitable error law. Small clusters of observational plots do not establish those assumptions. Nominal values are given to check the publication and sensitivity, without multiple-testing or independence claims.

- [All 18 fits](slope-summary.csv) also cover all plots pooled, restriction to located plots and assignment of total weight one per position within each fitted group. Equal-position slopes under normal thickness are 0.154 for higher cover and 1.189 for lower. Weighted sensitivities omit p-values and pairwise slopes.
- [All 170 omissions](slope-omissions.csv) remove each distinct position at once within the current cover group. The pooled, higher and lower groups contain 42, 24 and 19 such blocks respectively, counting the missing location as its own block when present. Under lower cover the normal-thickness slope remains positive (0.995–1.504) but 7 of the 19 omissions produce nominal p above 0.05. This shows how unstable a threshold claim would be while preserving the observed direction. Under higher cover, omitting the 41° plot k11 changes the illustrative vertical result from 0.417 to 0.275 mm per degree and p from 0.028 to 0.201.
- [The replay](../../../benchmarks/iceland_slopes.py) checks all ordinary fits and omissions against separate regression and median-slope routines. Equal-position fits are also solved by weighted least squares on an explicit design matrix. These are computational checks on the same data.

The comparison cannot distinguish a topographic effect on fallout from effects of vegetation, grain transport and preservation. In particular, projecting measured depths vertically before fitting a regression against slope would put the predictor on both sides of the analysis.

## Vegetation contrasts depend on support

The S4 text says 29 stable locations and at least 50 measurements each. The archive lists 33 plots, including 28 readings at Fv_13 and 49 at Fv_18, with the same overall 1,656 measurements stated by the authors. These are distinct plot keys. No four plots were removed to force agreement.

[Group summaries](vegetation-groups.csv) separate locations and cover. Tall shrub plots have unweighted mean thicknesses 1.272 and 1.302 times the moss group mean at Langanes A and B respectively. Fossdalur median plot means increase from moss (30.25 mm) to dwarf shrub heath (49.15) to tall shrubs (55.7). The mean ordering differs. Dwarf shrub heath averages 58.35 mm against 56.26 for tall shrubs. Fv_21 has a mean of 98.5 mm. Weighting each group's means by measurement counts gives 61.53 and 55.77 mm respectively. Across the named locations, all 23 non-moss plots are thicker than their [nearest reported moss plot](vegetation-neighbours.csv), with ratios of 1.04–3.48 at separations of 2.44–155.56 m. Seven reference plots support all 23 comparisons. All seven tall-shrub comparisons at Fossdalur reuse Fv_14. The matches are dependent and the more distant ones may not share a comparable original deposit.

The authors also compare Ey2010 against an interpolated initial fallout grid of 0.5 km spacing (§3.5). No cell of this grid represents a new observed depth at a 2013 plot.

### A later survey at Langanes and Fossdalur

Morison and Streeter (2022) recorded **86 sites** with a vertical layer thickness, 36 at Langanes on 9 September 2019 and 50 at Fossdalur on 6 September. The [two archived datasets](../../sources/grimsvotn-2011/README.md) have exactly the same ordered list of 122 sample IDs. The [sample ledger](morison-samples.csv) links whole entries to 36 grain subsamples and leaves blank thickness fields blank. At Langanes, transects 1 and 2 provided upper and lower halves from 12 sites, alongside 24 sites sampled whole. The physical count is 24 halves plus 24 wholes, or 48. Combined whole-layer rows for the split sites are retained once for thickness. At Fossdalur, 50 sites have whole samples plus 12 upper, middle and lower portions at four of the sites. The corresponding physical count is 62. This accounts for the paper's 110 samples, the archive's 122 rows and the 86 measured depths.

Only 16 measured sites have explicit coordinates, eight transect endpoints and eight grid corners. The [distances](morison-distances.csv) compare those positions with nominal lengths and 10 × 10 m grid sides. The table rounds each geodesic distance and its discrepancy separately to the nearest millimetre to avoid recording differences in the last digits from geodesy libraries. Field locations are far less precise. At moss grid corner FDM04, the archival longitude −17.48394° also appears in Table 2. This gives adjacent edges of 57.04 and 54.75 m and a diagonal of 61.17 m. Birch grid edge FDB00–FDB04 spans 2.69 m. GPS uncertainty, a transcription error or an issue with the grid labels could all affect the comparison. We have no verified replacement coordinate and do not infer the 70 missing positions. The paper reports a 1 m offset from the 2015 Cutler et al. Fossdalur transects to avoid disturbed areas.

[Means by cover](morison-summary.csv) at Langanes are 33.58 mm in dwarf shrub heath, 31.00 in tall shrub and 29.25 in moss. Here the shrub ordering differs from the two Langanes areas in S4. Differences in sampling sites, date, exposure and measurement geometry preclude reading this as a time series or applying one vegetation factor. At Fossdalur the later 25-site grids give 48.72 mm in birch wood and 37.16 mm in moss heath. They are separate patches. A regional isopach fit would require wider and more representative coverage, an explicit deposition or preservation target and a way to account for these dependencies.
