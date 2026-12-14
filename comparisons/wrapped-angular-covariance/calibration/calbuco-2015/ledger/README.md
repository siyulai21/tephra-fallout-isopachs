# Recovering the Calbuco thickness qualifiers

**The original table changes fourteen numerical interpretations in the 163-row Van Eaton feed.** Ten observations carry one clear inequality. Three more have a greater-than sign before a range. At one station the later compilation adds a second endpoint absent from the original. Separately, the companion workbook records non-primary material, uncertain readings and a factor-of-ten discrepancy. This is an audit of observations and a candidate sensitivity. No new model was fitted here.

**Contains data supplied by UKRI.** [BGS accession 114389, source links and licence](../sources/) · [Source manifest revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/0ef741655d4c8aaa22c4eac8b5e1ed29d64ee564/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources) · [Previous 205-site audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/479240bc6a9e87ee67720184470edac6363d5cc6/data/audits/calbuco-2015/README.md) · [Reproduction and columns](REPLAY.md)

## What changed between sources?

[Van Eaton et al. (2016), §2 and Figure 1](https://doi.org/10.1002/2016GL068076) describe observations at 163 sites for the first two explosive phases. The [external Table S3 workbook](../sources/) explicitly identifies 22–23 April 2015. Compare each original with the two numeric columns in `POST_DATA/grl54177.csv` in [Mingari et al. v1](https://doi.org/10.5281/zenodo.7259531), the table used by the earlier audit. All 163 labels match after trimming trailing spaces. A separate nearest-position check returns the same assignments, all within 0.70 m. The public crosswalk gives row numbers, comparison results and decisions. The original words, dates and positions can be checked against the external files.

[All 163 station comparisons](stations.csv) · [147 companion rows](companion.csv) · [Candidate interpretation by station](decisions.csv) · [Paired alternatives for 15 sites](alternatives.csv)

| Original rows | Locality | Table S3, cm | Consequence for the earlier audit |
|---|---|---|---|
| 11 | Cz.9 | >3 | The station itself carries the lower limit. The more general account from Junín de los Andes need no longer stand in for a missing qualifier. |
| 19–20 | Cz.17, Cz.18 | <1 each | Cz.17 was entered at 1. Cz.18 was held out of the fit because the compiler marked it ambiguous. |
| 21–22 | Cz.19, Cz.n.a.1 | <0.01 each | Two upper bounds replace nominal 0.01 cm points. They do not establish a threshold at unrelated trace sites. |
| 23 | Cz.n.a.2 | >1 | The lower sign is absent in the numeric feed. The later compiler code calls this station ambiguous. |
| 27 | CAL002 | <1 | A second previously excluded 1 cm entry. The companion says “fine dusting, <10” in mm. |
| 32 | CAL022 | <0.05 | The wording “< 0.5” in mm qualifies the value 0.5 in the adjacent numeric column. |
| 38–40 | CAL028, CAL029, CAL030 | >0.1-0.3, >0.1-0.4, >0.1-0.5 | The feed keeps the endpoint pairs and drops the signs. All three companion D–F fields are blank. Neither the right endpoint as an upper limit nor a lower limit at the largest number follows unambiguously. |
| 48, 53 | CAL039, CAL044 | >1.5, >1 | The companion free text also supplies the lower signs, despite single numbers in column E. |
| 61 | CAL052 | 0.1 | The feed gives 0.1–0.2. The companion gives 1 mm with a question mark. No upper endpoint of 2 mm was recovered. |

The other 149 feed rows agree in this comparison, including four literal zeros. Agreement alone cannot settle preservation. Local inequalities constrain the reported observation under a corresponding reading model. A visible dusting below 1 cm is compatible with ash being present. None establishes a common instrument cutoff, exact regional mean, or certainty about the original unaltered bed. The strict signs are retained. A continuous log reading gives zero mass to equality, but a rounded or discrete observation model can require separate treatment.

The [first coding archive](https://doi.org/10.5281/zenodo.7259531) contains 163 and 45 rows. `POST_DATA/clustering.py` lines 48–50 check the assimilation key **after** iterating through both files. In insertion order the last key refers to validation. The derived `deposit.csv` still has the two ambiguous 1 cm values among all 208 arithmetic midpoints. The [second release](https://doi.org/10.5281/zenodo.7877915) supplies the same two CSVs byte for byte. Its `DATA/clustering.py` lines 59–63 explicitly remove Cz.18, CAL002 and Cz.n.a.2 as ambiguous and remove repeated C22. This accounts for the 160 plus 44 measurements mentioned in [Mingari et al. (2023), §3](https://doi.org/10.5194/gmd-16-3459-2023), alongside the 163 plus 45 locations in Table 1. A programmatic exclusion is not a new field measurement. No other evidence for these particular exclusions is assumed here.

## What does the companion measure?

The [locations and grain-size workbook](../sources/) links to 116 S3 sites. There are 95 identical IDs, 20 matches after removing `AA-`, and a position-only candidate `AA-0` for Chile_n.a.14. That pair has a zero in each record and stays excluded under either identity. The 61 grain-sheet rows repeat positions, D–F and remarks on the map sheet. Repeated entries in this workbook do not provide independent field confirmation.

Column D means original thickness in mm and E preserved thickness in mm. F is free text under a mm heading and sometimes explicitly uses cm. Among the 116 links, E matches 64 point or zero readings and 39 interval upper endpoints. Three E values sit on signed thresholds, one falls inside a range, one conflicts and eight are blank. Using E alone would discard real information. The F comparison uses the principal numeral or range, retaining the original text and flags. Even an exact numerical match can describe disturbed material.

* **CAL093.** S3 row 100 and the downstream feed give 0.11–0.12 cm. Location row 94 and grain row 53 both give E = 12 mm and F = 11–12 mm, or 1.1–1.2 cm. A conversion mistake is plausible. The direction of the mistake is unresolved. Preserve both hypotheses and do not bridge them with a continuous interval.
* **CAL112.** The 7–8 cm observation in S3 row 116 agrees with F in location row 113 and E = 80 mm. D = 100 mm and the parenthesis in F give 10 cm original. The procedure used to infer that original is unknown. CAL112bis and CAL112tris are separately located, with 12 and 25 cm described as original. CAL023–026 also have explicit references to original thickness in F. Sensitivities involving a common original-to-preserved multiplier need more evidence than these mixed supports supply.
* **CAL006, CAL020, CAL032, CAL087.** Location rows 7, 21, 33 and 88 respectively give a local value below 1 mm with accumulation to 2–3 mm, concentrated material marked non-primary, 5–10 mm of accumulation, and an explicitly non-primary estimate. We distinguish accumulation from demonstrated remobilization. Treating these values as ceilings on primary thickness would require confidence that loss had not occurred.
* **CAL073–079.** Seven S3 entries of 0.05 cm match E = 0.5 mm. Each F reads “< 1 mm?”. Half the possible cutoff is compatible with imputation, but a convention has not been recovered. The question mark also limits confidence in a strict cutoff. Preserve a nominal 0.05 cm and a tentative upper 0.1 cm as separate scenarios.
* **CAL034 and CAL035.** Parenthetic excursions to 25 and 9 mm follow principal ranges of 5–10 and 5–6 mm. Retain the principal ranges and identify the larger maxima as optional interpretations. **CAL080** carries “ash?” in the remarks. Elsewhere a contamination remark may concern the grain sample alone. Preserve it without inferring a thickness change from that remark alone.

The dates are consequential. Twenty S3 entries specify 27–29 April, three say 30 April, 45 say 27–30 April without an individual day, and 95 say June or July. The date groups come directly from the measurement column. Numerals embedded in IDs played no role. The smaller 30 April event, wind, surface conditions, residence time and compaction could affect some readings. These records do not isolate the effects. In particular the three 2 cm readings at Cz.14–16 are all dated 29 April. The regional observations in [Hayes et al., Table 3 and community accounts](https://doi.org/10.1186/s13617-019-0087-3) remain mixed. The workbook supplies no surface descriptions for those three observations.

## Conservative sensitivity

This secondary comparison was chosen after reading the workbooks and prior survey sensitivities, before any corrected fit informed these decisions. Keep the archived feed coordinates and the 49 quantitative records from other sources. In the Van Eaton subset restore all ten clear signs, adding Cz.18 and CAL002. Exclude the four uncalibrated zeros and possible repeat CAL026 as before. The additional 24 exclusions are disjoint.

| Reason | Stations |
|---|---|
| Ambiguous signed range | CAL028–030 |
| Accumulation or explicitly non-primary | CAL006, 020, 032, 087 |
| Competing scales | CAL093 |
| Tentative sub-mm limit | CAL073–079 |
| Other question marks in the reported thickness | CAL052, 081, 085, 086, 099, 100, 101, 107 |
| Uncertain ash identity | CAL080 |

This gives **134** Van Eaton observations and **183** in the combined sensitivity, with 123 point estimates, 50 ranges, six upper and four lower limits. The stress test intentionally removes some informative but uncertain observations. Omitting doubtful reports may itself select on thickness, date, transport distance and accessibility. The candidate retains approximate readings, parenthetic extremes outside the chosen main range, and a mixture of original and preserved reports. Neither the survey nor the conservative variant has uniform quality. An estimate from the latter alone cannot resolve which physical target generated the data.

## Geographic selection and nearby reports

[Local coverage at 163 feed positions](support.csv) · [Close pairs](close.csv) · [All 24 combinations of opposed bounds](opposites.csv) · [31 additional map localities](map-only.csv)

| Reinstated station | Vent distance, km | Initial bearing | Hull of prior 205 | Closest prior station | Closest other sensitivity station |
|---|---:|---:|---|---|---|
| Cz.18 | 391.44 | 55.78° | 32.93 km inside | CAL077 at 47.98 km | Cz.1 at 79.09 km |
| CAL002 | 210.61 | 88.05° | 16.38 km outside | CAL003 at 16.38 km | CAL003 at 16.38 km |

Adding these two sites changes sampling geometry as well as the number of likelihood terms. The largest empty bearing sector stays 238.97585° wide in all three rosters. The hull is planar, projected as described in [the replay notes](REPLAY.md). It shows one kind of extrapolation, with no guarantee of support inside the hull. Neither a site-discovery mechanism nor an inspection probability follows from these coordinates.

For two positive local thicknesses reported above $l$ and below $u$, a single accurately located, error-free contemporaneous field would require $T_1/T_2>l/u$. If its log is Lipschitz in distance with constant $K$, then $K>\log(l/u)/d$. CAL022 and Cz.n.a.2 give the largest such diagnostic across the ten opposed limits, a ratio above 20 across 6.382 km or $K>0.4693$ per km. The measurements are dated 2 July and 30 April. Identical date labels also do not guarantee simultaneous observations. On 30 April, Cz.19 and Cz.n.a.2 would require a ratio above 100 across 32.708 km. These implications test the stated idealization. They cannot be imposed as constraints on a smooth regional field in a noisy local-bed model.

A close pair prompted this investigation. **Cz.7** has 2–3 cm on 28 April, S3 row 9, with no local surface metadata. **R-C30** has 1.30 cm in `reckziegel.csv` row 31. September 2020 is the date of the communication in Mingari Figure 2, with the field date unresolved. Their separation is 13.106 m at feed coordinates and 13.154 m using S3. A common error-free local field at the latter positions would need a log contrast of at least $\log(2/1.30)$ in that short distance. Its scale cannot be inferred reliably without tighter location and surface controls. [Reckziegel et al., Table 2](https://doi.org/10.1016/j.jvolgeores.2016.04.033) lists c1–c24 with swapped coordinate headings. Rechecking the printed pairs against all 45 archive rows yields 22 unique matches within 0.0001° per axis with matching amounts. None identifies C30. The closest printed position is c18 about 24.60 km away. No inferred crosswalk to an observation in [Romero et al. Figure 1](https://doi.org/10.1016/j.jvolgeores.2016.02.027) has been used.

All 46 previous pairs within 150 m remain within that distance after updating the 163 Van Eaton positions to S3. CAL026 and R-C41 are 7.56 m apart and report 0.3 cm each. Keep the possible repeat linked. The 31 new map positions add one pair under this screen, CAL106 near 632, without a new thickness.

Six of those additional positions have grain-size measurements. EJ-Cochamo is within the empty bearing sector and EJ-SanCarlosNuble is farther from the vent than any quantitative station here. The latter carries a contamination warning. Two other positions mention density-current material or a pumice heap, two have only a question mark in F, and 21 lack even those clues in the examined fields. A sampling location, grain diameter, plotted symbol or blank response does not establish ash thickness, a negative survey or a detection limit. Independent site logs, sample provenance and evidence of preservation would change that assessment.
