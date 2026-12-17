# Which Hōei measurements could cover the whole eruption?

**Keep the plotted totals at TKGH01 and ASAH02 out of a full-deposit fit.** Close numerical matches suggest where to look for both sections. The bed boundaries undermine a direct translation into later phase names. Reordering the first 32 whole-sequence measurements cannot resolve even the phase-only discrepancy. That conclusion depends on which sites belong in the comparison.

[Source readings and reconciliation](READINGS.md) · [Map neighbours](neighbours.csv) · [Profile comparisons](profiles.csv) · [Station minima](stations.csv) · [Assignment tests](capacity.csv)

## Two possible sections

The 1984 paper draws anonymous crosswind sections. The 2011 archive gives station names and repeats some numbers across files. The 2015 inversion plots phase and whole-sequence (HS) observations. The reports can share fieldwork. We are testing whether the same surviving airborne sequence could account for these records. None of these comparisons measures the original deposit lost to erosion.

![At T6 the 3 cm match for F falls in Ho-III. At T1 the 35 cm match for files K to M falls in Ho-IV. Three T6 intervals are unmatched.](profiles.svg)

The coloured groups follow the connecting lines in [Miyaji (1984), Fig. 3B, p. 20](https://doi.org/10.18940/kazanc.29.1_17). Files identify where each number appears in [Supplement 2](../../../sources/fuji-1707/README.md). A sequence of file letters denotes one repeated label. The comparison tests the numbers as centimetres despite their printed mass suffix. The later subdivision places A–B in Ho-I, C–F in II, G–M in III and N–Q in IV. See [Miyaji et al., March 2011, pp. 221–222](https://nihon-u.repo.nii.ac.jp/records/2003942) and [Miyaji et al. (2011), §3 and Figs. 4–7](https://doi.org/10.1016/j.jvolgeores.2011.06.013).

### TKGH01, loc-id 18

The six numbers **8, 2, 10, 3, 35, 80** match T6 bands 1, 4, 5, 6, 8 and 9 from the base. The largest difference is 0.70 cm. Of 56 assignments anchored at the base, only this one fits with all contacts within two pixels at fixed scale. Three intervening bands measure about 4.1, 10.0 and 5.2 cm. These are useful targets for a log search. Assigning them to the three blank B, C and G files by elimination would assume the disputed correspondence.

* **A boundary fails.** The 3 cm match to F is a dotted band (ash, key 7) immediately **above** the line separating II from III. In the later description F ends II with coarse scoria. Moving the boundary up one band would change the group totals by 3 cm. A field description or revised correlation is needed to justify this. The apparent agreement of the last 80 with IV depends on a faint line and the upper soil contact.
* **Three possible sums differ.** Counting each KML group once and assuming disjoint coverage gives 138. The nearby [whole mark A038](../miyaji-visual/A.md#a038) reads 153 cm. T6 reaches 156.8 cm. Allowing ±2 pixels at the top, base and ruler ends gives 154.6–159.0 cm. Stopping at the tips of the soil hatching instead gives about 151 cm, with no continuous contact there. Do not choose a top to force agreement.
* **Two explanations give the same HS tick.** HS ordinal 14 corresponds to 15.33 ± 0.38 cm. Under the earlier preferred alignment, the four plotted phases A, D, E and F sum to 23.05 cm. Only D+E+F among their subsets can reproduce the HS tick. This works in [28 of 46 alignments](../../../../tests/test_pacific_hoei_totals.py), when the missing F comes after TKGH01. An earlier omission gives F about 4 instead of 3 cm, and an omission here leaves F unmeasured. Neither case has a compatible subset of the remaining measurements. These counts carry no probability weights.
* Entering 153 as kg/m² under the authors' density would also reproduce the HS tick, equivalent to 15.3 cm. Neither mechanism is established. No HS tick anywhere in the 101 includes 153 cm at rendering precision. That test holds the printed 153 fixed. It says nothing about nearby field values. See [all tick matches](alternatives.csv).

### ASAH02, loc-id 9

The apparent HS value of 0.77 ± 0.38 cm is compatible with A alone. The nearby [whole mark A012](../miyaji-visual/A.md#a012) reads 60 cm and T1 reaches 60.3 cm. The grouped numbers 10, 15 and 35 add to 60 before accounting for A.

T1's upper bands match 15 and 35 closely. The **35** occupies K, L and M files in the archive, all in III, while the drawn band is **IV**. Even the entire drawn III is only about 15 cm. The lowermost band may combine both pumices. Holding the printed numbers exact, fitting 1 and 10 separately would require moving a contact at least 2.425 pixels in the [joint check](contacts.csv). Combining the first two drawn bands permits either 10 alone or 11 within two pixels. Even the separate interpretation could fit if the reported 10 stood for 9.7 cm. That hypothetical change reduces the required movement to 1.93 pixels. There is no evidence for that rounding rule. The drawing cannot decide whether A was counted twice. Neither 60 nor 6 cm reproduces this site's HS tick.

## How distinctive are the links?

The [contact search](CONTACTS.md) was prompted by these two examples. It used no positions, whole-map readings or HS totals for ranking. For each of 24 stations with a positive A, a group and at least four positive numbers, compare all 13 profiles without scale breaks. Match A at the base, then each number to one later interval in order, allowing skipped bands. Minimize the largest absolute error. Of 312 pairs, 102 have too few bands. The different numbers of labels and available intervals make the rankings descriptive.

| Station and drawing | Largest error (cm) | Next drawing for this station | Next station for this drawing | Without largest non-basal number | Literal suffix scale |
|---|---:|---|---|---:|---:|
| TKGH01 and T6 | 0.70 | T3, 49.86 | RGZ01, 3.95 | 0.52 | 9.05 |
| ASAH02 and T1 | 1.48 | T6, 7.52 | FJ200(356), 10.01 | 1.48 | 31.51 |

These were the closest two pairs. Only two stations have short enough sequences for T1. Both target pairs still rank first for their respective station and drawing after the omission. Halving the range of cumulative residuals within each run of adjacent matched bands gives the smallest maximum movement of a shared contact at fixed scale. T6 needs 1.39 pixels. No test here establishes that every label measures a distinct interval.

The [distance check](neighbours.csv) uses the 1984 graticules without learning from thickness. Fig. 4A is whole, Fig. 4B is basal. With the Tokyo grid converted to WGS84, 14 of 32 stations and their nearest marks on both panels select each other within 500 m among 96 stations, 44 whole and 75 basal marks, with the two marks paired on the original maps. The same 14 pass at 1 km. Using the printed grid as WGS84 gives four and 14 respectively, with changes of membership. Each gap is relative to the nearest mark, with a negative reverse gap when another station is closer. Of the 14 primary candidates, 12 have grouped labels, all 12 HS upper endpoints fall short of the map total, and ten of those 12 have matching basal numerals. The ungrouped control SBS03 also falls slightly short. The other ungrouped site, F5, has HS 148.33–149.10 cm against 142 on the map and a basal numeral of 25 against 20. Distance and a matching basal bed cannot prove the same pit or top.

| Candidate | Whole / basal marks (cm) | Tokyo grid distances (m) | Alternative distances (m) |
|---|---|---:|---:|
| TKGH01 | A038 / B063 (153 / 8) | 208 / 265 | 508 / 573 |
| ASAH02 | A012 / B012 (60 / 1) | 475 / 475 | 933 / 933 |

The [section positions](../miyaji-columns/positions.csv) assume a 12 km arc. From the opening vent T6 misses TKGH01 by 1.22 km, barely closer than Ichikizuka at 1.31 km. T1 misses ASAH02 by 0.56 km. From crater III different stations are closer in both cases. The section drawings do not key the map dots.

## Could the plotted totals simply be out of order?

The [plot recovery](../magill-review/README.md) paired map and measurement marks by drawing order. We kept its phase ordering, including all 46 alternatives for a shared D cell and a missing F mark. We then discarded the HS measurement order. The first 32 positions are the earlier study's block with detailed phase coverage. Its membership depends on the inferred ordering. Each test uses a common section, nonnegative additive beds, 10 kg/m² per cm and ±½ plotting tick per measured abscissa. A missing measurement imposes no positive requirement.

**Even omitting D and F entirely**, 30 sites require at least 17.9 cm from the remaining plotted phases. Only 29 of the first 32 HS records can reach it. The three smallest HS upper limits are 1.15, 5.75 and 15.72 cm. Only ASAH02 and HRN01 have phase minima below 17.9. A permutation within those 32 therefore cannot rescue them all. This extra check avoids both uncertain phase assignments.

| Site minimum | Failures in published order¹ | Fewest failures after any permutation of 32 | Smallest common extra allowance for all 32 (cm) |
|---|---:|---:|---:|
| Plotted phases only | 1–8 | 1 | 4.21–8.20 |
| Also cover largest single group at one tenth | 2–9 | 1 | 4.21–8.20 |
| Also cover largest single group as cm | 6–13 | 3 | 21.25 |

¹ Inferred from the plotted order. Ranges cover the 46 phase alignments. In the previously preferred one (D at 31, missing F at 91) these counts are 1, 2 and 6. The group checks take a maximum with the phase minimum, so they never require adding possibly overlapping labels. Neither scale is verified globally. In the cm case under that alignment, 22 sites require at least 60 cm and only 19 records reach it.

For each threshold count the site minima at or above it, subtract the number of available HS upper endpoints that reach it, and take the largest positive difference. At least that many sites must go unmatched. Dropping that many largest requirements suffices, since then every remaining requirement is covered by the corresponding upper endpoint in descending order. With no drops, the largest positive difference between sorted depths gives the minimum allowance added to **each HS upper endpoint**. Field errors can exceed these arithmetic thresholds. [All trials](capacity.csv) use exact fractions before rounding for display. Tied measurements count once per plotted record.

**The roster matters.** With D at 31 and F missing at 91 a single exchange of HS 14 and 33 would cover every phase minimum through 33. YZK01 at 33 has only about 1 cm plotted for A and an apparent total of 42.16 cm. This is a counterexample to extending the impossibility result. It gives no reason to exchange the observations. In a further exploratory check all 52 positions in the ordered KML block can be covered by permuting their 52 totals, even with the group checks. Allowing the initial 32 sites to draw from all 101 records also removes every shortage. Such arithmetic ignores geography and may include historical depths.

## Decision and replay

Keep the [released Unit A observations](../../fuji-1707/README.md) unchanged. Preserve the two HS records as unresolved, the older whole marks as separate surviving-section evidence and the group labels as alternatives. A joint phase model should keep unknown coverage distinct from an observed sum. Reopen with the keyed pit logs, the earlier-to-later bed concordance, or the actual inversion inputs with their section definitions. Prioritize the II/III contact at TKGH01 and the identity of the upper 35 at ASAH02.

The [first design](PLAN.md) was recorded at `894af49d40fe93cceebd03cc8bfb36db626e0c1d`, the [exploratory extension](CONTACTS.md) at `de43e718052e8965c8954ee74855f76e2847e14c`. Use the project Python environment from the repository root.

```sh
python -m benchmarks.pacific_hoei_magill --verify
python -m benchmarks.pacific_hoei_groups --verify
python -m benchmarks.pacific_hoei_miyaji --verify
python -m benchmarks.pacific_hoei_columns --verify
python -m benchmarks.pacific_hoei_totals --verify
python -m benchmarks.pacific_hoei_contacts --verify
python -m pytest -q tests/test_pacific_hoei_totals.py
```

The [matching code](../../../../benchmarks/pacific_hoei_totals.py) and [contact code](../../../../benchmarks/pacific_hoei_contacts.py) regenerate the tables and diagram without `--verify`. For the independent scan check, also run the columns and contacts commands with `--article /path/to/1984.pdf` and Poppler installed. See [source identities, counterexamples and access](READINGS.md).
