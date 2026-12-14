# How much thickness can change over a few metres

[Sources and replay](../../sources/grimsvotn-2011/README.md) · [Exploratory design](DESIGN.md) · [Control figure audit](FIGURE.md) · [Slope and vegetation comparisons](TERRAIN.md) · [Katla 1918 study](../katla-1918/README.md)

At Kálfafell, Iceland, the preserved 2011 Grímsvötn ash was thicker in **39 of 43 hollows** than on the adjacent frost hummock crests. The mean paired difference was **30.56 mm**. The two positions belong to the same 56 m² survey area, with the same eruption and almost the same distance from the vent. This small-scale variation can be as large as a regional thinning signal. A sampling plan that favours hollows will give a different estimate from one favouring crests.

**Use these records for preservation and sampling research only.** The thicknesses are later soil and tephra observations from selected places. The study areas were chosen for vegetation, ground form or exposure. Compaction, loss, reworking, trapping and the initial deposition pattern are confounded. A later measurement need not even be a lower bound on fresh fallout. No plot here becomes a new station in an atmospheric field, no layer thickness is imputed from a grain size and no volume is estimated.

This audit was carried out on 14 December 2026 UTC. The [design](DESIGN.md) records what was already known and which sensitivity checks were planned. The numerical figure comparison, alternative zero treatments, companion-file label checks and Morison archive analysis followed exploratory inspection. The sources are public and unblinded. Use the post-inspection checks to diagnose uncertainties.

## What each row represents

The [annotated worksheet ledger](control-ledger.csv) retains 1,171 reported quantities and their original cells in [six transcribed worksheets](../../sources/grimsvotn-2011/worksheet-values.csv.gz). The [series summary](control-summary.csv) includes every printed zero. Two columns of 43 means represent 86 position averages across 258 face readings. The other columns include an unresolved sheet with no unit.

| Code | Layer and field date | Observation support | Documented location or limitation |
|---|---|---|---|
| GC | Grímsvötn 2011, survey in June and August 2019 | 43 paired means, each side the average of three faces measured to 1 mm | Kálfafell C, 63.96539° N, 17.66521° W. The source gives a site location only. |
| GC1 | Grímsvötn 2011, July 2015 | 400 positions at 5 cm intervals | Blómsturvellir, 63.96° N, 17.67° W. The 20 m grassy section is associated with an erosion scarp. |
| GC2 Sheet1 | Grímsvötn 2011, June 2014 | 40 quadrats of five readings each in moss heath | Kálfafell Km, 17.65° W. The detailed study gives 63.97° N and the later supplement 63.96° N. |
| GC2 Sheet2 | Katla 1918 label, survey date unresolved | 45 entries with 10 printed zeros | Nine shared quadrat labels. Neither a location nor a unit can safely be transferred from Sheet1. |
| GC3 | Grímsvötn 2011, June 2014 | 120 grass sward readings. The archive lacks the pit keys. | Kálfafell Kg, 63.96° N, 17.66° W. No geographic order inferred. |
| HC | Hekla 1947, May 2015 | 320 entries on a stable transect, with conflicting metadata | Hamragarður area. Millimetres and order provisional. [Read the discrepancies](FIGURE.md). |

GC, GC1 and their headings state millimetres. For GC2 Sheet1 and GC3 this unit comes from the nearest-millimetre method in Cutler et al. (2016, *Progress in Physical Geography*, lines 203–207), explicitly linked by Thompson et al. and thesis Appendix B. Cutler Table 1 describes 50 × 50 cm quadrats, spaced 5 m apart over 35 × 20 m at Km and 35 × 10 m at Kg. Each exposed edge was measured five times at about 12.5 cm spacing. The later control description calls Kg a transect of 24 pits. Keep its 120 values without assigning consecutive rows to individual pits. The earlier Blómsturvellir quadrat surveys and the later 20 m scarp section differ in date, method and coarse location. The primary survey is a better source for the quadrat layout than a secondary control summary.

### Pairs from one patch

The rows labeled `raw thickness` already contain the three-face means, consistent with the field protocol and fractional thirds. The other 2019 clusters were Hekla 1947 sites A and B at 63.61377° N, 19.96193° W and 63.62294° N, 19.98391° W. The paper counts 50 and 43 hummocks there. At B, only four crests had a measurable layer, from which grain samples could be taken. The supplied paired thickness workbook covers C only. The figures do not provide a keyed A or B table. No zero is supplied for a missing B crest.

1. The two columns of the GC workbook align by row with successive crest and hollow depths in `medianPSA_thickness_G2011.csv`, within 0.005 mm at all 86 positions. All 86 accompanying median grain sizes agree exactly with numbered positions 1–43 in `Median_Kal_um_gravistat.csv`. The latter supplies an important order check. It is a companion file from the same study. See [linked source rows](grain-rows.csv) and [each pair](hummocks.csv).
2. Another file, `Mean_kal.csv`, has a `mean_thickness` column on 43 similar IDs without an explicit unit. On the first crest the entry is 145.6 alongside a 27 mm depth and 154 µm median grain size in the numbered crosswalk. If interpreted as mm, 35 of 43 crest entries exceed the maximum archived crest thickness of 98⅔ mm. One entry for a hollow exceeds the entire measured range. Preserve this column as an unresolved quantity. The filename, labels and similar row count cannot override the explicit unit and matched observations.
3. The [pair summary](hummock-summary.csv) gives a mean of 37.64 mm on crests and 68.20 mm in hollows. Four pairs reverse this ordering. Median paired difference is 27 mm, median of within-pair ratios 1.778 and ratio of the two means 1.812. These answer different questions. The paper’s integer ranges for C appear coarser than the fractional means in the archive. No adjustment was made.

These are conditional contrasts on selected hummocks. Neither the soil area represented by each position nor its share of the original fallout surface is given. Weighting crests and hollows equally across this landscape would require evidence beyond paired sample counts.

### Shared quadrat labels and zeros

The [key crosswalk](quadrat-keys.csv) preserves row numbers on both sheets. Quadrats 8, 9, 10, 17, 23, 26, 27, 32 and 35 have the same five ID labels on each. In a comparison of all 40 × 9 five-entry vectors, only quadrat **17** matches exactly. Sheet1 C82–C86 and Sheet2 C17–C21 both read 9, 0, 11, 7, 8. The [quadrat check](quadrat-check.csv) records these comparisons and the three all-zero G2011 groups 22, 37 and 38. A shared entry or a shared field context is plausible. The numbers alone cannot establish which layer was measured at quadrat 17. Keep both printed versions. Exclude Sheet2 from thickness interpretation. See [further Katla evidence](../katla-1918/SEARCH.md).

Cutler et al. described two quadrats on wholly eroded surfaces and the absence of G2011 at exposed unvegetated sites. This helps explain some zeros without identifying specific quadrats. The 18 zeros on Sheet1 could describe layer loss, field coding or other local conditions. They cannot establish where no tephra fell. The [zero and duplicate sensitivity](quadrat-sensitivity.csv) compares the printed values, only positive readings and omission of wholly zero quadrats, each with and without the shared vector. Report sample SD divided by the matching mean for each coefficient of variation (CV).

| Km reading treatment | Readings | Mean, mm | Reading CV | Quadrats contributing | Lowest quadrat mean, mm |
|---|---:|---:|---:|---:|---:|
| As printed | 200 | 29.91 | 0.498 | 40 | 0 |
| As printed without 17 | 195 | 30.50 | 0.479 | 39 | 0 |
| Omit wholly zero quadrats | 185 | 32.34 | 0.392 | 37 | 7 |
| Positive readings only | 182 | 32.87 | 0.367 | 37 | 8.75 |
| Positive readings without 17 | 178 | 33.41 | 0.349 | 36 | 14 |

A check against the earlier study is informative. Cutler Table 2 gives a Km CV of 0.37. Its Fig. 6 shows a lowest plotted quadrat mean near 0.009 m and a median near 0.035 m. Positive-only values retaining quadrat 17 yield CV 0.367, lowest mean 8.75 mm and median quadrat mean 34.6 mm. The CV alone is inconclusive. Omitting both the three wholly zero quadrats and 17 also yields 0.37 when rounded, with a much higher minimum. Kg’s 120 entries give a CV of 0.183 compared with the table’s 0.19. Publication conventions, masks and editions remain uncertain. The later [Boreas control box](FIGURE.md) is a separate comparison. No preferred zero filter or duplicate correction is inferred from graphical agreement.

### What a short run of observations estimates

For each width `k`, compare all contiguous windows starting uniformly from 1 through `N−k+1` with a uniform subset of `k` distinct readings from the entire fixed sequence. The reference is the finite mean of the complete sequence. Simple random sample RMSE is `s × √(1/k − 1/N)` for sample SD `s` with denominator `N−1`. The window calculation averages squared departures from the full mean, including edge effects. Direct enumeration on a small population checks both procedures.

| GC1 readings | Nominal window length | Uniform subset RMSE, mm | Contiguous RMSE, mm | Range of window means, mm |
|---:|---:|---:|---:|---:|
| 20 | 1 m | 2.93 | 7.62 | 33.35–63.55 |
| 40 | 2 m | 2.02 | 6.24 | 40.20–60.70 |
| 80 | 4 m | 1.35 | 5.23 | 41.11–59.61 |

The GC1 sequence mean is 50.6525 mm. Even 80 adjacent readings perform worse for this target than 20 spread through the sequence. This example shows why a precision estimate based on the raw count alone can be misleading. The [complete diagnostic](transect-windows.csv) also gives HC under the explicit assumption of row order. It supplies no result for arbitrary order at Kg or the nested Km quadrats. Each transect mean itself may be biased for the initial deposit.

## Which observation is transferable?

[Slope, vegetation, sample units and location checks](TERRAIN.md) extend the comparison to four other tables and 86 modern preserved-layer sites. [Control figures and contradictory scales](FIGURE.md) account for the 100 versus 400 readings at GC1 and the Hekla transect discrepancies. The [source catalogue and commands](../../sources/grimsvotn-2011/README.md) support offline replication of the open data and hash-checked retrieval of all four publisher supplements.

A stronger test would match a dated initial observation with repeat plots at known offsets on several independently sampled surfaces. Record the measurement direction, footprint, local relief, vegetation and reason for every zero, including stripping or missing contacts. Preserve section, quadrat and site keys so validation can hold out the entire locality. Reopen the unresolved entries when original field sheets or the plot-selection code become available.
