# Chaitén • the 2008 fallout and its later preservation

**The current candidate has 330 distinct sites.** [Lago Teo](teo/README.md) contributes one tabulated 3 cm lake bed. Its [registered comparison](teo/influence/README.md) retains the conflicting graphic, a 2 cm reading, and omission. The three alternatives give 0.38118–0.38142 km³ for the integral of the median preserved thickness. They do not measure loss or focusing. The [fitting table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-teo-fitting.csv) and [reported table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-teo-reported.csv) supersede the coastal edition for this target. The [two reconstructed β loads](loads/README.md) also yield 330 sites in a different experiment. Distinguish these by evidence ID and input digest.

## The coastal observation before Lago Teo

The 328-site field gave a [new-bed median](west/challenge/README.md) about 238 times smaller than the estimate at Chumildén. Adding this one location raised the [median map integral](west/influence/README.md) from 0.33986 to 0.38122 km³, with most of the increase east of the vent. Neither computation establishes how or when the ash got there. The [wind, image and station tests](west/transport/README.md) constrain its possible history. A [separate retention study](retention/README.md) tests whether plantation measurements can be identified from the published plots. The [coastal comparison packet](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/chaiten-coast/README.md) preserves the intermediate field for both studies.

**329 sites with the [coastal extension](west/CHECKLIST.md).** A 2 June 2008 technical report adds one estimated 2 mm fine-ash deposit at Chumildén, 37 km NNW of the vent. The [extended reported input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-coastal-reported.csv) and [fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-coastal-fitting.csv) preserve all earlier records in order. Read the [additional decisions](west/additions.csv) alongside the original ledger. The previously empty northern 25–50 km band now has one estimate with unresolved timing and wind redistribution. Keep the [pre-inclusion comparison](west/PLAN.md) separate from the result conditioned on this observation.

## The 328-site survey before Chumildén

**328 distinct observation centres.** These are estimates of bulk fallout thickness preserved when the surveys reached each site. Most of the deposit formed during the first week of May 2008. Argentine measurements span May and June. On the Chilean side the January 2009 sections include variable amounts of later ash. Selected later exposures and forest transects extend the record into 2012. Erosion, compaction, renewed deposition and wind redistribution can all change this quantity. A map fitted to these observations cannot isolate the 6 May plume, a synchronous fresh blanket, dense-rock equivalent or total magma output.

[Reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-composite-reported.csv) · [Fitting survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/chaiten-2008-composite-fitting.csv) · [Full evidence ledger](localities.csv) · [Sources and recovery](../../sources/chaiten-2008/README.md) · [Search record and open questions](SEARCH_AND_GAPS.md)

| Evidence used once | Centres | Reading |
|---|---:|---|
| Watt Appendix G | 196 | 187 estimates and nine inferred ceilings |
| Martin supplementary stations additional to Watt | 14 | 13 estimates and one inferred ceiling |
| Alfano thesis, named sections | 65 | 30 sums, three ranges and 32 minima |
| Named sections with a blank thesis column | 2 | F26 and F30 from the published map |
| Additional symbols with numerical labels in the composite map | 37 | Eight diamonds, 24 southern circles and five near the vent |
| Swanson transects and nearby sections | 11 | Six estimates, three minima and two ranges |
| Pierson exposed deposit | 1 | Eroded section minimum |
| Major buried basal ash | 2 | Early fall ranges |

The [survey receipt](provenance.json) records 275 measurements, ten upper limits, 36 lower limits and seven intervals. The [reported minimum convention](../../../docs/methods/reported-minimum-fitting.md) fits each minimum at its positive endpoint. Inspect `Reported_lower_limit_cm` in the fitting file and the original operators in the ledger. The upper limits and intervals retain their censoring. Unknown measurement errors stay blank. No bulk density or contour value enters these observations.

## How to trace a site

Start with `EvidenceID`. In [localities.csv](localities.csv), `id` identifies one of 1,223 candidate or linkage records. Follow `accepted_id` to the decision used for that physical site, `linked_record` to a related or competing reading, `reference` to the paper and `position_source` to the coordinate source. The raw field, profile and decision together distinguish readings from conditional bounds. Use [the visual index](visual-check/README.md) to locate a symbol, [map calibration](GEOMETRY.md) to reconstruct its coordinates and [the sections audit](sections/README.md) to compare a whole bed with the corresponding map label. Site positions in [Tables A3.1–2](polar/README.md) take precedence over map symbols, modelled vent distances and the publication's polar columns. The fixed vent is the [Global Volcanism Program Chaitén record 358041](https://volcano.si.edu/volcano.cfm?vn=358041), 42.8349° S, 72.6514° W.

For example, Fig. 5c path 395 reads 18.0 cm. Its linked station RA07 has an approximately 23 cm section in the text and more than 23.4 cm when the non-overlapping layers in the thesis appendix are combined. The 18 cm value also appears as an earlier subtotal. `AC-RA07` is the sole accepted entry. The [edition comparison](revisions/README.md) explains why an earlier reconstruction could reach different conclusions even with the same number of sites.

There are 76 additional located [archive probes](archive-sites.json), including 40 occurrence records and 36 unresolved readings. They do not constrain the fit. [Survey coverage](coverage.csv) counts both kinds of records by distance and bearing. The 25–50 km band has only seven fitted stations, in the south or southeast. The western half has little support outside the near field. Even a numerically precise whole-Earth integral depends on extrapolation there. The [68 retained short baselines](near-pairs.csv) list all pairs separated by at most 1 km. Overlapping map footprints warrant checking the provenance before treating two centres as independent field evidence.

## Argentine deposit and low-end recovery

[Watt (2010)](https://doi.org/10.5287/ora-qzmygz1yg) gives coordinates and estimates in mm for [196 stations](../../sources/chaiten-2008/Watt-G.csv) on pp. 353–355. The text reports 227 survey sites. A [point-by-point check of Fig. 5.3](watt/README.md) identifies 227 distinct plotted field symbols, including four other numbered sites found in Martin and 27 without a confirmed field code. Seven of those 27 have later map thicknesses. Ten positions in the [Martin surveys](../../sources/chaiten-2008/Martin-S1-S2.csv) have both June and January readings under a second set of codes. Use the earlier reading once. [Martin et al. (2009)](https://doi.org/10.1016/j.jvolgeores.2009.04.010) supplementary Tables 1–2 also contain five new numbered sites. One of the ten revisits, A-10, has the same June value as 30-06 just 37 m away and is treated as a probable repeat. The [crosswalk](argentina-matches.csv) shows identical thickness for all 42 same-code comparisons to 41 Watt stations. Rounded positions agree within 75 m. This checks the mm unit and the register linkage. Those readings share a survey lineage.

The short baselines 07-02 / 30-11 (86 m) and A-09 / 30-05 (199 m) have different values and positions under different names. Retain both candidates in each pair. Also check 05-06 / 05-07 (146 m) by omitting one centre per pair. The [photograph coordinates](../../sources/chaiten-2008/Watt-photos.csv) provide useful locality checks but no additional measured section.

Watt pp. 164–166 describes patchy, rain-affected ash below 0.5 mm and an assigned <0.1 mm category where material survived on leaves. The register does not identify individual collection surfaces. The nine 0.05 mm entries plus Martin 31-17 use the exact half-step of that category. We interpret these ten as **inferred** ceilings of 0.1 mm (0.01 cm), preserving the nominal 0.05 mm in the register. Eight Watt cases lie near the far eastern or northern margins. The relatively proximal 06-22 is an important exception. There is no surviving evidence that all ten were recovered from leaves. A literal half-step, omission and the effect of losing thin stations require separate tests. Keep explicit 0.10 and 0.15 mm estimates at their printed values. No global detection limit or zero contour follows from the sampling difficulties.

## Near-vent deposits and repeated surveys

The [proximal crosswalk](proximal.csv) joins direct grid positions, the thesis columns, layer and total labels, text, scaled logs and accepted observations. The [sections audit](sections/README.md) explains two proposed corrections, the status of traces, differences between early and complete totals and the reasons to preserve the literal data. [Differences in polar distance](polar/README.md) are measurable even without choosing a vent. Use the tabulated UTM coordinates for all 67 named observations, including the two map-only thicknesses.

In [Alfano et al. (2016)](https://doi.org/10.1007/s00445-016-1040-5), SM1.A and SM2 recover 22 proximal and 42 distal sites. The [mass crosswalk](mass-crosswalk.csv) joins the supplementary PDF to the workbook and the earlier survey. Of the two proximal disagreements, CH71 and F23 agree with the thesis UTM values in the workbook. The 42 distal mass numbers headed g/m² agree within rounding with 0.997 times the Watt thickness in mm. For a density of 0.997 g/cm³ that product is in **kg/m²**. The [component-load audit](loads/README.md) shows that the proximal loading column has a different unit problem. Inverting three separate grain-size fractions at the study’s assumed density recovers all 20 directly recorded β thicknesses. Two additional values, about 1 cm at F23 and 17 cm at F43, would concern a single layer. They remain conditional because the station metadata conflict across the paper, maps and workbook and a bulk density is required. The [distal checks](loads/crosschecks/README.md) find a duplicated cumulative particle sequence. This does not change either underlying thickness in Appendix G.

For Fig. 5, the source of the 229 diamonds is the same survey lineage. Two hundred can be matched to the field registers. Of the remaining 29, eight have usable labels and 21 remain unresolved. The 29 additional circles have numerical labels. [Label associations](visual-check/README.md) remain weakest around Futaleufú. The absence of a numeric label at a field symbol or a blank area of a map supplies no upper limit.

The [330-site alternative](supplementary/README.md) adds the two recovered β components as inferred minima. It preserves the full 328-site baseline for comparison, checks the alternate published locations at both sites and tests each addition alone. The nearest two sections demonstrate that layer β can be considerably thinner than the full composite.

## Independent exposures and limits on material attribution

[Swanson et al. (2013)](https://doi.org/10.5027/andgeoV40n2-a10), Tables 2 and 4, give [18 entries at 15 plots](../../sources/chaiten-2008/Swanson-4.csv). Revisit rows with no further thickness supply no second estimate. Full vertical gravel and sand at TB02 and TB03 and the fallout means at TF04–06 enter directly. TF01 and TF02 have distinct means but unresolved positions at one symbol. Their local 6.7–7.7 cm range represents the two plots once. TB01 has 22.1 cm total including 15.8 cm gravel near evidence of a downburst. Allow 0–15.8 cm of the gravel to be primary fall. This conditional 6.3–22.1 cm range assumes that the sandy cover is intact and from fallout. Omission and full vertical gravel are both useful alternatives.

The 75+ cm BR01 plot deposit is a minimum on a **mixture** of blast and fall. It supplies no minimum for fallout alone. A separate 10 cm fallout cap 50 m below the rim (pp. 369–370) is a component minimum in the vicinity of the BR01 transects 30 and 60 m below the rim (p. 365). Its exact position is uncertain. OP1 retains the 50 cm β layer at the Rayas confluence as a minimum. At OP4 the text exceeds 50 cm while the caption gives roughly 50. OP5 is a 4 cm forest reading. Floodplain burial, blast plots, a ≥3 m pyroclastic density current and unresolved mixed deposits cannot supply quantitative fall constraints. See the [individual sections](../../sources/chaiten-2008/sections.csv).

[Pierson et al. (2013)](https://doi.org/10.1007/s00445-013-0723-4), Fig. 2a, shows a 53 cm section at the East Fork in a basin with documented erosion. We retain it as a minimum without restoring a regional loss. Its Fig. 1 position is more than 3 km from OP4. The ~1 m divide mantle in Fig. 2b lacks a unique tie to the white mark. In Fig. 2c the 15 cm refers to a pencil. A face scaled from the pencil would be sensitive to perspective and basal contact placement. Both remain unresolved and have explicitly exploratory variants.

[Major et al. (2013)](https://doi.org/10.5027/andgeoV40n2-a09), Fig. 12 C and D, identifies 5–10 and 7–13 cm of basal grey ash on the pre-eruption surface. Retain only deposit 2 below the diamict. These early sections predate further ash and could be truncated. Treat their ranges as conditional on preservation and check the lower endpoints and omission. Section A includes up to 2 cm over another ambiguous deposit. It supplies neither a positive minimum nor a ceiling on the entire fall.

The [September 2009 forest survey](forest/README.md) contains a verbal depth near the combined TF01 and TF02 marker. The map position disagrees with the stated distance from the dome and the elevation by more than 1 km and 400 m, respectively. We test its millimetre-scale reading separately. Disturbance and tree survival alone give no numerical bounds.

## Reproduce and reopen

Run from the repository root with the project dependencies. The first checks regenerate the principal and comparison tables in memory and check all source hashes. Optional extraction from original works, including the recoverable private review plates, is documented in [the source register](../../sources/chaiten-2008/README.md).

```sh
python -m benchmarks.andes_chaiten --verify
python -m benchmarks.andes_chaiten_visual --verify
python -m benchmarks.andes_chaiten_layers --verify
python -m benchmarks.andes_chaiten_watt --verify
python -m benchmarks.andes_chaiten_loads --verify
python -m benchmarks.andes_chaiten_grains --verify
python -m benchmarks.andes_chaiten_forest --verify
python -m benchmarks.andes_chaiten_supplementary --verify
python -m benchmarks.andes_chaiten_revision --verify
python -m benchmarks.andes_chaiten_polar --verify
python -m benchmarks.andes_chaiten_west --verify
python -m pytest -q tests/test_andes_chaiten*.py tests/test_chaiten_polar.py tests/test_chaiten_rounding.py
```

A primary register for the additional diamonds, phase-resolved surveys at the ambiguous Chilean sites or a site key for the Argentine leaf-only readings could materially change the analysis. Retain these candidates when revising the evidence. Check the [survey search history](SEARCH_AND_GAPS.md) before treating an older compilation as complete.
