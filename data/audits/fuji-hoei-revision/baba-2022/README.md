# Which deposit marks the start of the Hōei eruption?

The 60 cm bed at MK-4 and the 50 cm bed at MK-2 are particularly influential tests of **what** is being reconstructed. [Baba, Fujii, Yoshimoto, Chiba and Shibuya (2022)](https://doi.org/10.18940/kazan.67.3_351) give strong evidence that the local lower bed at MK-2, MK-4 and MK-5 is **probably Ho-Ib**. The earlier survey classed it as Ho-Ia. The revision should keep these observations, change their attribution and test the original interpretation as an alternative. The existing [released evidence](../../fuji-1707/README.md) remains available for comparison.

[Article and map receipt](../../../sources/fuji-hoei-revision/baba-2022/terrain.json) · [Map calculations](../../../../benchmarks/pacific_hoei_baba_map.py) · [Section and analytical calculations](../../../../benchmarks/pacific_hoei_baba.py) · [Tests](../../../../tests/test_pacific_hoei_baba.py) · [Map hashes](map-provenance.json) · [Unit hashes](unit-provenance.json)

## The stratigraphic challenge

**Miyaji's Ho-Ia and Ho-Ib** and the later **A and B** describe subdivisions of the first group of fallout. Baba et al. give their proximal units numbers from **1 to 9**. Equating the first preserved proximal bed with the initial fallout can give the wrong result. Compare pp. 354–357, 371–373 and 376, particularly Table 1, Figure 2, Figure 12, section 8.2 and conclusions 2 and 3. Table 1 records the old names against the proximal units. Figure 12 and the text identify the distal equivalents the authors argue for.

| Exposures | Evidence | Consequence for a reconstruction of Ho-Ia |
|---|---|---|
| Western edge of crater II, Loc. 1 and 2 | Unit 1 is 20–40 and 5–12 cm. A fine ash matrix encloses older clasts and pale juvenile pumice around 1 mm across. The authors infer a probable opening surge before or synchronous with the first white pumice fall. Unit 3 overlies it directly. | Neither an ordinary fallout measurement nor a reliable absence of fallout. Keep facies, order and position. |
| Loc. 4 near MK-2 and Loc. 5 downstream | Unit 2 is exposed only in fragments in the 2018 and 2019 fieldwork. It is 20–40 and 0–30 cm where observed. Brown and banded pumice rests on weathered ash soil or lava. The retraced Loc. 4 lacked a separate basal white layer. | Treat the thickness as evidence for the proximal equivalent of B. Do not turn a 0–30 range, an unconfirmed contact or a later visit into a measured zero for A. |
| [MK-2, MK-4, MK-5](../makuiwa/README.md) | The 1985 assignments placed the lower pumice in Ho-Ia and the overlying dark layer in Ho-Ib. Section 8.2 specifically names the 60 cm bed and >3 m dark layer of MK-4. The new interpretation places the latter material with proximal Units 3–4, broadly C–F. | Remove KML 40 and 60 and their map repeats B060 and B067 from a primary A survey. Treat B065 as a likely MK-5 observation of uncertain value, preserving a separate-exposure possibility. Do not change MK-1 or MK-3 on the authority of these named examples alone. |
| Loc. 3, erosion valley | At least 6 m of Unit 3 below about 10 m of Unit 4 and 4.5 m of Unit 5. Figure 2 ends within Unit 3. The text on p. 373 says Unit 3 overlies Unit 2 here. Section 3.2 details Unit 2 at Loc. 4 and 5. | Preserve the unresolved lower contact. The hot clast-supported material, possible recycling and incomplete base preclude a measurement of A. |

[Transcribed profiles](../../../sources/fuji-hoei-revision/baba-2022/sections.csv) retain units, descriptive ranges, observation qualifiers and source pages. [Field checks in cm](field.csv) use a repeated single value for an approximate or point reading and an empty upper endpoint for a reported minimum. The headings describe how the authors reported the values. The ranges are descriptive. The 20 cm maximum and 3 cm mean on p. 356 refer to **clast diameters**. Unit 4 includes material interpreted as a slope deposit in the early study. The possible reassignment of that material does not establish a complete upper section or a purely airborne origin.

The more diagnostic distinction on pp. 356–357 is internal texture. Brown Makuiwa pumice can have a pale, poorly vesiculated rim and black, glassy, well-vesiculated interior. The distal basal white pumice has more uniform colour and vesicularity. Poor sorting, lack of fines, large blocks and impact sags at Loc. 4 also weaken a regional thickness interpretation even under the older correlation. The authors interpret isolated white pumice, obsidian and brown or banded clasts in Unit 3 as probable recycling. Similar clasts appear higher still. A pale clast alone cannot identify an A bed.

## What remains uncertain

The mapped [locations and distances](distances.csv) support a correlation across the outcrops. They cannot establish direct resampling of each older pit.

* Loc. 4 is 121 m from the MK-2 diamond and 110 m from KML 60. The MK-2 diamond itself is 122 m from KML 60. The authors describe Loc. 4 as almost the same place as MK-2. These two exposures cannot be assumed identical on a scale where thickness varies across metres.
* The MK-4 diamond falls 66 m from KML 40. This is compatible with the [extent of the forest exposure](../makuiwa/registration.csv). The 1985 study reports 7 cm as well as 60 cm there. Earlier readings are still real field evidence.
* B065 falls about 11 m from the 2022 MK-5 diamond after the [local registration](../station-registration/README.md), 54 m with a 2.5 km exclusion around the controls and 487 m on the unadjusted historical graticule. The image and the survey can share locality information. These offsets cannot uniquely identify a pit.
* Resurvey Loc. 5 is about 193 and 210 m from the later KML MK-1 and MK-3 positions. Proximity to a section with only B at the base cannot settle whether A survived at a different exposure.

## A chemical check and counterexamples

Baba et al. measured 87 samples classed as essential material and 49 other blocks by X-ray fluorescence. Their [Table 3, p. 363](../../../sources/fuji-hoei-revision/baba-2022/xrf.csv) gives **15 representative analyses**. The samples include unlike materials. No Unit 1 white pumice yielded sufficient material for analysis. The [calculations](normalized.csv) sum ten major oxides, express them as weight percent on that sum and show an alternative silica calculation on the printed total. FeO* is all iron as FeO. Ignition loss is reported separately. The Sc through Ce columns are ppm. The largest difference between a ten-oxide sum and the printed total is 0.02 percentage point, consistent with rounding. A second reading confirmed all major oxides and totals for Units 2 and 3.

Table 3's single Unit 2 example, a banded pumice from Loc. 4, gives 65.90 wt% SiO₂ on a reported total of 98.95, or **66.6 wt%** after normalization. The authors report 60.7–66.6 for Unit 2, 57.5–62.8 for dark Unit 3 material and 53.1–57.6 for Unit 4. The Unit 3 obsidian and white pumice exceptions normalize to 67.8 and 71.5 on the oxide sums. These are precisely the materials for which prior deposition and recycling matter. The 2022 attribution combines field contacts, assemblage and those compositional trends.

Three cautions follow from [independent graphical readings](comparison.csv) with [native coordinates](../../../sources/fuji-hoei-revision/baba-2022/controls.json).

1. [Yoshimoto et al. (2004)](https://doi.org/10.2183/pjab.80.103), pp. 104–105, selected **homogeneous individual clasts** from 22 fall units at Dainichi-do. They avoided banded material. Their stated whole-rock cluster of 64.3–69.8 wt% SiO₂ covers all of Ho-I. Figure 1 gives visibly overlapping A and B spans at about 64–68 and 66–70, respectively. The calculation uses the outer ink limits of each set of touching points, subtracts a 5.5 px marker radius and scales by the 50 and 70 ticks. A pixel is about 0.125 wt%. There is no defensible count of individual analyses in a merged mark. The Table I values of 76.56 and 66.33 refer to **matrix glass** in separate bands.
2. The plus signs credited to Miyaji et al. (2011) in Baba et al. Figure 12 lie at about 64.3 and 62.2 wt%. The latter falls inside the 2022 proximal Unit 2 range and below the selected 2004 B cluster. Comparing a single selected clast, a visibly banded clast and a plotted representative value as if the same material had been measured would be misleading. The [March 2011 Nihon paper](../nihon-review/README.md) Tables 3 and 4 analyse later scoria. They cannot independently verify the two plus signs for A and B.
3. The Nihon paper pp. 232–234, Figures 8 and 9, plots **both colours in both beds**. For the visually classified 4.0–5.7 mm fraction, A has approximately 70% white and 14% brown pumice, B about 29% white and 59% brown. Figure 9 even gives different component densities between beds. The axis prints g cm⁻¹. Section 5.3 reports volumetric particle density in g cm⁻³. Interpret these values only as grain measurements, never as deposit bulk density. The bar percentages apply to a selected size class.

One further geographic check matters. The published Loc. 4 chemistry position is 32 m from its registered map symbol. The four Table 3 rows labelled Loc. 3 give coordinates and height identical to Ho-05. Those coordinates lie 5 m from the Ho-05 dot, **193 m from the Loc. 3 square**. Preserve both. A sample coordinate should not silently replace a section coordinate.

The [2004 scaled section](dainichido-2004.csv) gives approximately 18 cm of Ho-Ia, 39 cm of Ho-I and 438 cm overall. Compare the later [17, 35 and 502 cm](../nihon-review/units.csv) at DND and the [409 cm GSJ profile](../gsj-review/sites.csv) with a basal 17 cm at 031101-1. The earlier graphic range of 16–21 cm is from perturbing each contact and scale end by one pixel and rounding outwards. The earlier section has no coordinate beyond its place name and approximate vent distance. The [2002 chronology abstract](https://www2.jpgu.org/meeting/2002/pdf/v032/v032-p024_e.pdf) cited there uses historical accounts to time the four broader units. It supplies no additional position. Keep these profiles separate as records pending locality resolution.

## Dates test wood growth

[Table 2 samples](../../../sources/fuji-hoei-revision/baba-2022/charcoal.csv) and [printed 95.4% calendar intervals](../../../sources/fuji-hoei-revision/baba-2022/calendar.csv) are transcribed literally. The authors used OxCal v4.3 and IntCal13. A second reading confirmed the absence of minus signs in both δ¹³C entries. The [sign check](chronology.csv) treats the first age as uncorrected and the second, labelled calibrated in the table, as the fractionation-corrected ¹⁴C age used on p. 362. Conventional normalization to −25‰ gives a shift of −8033 ln[(0.975/(1+δ/1000))²] years. With printed magnitudes and negative signs, the shifts are −61.91 and +19.43 years, close to the observed −60 and +20. Literal positive signs give +862.14 and +784.96. Omitted signs are likely under that interpretation. Neither value has been silently changed.

Neither printed interval set includes 1707. The reported 160 ± 20 and 340 ± 20 years BP date **wood growth**. Under a fixed growth year of 1707, the [curve comparison](growth-year-check.csv) places the second sample more than 10 combined standard deviations from both Northern Hemisphere atmospheric curves. If that wood grew 75 years earlier the mismatch is under one. Loc. 5 supplied charcoal from a trunk without preserved bark. On pp. 368–369 the authors discuss inner wood and a tree already fallen before burial. The younger Loc. 2 result also has a better match for wood formed 25 years before the event than for new growth in 1707.

These checks use the [recorded IntCal13 and IntCal20 entries](../../../sources/fuji-hoei-revision/baba-2022/curves.json) from [Reimer et al. (2013)](https://doi.org/10.2458/azu_js_rc.55.16947) and [Reimer et al. (2020)](https://doi.org/10.1017/RDC.2020.41). Interpolate means and curve standard deviations linearly where needed, then combine curve and quoted sample errors in quadrature. The fixed age offsets demonstrate sensitivity to wood history. They do not estimate ring ages or calibrate an eruption posterior. The 1707 interpretation also depends on volcanic history, stratigraphy, historical observations and comparisons of remanent magnetization in other units.

## Locating the proposed opening

Use **138.7488° E, 35.3406° N** as a testable source proxy for the opening. The [coordinates](symbols.csv) preserve extra digits for calculation. The 2022 proposal draws on early accounts placing activity near the former forest limit, evidence of charred wood near Loc. 2, the western distribution of Unit 1 and the geometry of the crater chain. Loc. 1 and 2 register near 2475 and 2350 m, bracketing the proposed forest limit of about 2400 m. The star registers at about 2469 m on modern relief. Later excavation and filling of the craters make the original topography uncertain. The authors associate Unit 2 with a proposed fourth crater and subsequent emissions with shifting vents. A unique stationary source for all of A is unproven.

The [picks](../../../sources/fuji-hoei-revision/baba-2022/localities.csv) refer to the original Figure 1c raster. Zero-based positions increase rightwards and downwards. Connected components use four neighbours, with intensity under 35 for black symbols or over 235 for the star interior and scale. The Ho-03 disk partly hides behind the peak triangle. Only a manual centre and ink test are possible there. The 1 km bar spans 359 pixels.

1. Start within the mapped region using the older KML MK-2 coordinate and the printed scale. Use the [Geospatial Information Authority of Japan](https://maps.gsi.go.jp/development/ichiran.html) 10 m DEM layer, XYZ zoom 14. The 12 tile links, raw hashes, sample cells, coarse displacement and nine fitted transformations are in the receipt. The cell-centred mosaic uses Web Mercator addresses. Local east and south scale factors are geodesic.
2. Exclude the legend, extreme tones and local high-contrast ink. Use masked smoothing before sampling near DEM cell resolution. A terrain brightness proxy subtracts a four-cell Gaussian mean from elevation and subtracts 1.2 times the gradient magnitude per cell. It approximates relief contrast without assuming the map maker's exact rendering method.
3. Search translations within 50 cells per axis of the rough placement by weighted normalized correlation. Refine on a three-cell lattice with at least 0.26 retained weight, bilinear terrain sampling and L-BFGS-B. A similarity transform uses translation, uniform scale and rotation after the two geodesic scale corrections. The initial KML tie has no weight in the objective.
4. The [fits](alignments.csv) show a rise from 0.694 for translation to 0.782 for similarity with 22,142 samples. Affine improvement is only about 0.001. The similarity scale is approximately 353 px/km. Regional refits move the star by at most 6.2 m. These tests share source data, some with overlapping masks. The shifts measure sensitivity of registration. Geologic ambiguity dominates.

For alternate sources use area centroids from [GSJ Open-File Report 777](../../../sources/fuji-holocene/README.md) C001 lines. Record 82 closes crater I. Join record 85, reversed 141 and 110 to the short southern arc of 82 from vertices 86 to 6 for II. Join 113, 64 and 141 for III. Straight chords span incomplete edges. The mapped arcs predate this comparison with the fourth-crater interpretation. II and III are about 227 and 704 m from the star. Do not interpret a map centroid as a surveyed orifice.

## Reproduction

Run from the root with the project environment.

```sh
python -m benchmarks.pacific_hoei_baba_map --verify
python -m benchmarks.pacific_hoei_baba --verify
python -m pytest -q tests/test_pacific_hoei_baba.py
```

The offline tests begin with the recorded observations, GSI control cells and transform coefficients. To estimate the transforms from the source, supply the [2022 PDF](https://www.jstage.jst.go.jp/article/kazan/67/3/67_351/_pdf/-char/ja), Poppler `pdfimages` and the exact GSI text tiles saved as `dem-14-X-Y.txt`. The [2004 PDF](https://www.jstage.jst.go.jp/article/pjab/80/2/80_2_103/_pdf/-char/en), [2011 PDF](https://nihon-u.repo.nii.ac.jp/record/2003942/files/046_P219.pdf) and curve downloads `intcal13.14c` and `intcal20.14c` enable native checks of the graphical controls and tree-age comparisons.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.pacific_hoei_baba_map --verify --article /path/to/2022.pdf --tiles /path/to/tiles
python -m benchmarks.pacific_hoei_baba --verify --baba /path/to/2022.pdf --nihon /path/to/2011.pdf --yoshimoto /path/to/2004.pdf --curves-folder /path/to/curves
```

The native checks verify editions, image digests and selected ink positions. Table transcriptions and correlation decisions still need human inspection. Source images remain outside the release.
