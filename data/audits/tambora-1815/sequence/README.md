# Tambora · field edition

## Local section coverage

**tambora** · Of the previously undecided sections, 14 were judged complete and 2 partial. The historical locality depths and mapped or cored ash intervals including G6.5 describe the local fall as a whole. Infer partial coverage at MD98-2160 from top loss and stretching and at GeoB10065-7 from the selected glass interval within ooze.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

## Phase evidence · 23 December 2026

The [phase table](../../../inputs/tambora-phases.csv) resolves **154 readings at 73 positions**. The [68-site survey](../../../inputs/tambora-1815-reported.csv) remains the input to the published map. Six additional source records contribute eight readings at five additional positions. Several may describe the same locality as an older observation. Use them as alternatives. Never fit the companion alongside the survey totals.

* The [four plates](../../../sources/tambora-1815/phase-labels.csv) carry 122 numbered readings. Divide F1 and F3 millimetres by ten. F2 and F4 are already centimetres. SC03's F1 zero stays in the transcription only. The ceiling at SC10 is **<0.1 cm for F1 alone**. Repeated map symbols establish position more strongly than identity of the exposure. Except at the two named reference sections each plate reading therefore has its own `SectionID`. The SC prefix retains the inferred map tie, including the [contested choices](#reading-and-registration). The [wide register](phase-register.csv) documents the older sums.
* [Sigurdsson & Carey (1989)](https://doi.org/10.1007/BF01073515), Fig. 2 at Gambah (SC24), gives four preserved layers of about **5, 11, 4 and 26 cm**. From the bottom up use y = 1041, 973, 826, 766, 400 and round each difference times 60/836 to whole centimetres. The 40 mm F3 label in Fig. 8 agrees. It enters once. At SC01 only the two beds of F5 are combined (3 and 17 cm). The other three numbered depths remain separate. Neither section establishes a full eruption total. Calabai Table 3 spans 0–20 cm in F4. This agrees with SC13 near the [village](https://www.geonames.org/7057733/) to within the positional uncertainty. No second 20 cm point or tie to Suhendro's site 3 is justified.
* [Gully and T7S1](../trenches/EVIDENCE.md) share a rounded village coordinate. The Gully has four measured fall intervals. Haribuana's T7S1 wall in [Geria (2015)](https://repositori.kemendikdasmen.go.id/4738/1/Menyingkap%20misteri%20terkuburnya%20peradaban%20TAMBORA.pdf), pp. 82, 86–93, preserves **2, 16 and 6 cm** above soil G. Keep local F, E and D separate from regional correlations. Shelter or ponding could affect the thickness. Exclude C and B, assigned to currents. In Suhendro et al., Fig. 3, use the three labelled packages up to the first current. `SU_F5` at Km 17 is a local upper fall distinct from regional F5.
* On p. 260 Sigurdsson & Carey place **1 cm of F6** above S-1 near Sanggar. This discriminates a late pumice fall. Use the [Kandlbauer & Sparks (2014)](https://doi.org/10.1016/j.jvolgeores.2014.08.020) Table 1 locality as a coarse proxy (118.29° E, 8.38° S, near [Kore](https://openadmindata.org/id/districts/sanggar-5206090/)). Leave both SC62 and the historical 3 ft shore report unlinked. The 10 cm maximum between Kawinda and Oi Sengai, 3–4 cm western range and occurrence at Doro Petie give no other site depths.
* Rechecked the [2013 sample table](https://link.springer.com/article/10.1007/s00445-013-0708-3/tables/1) against the [five land decisions](../land/README.md) and [ship records](../marine/EVIDENCE.md). TB141/142 gives **one** shared 20.5 cm entry spanning samples in F4 and F5. Its contacts are uncertain. TB-080, TB-093 and TB-108 supply **11, 15 and 13 cm** without phase assignments. Retain those printed thicknesses conditionally, including the TB-080 distance conflict and the shoreline uncertainties. The single F5 pair TB-144/145 is already at SC01. Do not add a second Sarokaja record. The Tyro casts and other core records retain their published qualifiers. Sampling windows cannot replace bed contacts.

`complete` refers to a reported bed or interval, subject to the preservation notes. No distal account or core establishes all phases. The [earlier assignment checks](../trenches/EVIDENCE.md#search-and-limits), Indonesian *jatuhan*, *tebal*, Sanggar and T7S1 searches, the 1989 and [2006 field accounts](https://ijog.geologi.esdm.go.id/index.php/IJOG/article/download/8/8), Moyo and Medang sample codes, Saleh Bay, Snellius, Lombok and Flores Sea core searches yielded no further keyed fall thickness. At Saleh Bay [Degens & Buch (1989), p. 404](https://doi.org/10.1016/0077-7579(89)90117-8) describe loss at TAM 4a and interpret the ash in the roughly 3 m TAM 6 piston core as surge material. The nearby box recovery supplies no separate fall thickness. No ODP or IODP hole was substituted for a ship station. Precise wall ties, core contact logs and F6 locations would be the most useful checks.

Run `python -m benchmarks.tambora_readings` for the phase replay. The [receipt](provenance.json) covers the table and its field registers. Source image controls and the limits on their redistribution are below.

The published survey reports 55 minima. The fit treats each as a point measurement at its stated minimum, flagged by `Reported_lower_limit_cm`. Held-out minima are scored separately as one-sided exceedances. The H07 range keeps both endpoints. SC10's F1 ceiling remains an upper limit in the companion.

### Sensitivity to uncertain section identities

These local checks use Angular Reach + gap thinning and the default splits at `54112801`. Replace rows in place in the 68-site reported table, at the companion coordinates. Treat each alternate depth as a minimum on the wider sequence and fit at the threshold. The land trial substitutes TB-108, TB-093, TB141/142 and TB-080 for SC03, SC08, SC10 and SC11, respectively. The Sanggar trial replaces SC62's 5.5 cm minimum with the weaker 1 cm F6 constraint. The last trial makes both substitutions and replaces Gully with the three T7S1 beds at 24 cm. These are tests of possible overlap. None establishes a physical tie.

| Input | Median map km³ | Geographic loss | Quadrant loss | Outer loss | Outer 95% coverage |
|---|---:|---:|---:|---:|---:|
| Published | 61.1144 | 1.409 / 0.747 | 1.474 / 0.684 | 3.355 / 1.642 | 11/12 |
| Four land groups | 61.2781 | 1.408 / 0.766 | 1.476 / 0.718 | 3.129 / 1.466 | 12/12 |
| Sanggar | 60.0905 | 1.422 / 0.752 | 1.486 / 0.691 | 4.369 / 1.968 | 1/12 |
| All six alternatives | 60.3126 | 1.419 / 0.741 | 1.487 / 0.691 | 4.094 / 1.773 | 4/12 |

Loss pairs give measured log loss / minimum exceedance loss. Geographic and quadrant coverage stayed at 100% but their partitions can change. All trials withheld the same 17 outer stations. The westward lobe persists and the integral moves by less than 2%, yet **the Sanggar substitution alone misses 11 of 12 distal measurements**. Every training site in that test contributes a minimum. A late pumice bed would severely understate the entire sequence if taken alone as a point. Retain the provisional warning. On the published 68 sites the transport-trend replay gives the same integral and scores at this precision.

## Decision before refitting · 20 December 2026 UTC

Target the preserved fallout sequence classified with the 1815 eruption, including basal F-1 where measured. Its date could precede April. Keep the prior vent (118° E, 8.25° S). Accept numbered components with matched symbols at their summed minimum even when only one fall survives. Prefer a direct section over a subset, add the named Sarokaja F-5 once and exclude currents. Count one line per locality. Carry the strongest published core interval with explicit event assignment, including conditional assignments at MD98-2160 and GeoB10065-7. Treat Snellius as a separate challenge because its bed date lacks independent separation from other eruptions and its other estimates mix ash with sediment. Keep the more specific Java account depths including one Gresik partial depth. Avoid assigning thickness to general dust, regional statements or non-detections.

Use the released wrapped angular covariance model unchanged. Keep the default distance and bearing holdout partitions, all observations for the principal fit, and separate one-sided minimum checks. Review every displayed level on the combined map and both enlargements, including unsupported offshore reach, maximum, lobe orientation and contour continuity. No selection by score, integral, published estimate or visual appeal. A material sensitivity remains attached to the published result. Changes exceeding 10% of the median-map integral or a change of dominant lobe merit explicit warning. This is development on a previously studied eruption.

Test separately with central fits on the same grid recipe. Drop F-1 and inseparable early packages, compare alternative dot ties, map-only references, all landmarks, Km 17 star, T7S1, omission of nearby cone sections, F4-supported or both pumice units only, possible land overlaps as replacements, grouped historical omissions, Gresik and Makassar alternatives, newer core omission together and separately, G6.5 omission, all marine omission, Snellius 174 and then ash equivalents. Compare the supplied edition and test removal of the full phase-map block. These challenges do not create additional observations or tune the principal fit.

## From map symbols to observations

[122 original values](../../../sources/tambora-1815/phase-labels.csv) · [62 positions](../../../sources/tambora-1815/phase-symbols.csv) · [68 locality decisions](localities.csv) · [Other evidence](archive-sites.json) · [Checksums](provenance.json)

Run `python -m benchmarks.verify_sources --case tambora` and `python -m pytest -q tests/test_tambora_audit.py` to check the source files, phase totals, site decisions, inputs and trial edits. The [input build at the release tag](https://github.com/siyulai21/tephra-fallout-isopachs/blob/3663fe1899fe53e0573865c5cce3868f44813dc4/benchmarks/tambora_readings.py) preserves the original derivation of the localities, controls and model inputs. In an export of **that revision**, run `python -m benchmarks.tambora_readings --sequence` to compare all reconstructed bytes. Add `--write` there to regenerate them. The [reported data](../../../inputs/tambora-1815-reported.csv) preserve minima. The [fit](../../../inputs/tambora-1815-fitting.csv) uses their thresholds as point inputs with explicit flags. The uncertainty in the number of falls preserved, section ties and completeness is additional to the model interval. One cumulative field is fitted. No phase-specific field or missing depth is inferred here.

[Sigurdsson & Carey (1989)](https://doi.org/10.1007/BF01073515) pp. 246, 249, 250 and 252, Figs. 3, 6, 8 and 9, supply **22 F-1 readings in mm, 28 F-2 in cm, 35 F-3 in mm and 37 F-4 in cm**. The [earlier search](../land/REVIEW.md), the article tables, later papers and station-key searches for Tambora, Gambah, Medang, Moyo, TB and Sarokaja through 20 December found grain analyses and some linked groups, no complete coordinate and bed register. Reopen these joins if field logs surface. Use only numbers tied to station symbols. Omit contour levels and interpolations. SC codes label map positions in this edition. Their sharing across plates is an inference from repeated symbol geometry. Twelve positions have four labels, ten have three, sixteen have two, twelve have one and twelve have none. Keep even the explicit F-1 zero at SC03 and <1 mm at SC10. Neither imposes a ceiling on later falls. Blank units contribute no information.

At **SC01** join the named reference to TB-144/145. Add 0.8 + 2.5 + 3.5 + (3 + 17) = **26.8 cm** of F-2 through F-5, including fine co-ignimbrite fallout. [Tables and text](../marine/EVIDENCE.md#tandjung-sarokaja) identify the last pair. A basal ash is described on p. 247 without a numeric thickness here. The F-5 size and fraction plots do not supply other uniquely placed complete sections. At **SC24** use the triangle near the F-3 number and the Gambah column in Fig. 2. Read the 0–60 cm scale at y=1043 to 207, soil and base of S-1 at 1041 and 400 in a crop starting at (185,300) on PDF page 4. The net distance gives about **46 cm**. Internal boundaries near 973, 826 and 766 give about 5 cm basal ash and 4 cm F-3, consistent with 40 mm. Substitute this section once. The other [2013 land groups](../land/README.md#the-five-decisions) risk repeating sections with uncertain contacts or positions.

The [Gully measured log](../trenches/EVIDENCE.md) has 5, 16, 3 and 20 cm before S-1. Retain that 44 cm minimum at the rounded village proxy of the [trench study](../trenches/PLAN.md). T7S1 supplies an alternative at the same locality. Doro Bente pit B28U18, [Haribuana et al. (2024)](https://doi.org/10.55981/purbawidya.2024.877) Fig. 5, pp. 87–95, has variable thickness, runout and possible current concentration. No defensible separation by tracing the photograph.

### Additional measured sections

[Suhendro, Toramaru, Miyamoto, Miyabuchi & Yamamoto (2021)](https://doi.org/10.1007/s00445-021-01484-x), Figs. 1B and 3, Tables 1–4 and stratigraphy. The tables cover material analyses. Searches for the named sites, thesis, repository and supplements found no station coordinates. Transcribed package labels and newly registered positions adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Oi Bura 1A, Km 17 1B and Calabai 3 preserve 65, 60 and 43 cm before the first current. Exclude the overlying 130, 540 and 223 cm respectively. Their 1B local phreatomagmatic F5 differs from SC distal F-5. The schematic logs cannot resolve a precise F-1 subtraction. Other locations 0, 2/2A/2B, 4, 5 and 6 locate currents or lahars without a separate fallout measurement.

### Accounts and offshore beds

Use the [page register](../../../sources/tambora-1815/source-register.csv), [42 records](../../../sources/tambora-1815/historical.csv), [37 decisions](../decisions.csv) and [conversions](../conversions.csv) with these updates. Use the town proxies of [Kandlbauer & Sparks (2014), Table 1](https://doi.org/10.1016/j.jvolgeores.2014.08.020), 2.54 cm per English inch and one contribution per locality. H07 is district variation assigned to Banjuwangi, H11–13 share the Besuki letter, H14 gives approximate land depth and H24 a merchant account. Other broad estimates, non-detections and descriptions remain in the archive. A place name can be many km from an exposure.

* [Java Government Gazette 169, 20 May 1815](https://archive.org/details/ddd_011023210_mpeg21/page/n2/mode/1up), PDF 3, confirms the Besuki letter and H20, 3¾ inches measured vertically near Bima. [No. 170](https://archive.org/details/ddd_011023211_mpeg21/page/n3/mode/1up) PDF 4 gives 3¼ in translation. [No. 166](https://archive.org/details/ddd_011023206_mpeg21/page/n4/mode/1up) PDF 5 reports ash without a numeric depth for the central districts. H24 has a [1⅓ inch variant](https://archive.org/details/KB-DIG-CURACAOSCHE-COURANT-1816-04-05/page/n3/mode/1up). H26 lacks a secure location.
* [Grissie letter](https://archive.org/details/verhandelingend04wetegoog/page/n474/mode/2up) pp. 6–7 and [Raffles, 1830](https://archive.org/details/memoiroflifepubl00raff/page/n271/mode/2up) pp. 242–243. On 12 April, one line by 9 am, 1½ by 1 pm and ⅛ more by 3 pm. Use 1⅝ lines once, assuming continuing accumulation and [12 lines per inch](https://webstersdictionary1828.com/Dictionary/line). The local gauge is uncertain. This direct partial depth replaces the relative H17 comparison.
* [Kandlbauer, Carey & Sparks (2013), Table 1](https://doi.org/10.1007/s00445-013-0708-3) supplies four conditional measurements including **117.8° E** at T84-27. Retain [shipboard uncertainty](../marine/README.md) and possible lateral delivery at G6.5. The [23 Snellius records](../snellius.csv) have one separate but weakly dated layer, six equivalent thicknesses and sixteen other records. A track position estimates a sampling locality.
* [Newton, Thunell & Stott (2006)](https://doi.org/10.1029/2006GL027234) §§5–7 and Table 1. MD9821-60 at 5°12.07′ S, 117°29.20′ E has **2 cm** ash at 15 cm depth. The authors assume Tambora, describe stretching and estimate about 150 years of top loss. Attribution remains uncertain.
* [Southon, Mohtadi & De Pol-Holz (2013)](https://doi.org/10.1017/S0033822200048074) pp. 1165–68 and [PANGAEA.823588](https://doi.org/10.1594/PANGAEA.823588). At GeoB10065-7 use **3 cm** from 37–40 cm. Exclude 45–46 cm and avoid taking all 37–43 cm of mixed glass ooze in [Hebbeln (2006), core log](https://doi.org/10.1594/PANGAEA.394429). Use the archived station position, differing slightly from the header at 9°13.39′ S, 118°53.58′ E. Depth subtraction and coordinate normalization here, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

Only factual readings, positions, original annotations and model products are distributed. See the [relief controls](../land/GEOGRAPHY.md#data-notices) for Copernicus DEM credits. No article, source image or third-party raster is included.

## Check the layer assignments

[Download the wide register](phase-register.csv) to join layers by position. Each column retains the printed units. Longitude and latitude follow the adopted proxy where one replaces a map estimate. The adopted column is the event constraint after adding the named F-5 pair or replacing a partial reading with a measured column. It must never be added to the component columns.

![All 62 phase-map positions, their numbered falls, sum and adopted minimum, with the four changed marker ties highlighted](phase-register.svg)

### Reading and registration

Two separate readings on 20 December 2026 agreed on the numerical labels including the east-coast 121 and 91 mm. One reader had access to the article and prior context. The other received only the four specified pages and phase units, with other material on those pages visible. The full transcripts before matching had SHA-256 `fe9552d117e1c8ef44abd33325e29a069849028fbfea45369b1aa0c8fa070690` and `852e3a6a53b1bed29ba51610d0978c04de3e514bfd1d7019a9c04434352f993c`. The shared label ledger retains both ties. Forty-eight labels have a plausible alternative symbol. This agreement cannot establish bed identity across sheets.

| Reading | First symbol | Adopted | Reason for choosing the second reading |
|---|---|---|---|
| F-1 90 mm | SC40 | SC39 | Left of the cluster and level with the lower left dot. The upper dot merges into a contour. |
| F-2 20 cm | SC34 | SC36 | Separate northeast dot just over the 2. The southwest mark touches a contour. |
| F-2 11 cm | SC50 | SC51 | Centred above the eastern dot of the pair. |
| F-4 23 cm | SC46 | SC45 | Slightly nearer the western dot at the rim. Close to a tie. |

The 1989 source PDF has SHA-256 `ae0d35e2319292383bb26b27c5d50d84854116d834525217261648c907f8d18f`. Use full pages 4, 7, 8, 10 of 594 × 785 points, no rotation. Native 2475 × 3270 scans and 300 dpi Poppler renders (3271 rows) share the upper left origin. Pixel x increases right and y down. First picks use half-integer centres and bounding boxes of dark 8-connected components (grey below 130). Second picks use ink centroids or manual estimates. The 4–6 pixel dot radius already spans about 0.4–0.6 km. Use F-3 as the common base because it preserves the most distinct dots. At SC07 on F-1, SC37 on F-2 and SC18 on F-4 retain the second pick where the first box is missing. SC37's 13.5 cm is particularly affected by overprinting. The Gambah triangle replaces a point on F-1. Blank symbol coordinates describe obscured markers.

For each original panel fit `[x y 1] B` to F-3 using shared clear centres, excluding the triangle. Coefficients are ordered by x, y and constant. The discrepancies measure map alignment alone.

| Panel | Ties | F-3 x coefficients | F-3 y coefficients | RMS / maximum px |
|---|---:|---|---|---|
| F-1 | 59 | 1.00004559, 0.00201851, −8.813888 | −0.00312480, 0.99991146, 5.424411 | 1.19 / 2.57 |
| F-2 | 58 | 0.99689417, −0.00339558, 6.798421 | 0.00117027, 0.98819943, 1700.993782 | 0.87 / 2.37 |
| F-4 | 59 | 1.00271324, 0.00533573, −11.612067 | −0.00490066, 0.98955966, 1711.296110 | 1.07 / 2.60 |

[Coast controls](controls.csv) refer to the F-3 crop beginning at (220,1990). Match cape tips and shoreline extrema to [GSHHG](../../../../src/empirical_isopach/assets/shorelines/README.md), full-resolution tile `f/29/8/1`. Fit 11 points by least squares. At crop coordinates (u,v), longitude is 117.074853184 + 0.000907752830u − 0.000006553713v. Latitude is −7.718755958 + 0.000008705676u − 0.000923766331v. For SC03, (596,2463.5) becomes (376,473.5), giving 117.413065° E, 8.152886° S. Ground spacing is roughly 100 m per pixel. Ten check points give RMS 0.483 km and maximum 0.895 km. Symbols 01–04, 49, 52, 54–56 and 62 fall outside the fitted control hull. Map datum and original survey error are unknown. Coastal offsets remain possible. Do not snap to land or treat printed output digits as GPS precision.

[Suhendro control points](cone-controls.csv) use Fig. 1B and centres of landforms on Copernicus DEM GLO-30. Combine the [E117 tile](../land/GEOGRAPHY.md) and [E118 tile](https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_S09_00_E118_00_DEM/Copernicus_DSM_COG_10_S09_00_E118_00_DEM.tif), average over 117.70–118.24° E, 8.05–8.50° S at 1080 × 900. Use integer centres from upper left on the publisher image. Seven controls give longitude minus i times latitude as (0.000644616798 − 0.000000666620i)(x + iy) + 117.69024438 + 8.04751432i. At (220,199) this gives 117.832193° E, 8.175646° S for 1A. The five check points give RMS 0.249 km and maximum 0.352 km. See [all residuals](residuals.csv). Star width of about 39 pixels spans 2.8 km. At (250,250) the 1B star gives about 820 m against a stated 600 m. Prefer the **Km 17 locality proxy** at 619 m, [Haribuana (2013)](https://doi.org/10.24832/fa.v26i2.38) p. 131 site 7, 2.33 km from the star. Exact identity is unproved. At (133,387), Loc. 3 gives the stated 25 km distance. Neighbouring sections can share exposure history. The block omission below tests this.

### Reproduce the source images privately

Use a lawful copy of the [1989 paper](https://doi.org/10.1007/BF01073515) and publisher [Fig. 1](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1007%2Fs00445-021-01484-x/MediaObjects/445_2021_1484_Fig1_HTML.png) (1200 × 1198) and [Fig. 3](https://media.springernature.com/lw1200/springer-static/image/art%3A10.1007%2Fs00445-021-01484-x/MediaObjects/445_2021_1484_Fig3_HTML.png) (1200 × 841). The [reading cards](reading-cards.html) contain only our annotation overlay and local image references. Compare the PDF with its digest above and the two PNGs with SHA-256 `0c18c900e1e2d65daaebdec3681d05904c8388dbca91f85e630ad476bced1b49` and `dae4e4ac29574d6230cd6dcb425ea870f601408858a714b6ae204b6f8fc4fcab` respectively. Other sizes or page offsets can shift the readings.

Set `SC_PDF`, `FIG1` and `FIG3` to those three files and `PRIVATE_DIR` to a new private directory outside the checkout. Run from the repository root with Poppler installed. Keep the original images and assembled pages private.

```sh
set -eu
umask 077
mkdir "$PRIVATE_DIR"
cp data/audits/tambora-1815/sequence/reading-cards.html "$PRIVATE_DIR/index.html"
cp "$FIG1" "$PRIVATE_DIR/map.png"
cp "$FIG3" "$PRIVATE_DIR/logs.png"
for pair in F1:4 F2:7 F3:8 F4:10
do
    page=${pair#*:}
    pdftoppm -f "$page" -l "$page" -r 300 -gray -png -singlefile "$SC_PDF" "$PRIVATE_DIR/${pair%:*}"
done
```

Open `index.html` locally. Select a numbered ring to inspect its 3× detail and follow the unmarked page links to inspect adjacent print, legends and Fig. 2. The 260 cards include unlabelled dots and excluded sections. Dotted rings indicate projected positions and serve only for navigation.

### Other leads checked

* The [SO217 report](https://epic.awi.de/id/eprint/32312/1/SO217.pdf), pp. 36–38, Figs. 4-11 and 4-12, shows profiles at 18526-3, 18527-2, 18528-3, 18529-2, 18531-3, 18534-3, 18535-3, 18538-1, 18538-2, 18539-2, 18540-3, 18541-2 and 18542-3. A peak in a magnetic profile does not establish ash contacts. No fit depths.
* Eastern Lombok Basin, SO184, [PANGAEA core log series](https://doi.org/10.1594/PANGAEA.394426), items 394426–394431. GeoB10063-6 has a patchy 0–7 cm host. 10064-6 has edge patches at 18–25 and 30–33 cm. 10065-5 has glass ooze at 40–45 cm within 160 m of 10065-7. Avoid duplicating that package. 10066-7 includes clay in its 0–12 cm host. 10067-6 has a bagged top. None adds a keyed event interval.
* The [museum catalogue](https://repositori.kemendikdasmen.go.id/26873/1/Katalog%20museum%20NAsional%20Jilid%202.pdf) pp. 270–271 and 384 supports the vicinity of Bima and a Makassar town proxy further north at Fort Rotterdam. Neither supplies an ash exposure. The [Celebes account](https://oxis.org/resources-3/historic-publications/blok-18011759.pdf), pp. 107–109, distinguishes Maros without establishing Moressa. Preserve H26 separately. For H07 the 8 and 9 inch timed observations could bracket one town but the sites differ in support. Test that narrower interval. The stronger local evidence at Grissie depends on both unit and accumulation assumptions.

Additional scan checksums (SHA-256) for the editions cited above follow.

| Record | Digest |
|---|---|
| Gazette 166 | `c0da57f7b748f36582a4f65dfbd3e097cf206bde788b682fc04c036b0dc1a719` |
| Gazette 169 | `1be9c9708446cabe959f18cb05b9a495ac7d7780f07bae39e014a17588e74e33` |
| Gazette 170 | `c49c0d78a17ec9d4c8bb2f9719deadda7998284bfee76c8faeb991c697fe10e1` |
| Southon et al., Cambridge | `ea3c43981c1f59577615a29899a024cc7e1d859f5066c9b2d0234f7975776c66` |
| SO217 | `cf57812b47e1258dfad0174dacd8a163fbc91f9d4b82cf44180311bf8a9970ed` |
| GLO-30 E118 | `be8293e0f9d008548792d4d1e5b2449fb48c82bade3aa1bf7d6c281cc0dac74c` |

## Sensitivity of the refit

The [33 central fits](sensitivity.csv) include the principal fit, 29 planned challenges and three follow-ups. [All numeric changes](edits.csv) apply independently to the principal fitting table, never cumulatively across trials. Retain omitted records in the archive. The previous 26-point survey at [94afb26e](https://github.com/siyulai21/tephra-fallout-isopachs/tree/94afb26e94bf48daa4464db318cc2af074f64b4a/eruptions/tambora) integrated to 118.93 km³. Its 118.91 km³ legacy sensitivity value used the earlier integration procedure.

| Evidence change | Sites | Integral (km³) | Longest 2 cm reach (km) | Longest 16 cm reach (km) |
|---|---:|---:|---:|---:|
| Published | 68 | 52.16 | 605 | 197 |
| Remove F-1 and inseparable packages | 64 | 52.14 | 604 | 197 |
| Require both pumice labels or the Gambah log at mapped sites | 43 | 54.73 | 631 | 255 |
| Remove all 1989 mapped sites | 18 | 63.42 | 602 | 271 |
| Use all first-reader ties | 71 | 51.87 | 604 | 195 |
| Omit both new offshore cores | 66 | 58.22 | 598 | 201 |
| Omit all six offshore cores | 62 | 47.57 | 595 | 195 |
| Omit the Besuki letter group | 64 | 40.90 | 460 | 104 |
| Omit Gresik | 67 | 62.56 | 713 | 236 |
| Use the indirect Gresik ceiling instead | 68 | 59.83 | 684 | 226 |
| Omit all eight historical localities | 60 | 38.90 | 501 | 107 |

**Adopt the stronger field constraints and publish provisionally.** The principal 2 cm tip is at 267°. Without the four Besuki-letter sites it moves to 295.5°. A geographic split can separate correlated reports. In response, three exploratory refits drop H07 alone (47.96 km³), keep only H07 and the direct Besuki reading H12 from that letter (49.56 km³), or keep only H12 (44.08 km³). The district and the repeated depths both matter. Retain all four named locations but avoid treating their uncertainty as independent. Dropping Gresik removes the farthest site and the thinnest quantified lower bound. Its conversion from lines and the same-day endpoint assumption are influential.

**The proximal uncertainty matters for shape.** The both-pumice restriction raises the 16 cm reach by 58 km and produces a 32 cm contour. Without the SC block a 32 cm radius reaches 151 km. The presumed F-1 age and the four tie changes have little impact on the integral under this model. Neither check resolves unlabelled phases or cross-sheet ties. The [case review](../../../../eruptions/tambora/README.md) explains the failures against the observed thicknesses.

**Offshore evidence has opposing effects.** Removing both new, thin beds increases the integral by 11.6%, but removing all six lowers it by 8.8%. Omission of G6.5 alone gives 48.86 km³. Do not use the smaller sensitivity of the full block to validate any individual bed. Reconsider event assignment with independent dates and glass correlations. The Snellius equivalent-depth trial deliberately treats mixtures as complete depths to test the risk of that assumption.

Adding Snellius 174 alone gives 50.69 km³. Counting the six equivalents as well gives 57.42 km³ (+10.1%) but shortens the 16 cm reach to 153 km. Decline that substitution. Suspect ages, dilution, redeposition and incomplete recovery preclude a consistent direction of inequality.

### Replay the sensitivity table

The [regression test](../../../../tests/test_tambora_audit.py) reconstructs every ordered numeric input and checks its SHA-256. Use the fitting CSV and one trial from `edits.csv`. Remove, replace or append by EvidenceID in file order. Retain the common vent. A new SC mark in the alternative association trial is again only a minimum. The challenge files describe **numeric fit events**. Added threshold points have no extra marker for field rescoring. Never use them as independent measurements. No holdout partitions or calibrated intervals were generated for the challenges.

From the repository root, with dependencies installed, set `trial` to any entry in [the results](sensitivity.csv). This example reproduces the integral and the direction and reach of each comparison contour.

```python
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from benchmarks.tambora_archive import AUDIT, ROOT, encode, rows
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models import registry
from src.empirical_isopach.models.review import Median
from src.empirical_isopach.visualization.deposit_field import sample_field
from src.empirical_isopach.visualization.deposit_integrals import within_cells

trial = "noLetter"
sample = {r["EvidenceID"]: r for r in rows(ROOT / "data/inputs/tambora-1815-fitting.csv")}
for edit in rows(AUDIT / "sequence/edits.csv"):
    if edit.pop("trial") != trial:
        continue
    key, action = edit["EvidenceID"], edit.pop("action")
    if action == "omit":
        del sample[key]
    else:
        if action == "add":
            sample[key] = dict(next(iter(sample.values())), Site=key, Reference="challenge")
        sample[key].update(edit)

with TemporaryDirectory() as tmp, using_numerics("accelerated"):
    path = Path(tmp) / "trial.csv"
    path.write_bytes(encode(list(sample.values())))
    data, meta = audited_data(path)
    lat = meta["vent_lonlat"][1]
    model = registry()["wrapped-angular-covariance"].fit(data, lat)
    field = sample_field(Median(model), data, lat)
    print(1000 * within_cells(field)[0], "km³")
    for cm in (2, 16):
        radius = field.outer_crossings(cm)
        i = np.nanargmax(radius)
        print(cm, "cm", radius[i], "km", 360 * i / len(radius), "degrees")
```

The [release](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/artifacts-tambora-1815) uses the [repository build](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/50614870765). Independent local execution matched the 52.159259 km³ integral, all displayed contour levels and validation scores to rounding. The local joint draws stopped at 1,024 per population with endpoints 35.95 and 144.06 km³. The release refined to 4,096 with endpoints 35.85 and 146.20 km³. Use the published draws with their matching receipt. Numerical replay is separate from scientific validation.
