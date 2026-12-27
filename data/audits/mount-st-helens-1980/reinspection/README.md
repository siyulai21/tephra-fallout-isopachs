# Mount St. Helens, 18 May 1980

The [213-site survey](../preserved-beds.md) extends this 206-site review.

## Local section coverage

**mount-st-helens-1980** · Of the previously undecided sections, 181 are now judged complete and one partial. The IAVCEI station series is a survey of the May 18 deposit across the fallout area, so treat its undivided measurements as the local bed. Both southern columns in USGS Fig. 359C record only A3 and B. The contacts support local completeness at C2. C1 remains partial.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

[Reported thicknesses](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mount-st-helens-1980-reinspection-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/mount-st-helens-1980-reinspection-fitting.csv) · [All locality decisions](localities.csv) · [Checksums](provenance.json) · [USGS scans](../../../sources/mount-st-helens-1980/reinspection/README.md) · [Visual index](VISUAL-CHECK.md) · [Source search](SEARCH.md) · [Eyewitnesses](OBSERVERS.md) · [Timing](TIMING.md) · [Field comparison](VOLUME-CHECK.md) · [Influence of field decisions](SENSITIVITY.md) · [Wood traverse](wood/README.md)

**This edition adds 26 locations, most of them measurements of part of the fallout.** The first edition contained 180 local thicknesses, with no points closer than 10 km. The new innermost illustrated bed is about 2.6 km from the vent. The supplements particularly improve coverage north and northwest of the vent. They also make the distinction between *fall from the blast cloud* and *material carried along the ground by the blast* consequential for reconstruction.

The target is local bulk airborne fallout from the 18 May event as recorded in the 1980 survey. Include particles that fell from the initial blast cloud, the sustained vertical column and plumes lofted above pyroclastic flows. Exclude direct emplacement by the surge, flows and mudflows. Keep the local thickness convention of each field account. The survey includes dry, subsequently compacted and loading-derived records. Its integral cannot directly measure the uncompacted source volume or magma yield.

| Evidence | Reviewed | Retained | Treatment |
| --- | ---: | ---: | --- |
| IAVCEI field table | 235 | 180 | Existing positive MM values, divided by 10 for cm |
| Moore and Sisson, Fig. 247 | 14 | 13 | Overlying air-fall component only |
| Waitt, Fig. 259 | 25 | 5 | A3 component only |
| Waitt and Dzurisin, Fig. 359 | 20 | 8 | Six graphical brackets on the illustrated stack, one dry reading at Randle and one illustrated component |
| **Total** | **294** | **206** | **180 point measurements, 20 reported minima and 6 intervals** |

The 561 symbols on the three location maps are a separate [map inventory](map-marks.csv). A dot is evidence of a visit or measurement. Only a station linked to a local reading can contribute a depth. No isopach values were sampled. [Coverage by range and sector](coverage.csv) counts each accepted station once. The [seven archive probes](archive-sites.json) remain outside the quantitative hull.

## How to read these results

**The two fitted maps fail different field checks.** The [volume and field comparison](VOLUME-CHECK.md) locates about 89% of the decline from 3.80 to 0.579 km³ within 10 km of the vent. The earlier extrapolation conflicts with the innermost measured section. The revised map omits much of the axial thickness and flattens the documented distal maximum. A [separate soil survey](field-ritzville.csv) makes the latter problem visible even after allowing for positional uncertainty. Neither map establishes an initial bulk volume.

- **Partial beds have a known direction of error.** Assuming local primary deposition without subsequent import, the preserved airborne portion supplies a minimum for the total. Following the [project convention](../../../../docs/methods/reported-minimum-fitting.md), the fitting table places each lower-only record at its threshold and retains `Reported_lower_limit_cm`. Those 20 points can pull predictions downward if other phases are unrepresented. A held-out minimum tests exceedance. It does not test equality to the threshold.
- **Six intervals describe a drawing.** Their endpoints bracket contact reading, stroke width and bar calibration. They are analyst readings of the entire illustrated airborne stack, conditional on the log representing the local total at the time of observation. They do not bound original uncompacted fallout, quantify natural variability or supply a statistical observation error. No `LogSD` was assigned. See the [reading calculations](GEOMETRY.md).
- **Map positions have additional uncertainty.** Cross-sectional logs were projected back to mapped profiles. The selected dots can be hundreds of metres or kilometres off the line. Multiple candidates without a defensible association remain held. Approximate town coordinates, later road changes and uncertain cartographic datum warrant similar caution in the original survey.
- **Time matters.** The target excludes subsequent 1980 eruptions. June and summer measurements inherit the compiler's assignment to 18 May. Locally unresolved mixing, rain, wind, traffic, canopy storage and erosion can move the preserved thickness in either direction. The 2015 and 2018 measurements provide a preservation check, with no duplicate 1980 likelihood.

## Deciding which layers fell through the air

**Moore and Sisson.** [Figure 244](../../../sources/mount-st-helens-1980/reinspection/pp1250-p423.jpeg) explicitly keys the 14 numbered rings to [Fig. 247](../../../sources/mount-st-helens-1980/reinspection/pp1250-p427.png). Its blank upper unit is air fall from explosions feeding the surge and convective clouds rising from the moving surge. The dotted fine upper and coarser basal units below are direct surge deposits. An estimated bottom to the surge sequence has no bearing on the top and base of the cap. Include the cap at rings 2–14 only. The crest at ring 1 has a single white row locally between black strokes, insufficient to resolve a separate layer. Fig. 248 summarizes modeled variation from contours. Its curves cannot add sites.

On [p. 422](../../../sources/mount-st-helens-1980/reinspection/pp1250-p422.png) the authors report 210 stations, repeated visits to some, selective measurements and preference for ridge crests and flats. We carried **212 candidate marks**, including 14 numbered rings and 11 dark or obscured candidates found on reinspection. The two-record difference remains unresolved. It does not add thickness readings. The 13 cap sites form a single local transect, with correlated preservation and reading uncertainty.

**Waitt.** [Figure 259](../../../sources/mount-st-helens-1980/reinspection/pp1250-p442.png) and its [caption](../../../sources/mount-st-helens-1980/reinspection/pp1250-p443.png) distinguish A1 and A2, emplaced by the density current, from A3, the capping sandy silt. A3 includes nonpisolitic silt as well as the part containing accretionary lapilli. [Page 445](../../../sources/mount-st-helens-1980/reinspection/pp1250-p445.png) specifically places nonpisolitic silt both above and below the pisolites at 15–25 km north. In column B2 the thin silt band just above the dashed datum is therefore included. The subjacent laminated sand is excluded. On A5 the datum separates A3 from a thin basal sand. A4's thick cap is legible but two possible dots remain. B1 and C1 lack separable caps. Neither is an ash-free observation.

Only A3, A5, B2, B3 and B4 of Fig. 259 have both a supported reading and an independent location. The C profile largely shadows Fig. 359 and existing thicknesses. Profile D is an arc. Its length measured on the map is 12.7% shorter than the span implied by its horizontal scale. No station codes resolve the mismatch. The [columns ledger](columns.csv) preserves all alternatives. Waitt's [new interpretation of two gravity currents](https://doi.org/10.1007/s00445-026-02059-4) retains the distinction between the direct surge and air-fall layer A3. It does not justify adding either surge pulse to fallout.

**Waitt and Dzurisin.** [Figure 355](../../../sources/mount-st-helens-1980/reinspection/pp1250-p604.jpeg) maps combined directed-blast and fallout thickness. [Figure 359](../../../sources/mount-st-helens-1980/reinspection/pp1250-p609.png) shows the airborne sequence along A–A′, B–B′ and C–C′. Read from the illustrated top to the base of the lowest airborne unit. A3 is shown in black. B includes the coarser pumice and lithic fraction, C the pale-brown sand and silt, and D the final gray silt. Where the internal B–C boundary becomes arbitrary, total thickness remains measurable.

Unit C includes material that rose from pyroclastic flows and some that was lofted by secondary explosions in hot flow deposits ([pp. 612](../../../sources/mount-st-helens-1980/reinspection/pp1250-p612.jpeg)–[613](../../../sources/mount-st-helens-1980/reinspection/pp1250-p613.png)). The field interpretation supports including this airborne fraction. Bulk thickness alone cannot isolate juvenile, lithic or re-entrained material. Delayed canopy shedding of May 18 pumice generated a surficial E unit. It can arrive after the eruption and mingle with later falls ([p. 614](../../../sources/mount-st-helens-1980/reinspection/pp1250-p614.jpeg)). Fig. 359 ends at or below D. We add no speculative E correction.

| Fig. 359 | Input, cm | Evidence and qualification |
| --- | ---: | --- |
| A1 | 17.7–18.0 | B and D shown 2.59 km from the vent. Local [east-flank tree effects](../../../sources/mount-st-helens-1980/reinspection/pp1250-p607.png) span roughly 3–20 cm. The 16 cm example has no independent tie to A1. |
| A3 | 18.5–18.9 | Illustrated stack on the axial profile. The nearby partial log in Fig. 259 is held. |
| B5 | 1.9–2.1 | A3 and thin upper cap labelled D. The map mark is 1.69 km off the profile. Nearby unit-specific symbols do not establish additional thicknesses. |
| B6 | ≥1.7 | Randle. [Waitt, p. 446](../../../sources/mount-st-helens-1980/reinspection/pp1250-p446.jpeg) gives A3 at 1.7 cm dry after 15 hours, 1.4 cm after rain on 22 May and 1.1 cm saturated on 26 May. Only the dry account enters. |
| C1 | 1.2–1.4 | The illustrated B top above sparse clasts is dashed. The bracket assumes the drawn local envelope. Continuity is uncertain. |
| C2 | 1.6–1.9 | Illustrated A3 and B. The repeated phase maps cannot add unseen layer thickness. |
| C7 | 3.8–4.0 | An isolated dot north of the dense Waitt transect. See the overlap checks below. |
| C8 | ≥1.5 | Only A3 is drawn at this end of the profile. |

The [phase-map test](GEOMETRY.md#placement-of-colored-ink) detects a systematic displacement of about **1.9 km** in Fig. 356 relative to Fig. 355. Matching layers by superimposing the two black frames alone would misplace many symbols. We use the source's explicit Fig. 355 to Fig. 359 link for position and keep the illustrated bed intact. No piece of a neighboring section was used to complete it. [Scaling independently from each end of each profile](GEOMETRY.md#independent-endpoints) selects the same dots for the six brackets. In several cases competing locations remain plausible.

**Field conditions of the six sections.** Waitt and Dzurisin had identified the four main deposits 20–60 km from the vent [within days of the event](../../../sources/mount-st-helens-1980/reinspection/pp1250-p601.png). They extended the interpretation toward the vent and subdivided the sequence from late May to late September. Their [description](../../../sources/mount-st-helens-1980/reinspection/pp1250-p603.jpeg) and [discussion of about 250 excavations](../../../sources/mount-st-helens-1980/reinspection/pp1250-p604.jpeg) do not identify individual collection dates, local surfaces, moisture or canopy cover for these six columns. They found little variability beyond 5 km in unforested areas but noted thinning near trunks. The geometric checks cannot resolve whether any one section has lost or gained material, contains later traces or shows the full initial bed.

## Preventing double counts

The [site screen](site-overlaps.csv) compares each accepted addition with every earlier table position, each of the other additions, and the two later surveys. It evaluates the source symbol, the segment from that symbol to the plotted profile, and an intentionally broader disk allowing the full offset in any direction. The symbol radius and held-out graticule residual enter all three tests. The results cannot exclude undocumented field or transcription errors.

- **Profile intersections.** A4/B1 and A5/C5 line up approximately in the two directions. Slight differences in height and granule or pebble pattern can reflect drawing or real nearby variation. Both pairs also approach earlier ASW or RBW stations. The earlier field table is retained once. The same treatment applies where the second axial column approaches CAREY1.
- **C7.** The nearest RBW location is 2.25 km away. RBW line 35 is out of geographic sequence and could be misplaced. Under a minimum-distance one-to-one assignment of all 22 RBW locations to 179 Fig. 355 candidates, each can be matched within 1.33 km without using C7. Forcing C7 into any assignment adds at least 1.68 km to the total distance ([assignment check](waitt-comparison.csv)). This is evidence against an exact match, conditional on those locations. The C7 omission tests residual ambiguity.
- **Preservation.** No mark or directed-segment screen intersects a recorded later position. Only C7 and GP18 overlap under the broader disk. GP18 lies 641 m from the mark and clears the directed screen by 150 m. [Cutler et al. (2018), Table 2](https://doi.org/10.1007/s00445-018-1251-z) give 43.3 mm with a 3.3 mm standard error in 2015. The [later workbook](../cutler-review.csv) lists 43 mm. Similarity to the 38–40 mm illustrated bed is consistent with preservation. It does not prove a repeated observation at the same exposure. In the broadest test, 247-13 and 359-A3 clear each other by only 37 m.
- **Independent location checks.** [Nehring and Johnston, Table 20](../../../sources/mount-st-helens-1980/reinspection/pp1250-p252.png) lists May 18 ash leached for chemistry. Its RBW80 sample numbers are distinct from our IAVCEI line numbers. The Morton dot and old town coordinate fall in the stated land section. The Mossyrock dot is 126 m beyond its section, the town point 376 m beyond it in adjacent §7. The Randle dot is 272 m outside §8, within the map screen of 465 m. C8 falls inside the stated §15. See the [PLSS comparison](aliquot-comparison.csv). These aliquots have no local depth or known collection area. Later Randle and Mossyrock samples in Washington RI 24 refer to other sections.

## What changed in the earlier evidence

The [235-row first edition](../README.md) remains directly reproducible. Its 180 positions and positive readings are unchanged. Five reported transect zeros and two ASW density-only entries still lack a quantitative detection criterion. The 48 ZERO controls also have unresolved inspection histories. Neither neighboring positive values nor an adjacent contour can set a detection limit. See [the ledger](localities.csv) for each row.

**Timing and compaction.** The [field account on p. 581](../../../sources/mount-st-helens-1980/reinspection/pp1250-p581.png) describes sampling clean surfaces, including vehicles and roofs. Rain began on 21 May. Much of the Davis transect through Ritzville was sampled after rain started. The authors reconstructed initial thicknesses using mass and adjacent dry traverses. Their adjustments averaged a factor of two. The Fig. 336 caption extends the adjustment to four western sites. The digital table does not identify correction status row by row. Applying another multiplier would risk double correction. The dry 1.7 to saturated 1.1 cm sequence at Randle shows 35% compaction locally. Wetting history elsewhere is insufficient for a universal factor. Keep the 70 mm Ritzville maximum and the 0.03 and 0.01 mm JD1 and JD21 readings. Their two load columns round to zero.

**Spokane.** The station table calls two sites near Spokane `JD_UNKNOWN3` and `JD_UNKNOWN4`. Earlier ledgers assigned both to the Davis traverse on 21–22 May by prefix. [Fig. 336](../../../sources/mount-st-helens-1980/reinspection/pp1250-p583.png) credits Paul Weis near Spokane. Neither the collector, the exact date nor a rain adjustment can be established for these rows. See the [distances and omission test](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/idw-control/HELENS-TARGETS.md#check-the-field-groups).

**Montana.** The Missoula traverse includes thicknesses calculated from loadings through one common calibration. Three local uncompacted measurements averaged 3.2 mm. The estimate of about 0.11 g/cm³ there is especially uncertain ([PP 1250, pp. 582](../../../sources/mount-st-helens-1980/reinspection/loading/pp1250-p582.png)–[584](../../../sources/mount-st-helens-1980/reinspection/pp1250-p584.png)). The [loading audit](loading/README.md) shows that a single coefficient cannot reproduce the TB rows from both load columns under nearest-digit rounding. The published field procedure and subsequent digital compilation may differ in precision or derivation. Keep the shared dependency in the audit and test full TB omission. Neither load column provides a second independent bed measurement.

The [mapped traverse](loading/README.md#which-sites-are-on-the-mapped-line) is geographically separate from TBUNKNOWN near Butte. Keep this row in the 206 and the grouped omission, but treat its inherited Missoula conversion note as a possibility. The publication names Butte South as a survey endpoint without specifying the measurement method at the isolated site. On 16 December 2026 we corrected these three profile descriptions and decisions in both locality ledgers. The source codes, measurements, coordinates and fit inputs remain identical.

**Wood traverse.** The [digital station file](../../../sources/mount-st-helens-1980/MSH80_location-thickness.txt) puts SW328, 1 mm, in Moscow and SW344, 4 mm, about 15.5 km farther north. [Sarna-Wojcicki et al., p. 583](../../../sources/mount-st-helens-1980/reinspection/pp1250-p583.png) report 4 mm in Moscow on May 20–21 and cite a competing 12.5 mm. [Table 80 and discussion](../../../sources/mount-st-helens-1980/reinspection/pp1250-p673.png) describe a 1 mm dark basal and 3 mm lighter upper layer. The numerical coincidence with SW328 alone cannot establish that a basal component was miscoded as a total.

The transect labels resemble US-95 mileposts. [Comparing all 18 rows](wood-comparison.csv) with active Idaho Transportation Department signs gives separations of 35.0, 18.6 and 16.9 km for the matching suffixes of SW282, SW328 and SW344. The agency's 2016 District 2 log places milepoint 344 at the southern edge of Moscow. SW379 occurs south of SW370 in the digital table. Original road maps, possible label errors and changes to the road or sign system all remain plausible. Neither the Wood 1 chemical sample nor the [Fig. 340 profile](../../../sources/mount-st-helens-1980/reinspection/pp1250-p587.png) links a suffix to a surveyed milepost. Retain the published position–value pairs and test omission of the 15 positive Wood records together.

The [four-panel linkage check](wood/README.md) matches the Idaho station sequence under two alternatives. Requiring every mark to have a table row places SW344 near Moscow and SW328 farther south. Allowing a missing mark and row restores SW328 near Moscow and makes the next two stations ambiguous. Flag both SW328 and SW344. The [separate paired omission](wood/wood-scenario-inputs.csv) tests their influence without relocating them. The southern three 0.0 mm Wood rows plausibly correspond to dustings, with no quantitative detection threshold.

## Volume comparisons

The preliminary [USGS OFR 80-1078](../../../sources/mount-st-helens-1980/USGS-OFR-80-1078.pdf) gives 3.67 × 10¹¹ kg from isomass areas. At an assumed 500 kg/m³ that is 0.734 km³ of bulk ash, or about 0.14 km³ of rock at 2,600 kg/m³. The subsequent USGS synthesis revised the estimate. These are successive analyses of overlapping observations.

| Later USGS quantity | Meaning |
| --- | --- |
| 1.10 km³ | Estimated minimum bulk air-fall volume **inside the 0.5 mm isopach**, some residual compaction. See [pp. 588](../../../sources/mount-st-helens-1980/reinspection/pp1250-p588.jpeg)–[589](../../../sources/mount-st-helens-1980/reinspection/pp1250-p589.jpeg). |
| 4.9–5.5 × 10¹¹ kg | Text range from isomass analysis. [Table 66](../../../sources/mount-st-helens-1980/reinspection/pp1250-p592.png) lists 4.88 × 10¹¹ kg. |
| 0.45 g/cm³ | Calculated average from mass divided by uncompacted volume, approximately 444 kg/m³ using Table 66. Using this again to recover volume would be circular. |
| 0.20–0.25 km³ | Authors' approximate equivalent volume of rock using 2.0–2.6 g/cm³. Their rock equivalent includes lithics. Its conversion is distinct from an estimate of juvenile magma alone. |
| 57,372 km² | Area inside the **0.1 g/cm² isomass** line, equivalent to 1 kg/m². It is not the area inside the 0.5 mm isopach. |

The [independent physical checks](VOLUME-CHECK.md) compare equal thickness thresholds, volume by range, fitted and measured beds, and a separate wheat transect. The [time inventory](TIMING.md) distinguishes eruption phases, transport and collection.

The fitted product integrates a statistical thickness surface over Earth. A comparison with the 1.10 km³ estimate must separate different spatial domains, thickness states, sampling support, the physical target and extrapolation. The original model's 3.82 km³ median-map integral fell to about 1.29 km³ when only Morton and Mossyrock were removed ([first-edition sensitivity](../wrapped-sensitivity.csv)). Independent location evidence supports the towns. That response flags the model's sensitivity to sparse off-axis observations. It offers no geological reason to delete them.

The [eleven matched scenarios](SENSITIVITY.md) isolate the field decisions. Adding just the six illustrated beds brings 3.82 to 0.65 km³. Adding the 20 partial minima gives 0.58 km³ and lowers the median regional thickness at CAREY1 from 19.79 to 2.60 cm, against a measured 20 cm. The modest second change in the integral masks a much larger failure near the axis.

## Replay and sensitivities

From the repository root with the [tested environment](../../../../requirements-tested.txt), run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_reinspection --verify --figures
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_wood --verify --figures
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_loading --verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.helens_montana --verify --figures
python -m pytest tests/test_helens_reinspection.py tests/test_helens_wood.py tests/test_helens_loading.py -q
```

Omit `--verify` to regenerate. Omitting `--figures` limits the replay to the numeric audit and the two principal inputs. Use the [paired map procedure](VOLUME-CHECK.md#reproduce-the-physical-checks) separately to regenerate the field-comparison outputs. [Scenario hashes](scenario-inputs.csv) record both input forms before any model comparison. Omitting PP 1250 restores the first edition byte for byte. The other checks omit the 20 component minima, use center readings for all 25 graphical additions while retaining lower-only status for partial beds, move 12 profile-derived sites to their profile positions, omit C7, omit Wood and repeat the four legacy group tests. Randle keeps its printed field value throughout except when its group is removed. These are conditional tests. They do not propagate all registration, preservation, calibration or sampling uncertainty.

## The May 18 phase register

The [phase table](../../../inputs/mount-st-helens-1980-phases.csv) contains
218 readings at 208 places. The 180 IAVCEI MM readings retain their original
cm conversion. These point depths do not carry section-by-section contact logs.
[Timing and chemical samples](TIMING.md) cannot allocate their thicknesses.
Phase attribution remains unknown. Infer coverage from the inventory as described above. The
[leachate study](https://doi.org/10.1007/s00445-015-0945-8) provides no
additional contact tie. Later eruptions and delayed shedding from vegetation
do not supply independent May 18 layers.

[USGS PP 1250](https://doi.org/10.3133/pp1250) distinguishes a measured cap
from a minimum for the larger sequence. For the 13 Fig. 247 caps, five
Fig. 259 caps and Fig. 359 C8, transfer the full reading interval from
[columns.csv](columns.csv) to that component alone. The surge-cloud fall
correlation to A3 in Fig. 247 is tentative. The other six explicitly label
A3. Exclude direct current deposits A1 and A2. Use the 1.7 cm dry A3
reading at Randle once, ahead of wet revisits. All 20 are partial sections.

### Internal contacts in Figure 359

The [source search](SEARCH.md) and [numbered station and profile review](VISUAL-CHECK.md)
link the accepted sections to their map marks and close-ups. No table of
component depths was recovered for these six stacks. Read [p. 609](../../../sources/mount-st-helens-1980/reinspection/pp1250-p609.png)
at the x coordinates and bounding strokes in [contacts.csv](../../../sources/mount-st-helens-1980/reinspection/contacts.csv).
Each row cites inclusive pixel spans from the top of the original scan.
The internal contacts below descend through the column. Retain grain-size
subdivisions within B together. For a solid black A3 base allow the first
two rows of the band at the upper edge.

| Column | Airfall from top down | Internal rows | Coverage |
|---|---|---|---|
| A1 | D, B | 692–693 | complete |
| A3 | D, C, B, A3 | 582–583, 596–598, 1139–1140 | complete |
| B5 | D or C, A3 | 1776–1777 | complete |
| C1 | B, A3 | 2253–2254 | partial |
| C2 | B, A3 | 2248–2249 | complete |
| C7 | D, C, B, A3 | 2151–2152, 2179–2180, 2212–2213 | complete |

Follow the [scale calculation](GEOMETRY.md). Count pixels between inner
edges and across outer edges, multiply by 20 cm and divide by 625 and
621 pixels respectively. Round outward to 0.1 cm. Adjacent intervals share
a contact and a scale. The outer stack bracket is a check only. In [Waitt and Dzurisin (1981)](https://doi.org/10.3133/pp1250), Fig. 359C,
p. 609, the three dashed traces from C3 converge at the solid B top in C2
(rows 2208–2210). This supports a local pinch-out of C and D, consistent
with their more northerly distribution (pp. 611–613). Infer a complete
local stack from A3 and B at C2. C1 ends at a dashed surface over scattered
clasts and remains partial. Nearby symbols on the separate unit maps
provide no additional thickness or zero at either column.

At B5 the label reads D, but the plus symbols in rows 1766–1777 resemble
the brown silt of C. Compare the legend with pp. 601, 613 and the
[registration checks](GEOMETRY.md). Keep a single 0.2–0.4 cm interval,
with the printed label first in `D|C` and attribution ambiguous.
Neither decision changes the fitted stack interval.

[Two observer accounts](OBSERVERS.md) add time-limited evidence at the
mapped 20N and 22N symbols. Use one and two inches respectively (2.54 cm
per inch), retaining the estimates as partial early fallout of unknown
membership. The 1½ inches next morning at 22N records compaction. Do not
fit these estimates as complete depths or guaranteed minima. The two
unlocated terrain ranges, nearby truck sample and the [later eyewitness
synthesis](https://doi.org/10.1007/s00445-026-02059-4) supply no further
independent, located section depth here.
