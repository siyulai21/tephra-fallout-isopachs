# Sii Aks (Tseax), British Columbia · c. 1700 CE

**118 separate positive pit sections** constrain the primary fall. They comprise **89 measurements, 25 excavated minima and four ranges**. The strongest deposits sit close to the cone. The northeast traverse follows the valley beyond the lakes, while the sharp western margin has closely spaced, sometimes quite different depths. A continuous sheet around either cone is an inference.

[Reported readings](../../inputs/sii-aks-1700-reported.csv) · [Model input](../../inputs/sii-aks-1700-fitting.csv) · [Phase register](../../inputs/sii-aks-1700-phases.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#sii-aks-1700) · [Checksums](provenance.json)

## Eruption and section boundaries

[Williams-Jones et al. (2020), Tables 2 and A1 and radiocarbon sampling](https://doi.org/10.1139/cjes-2019-0240) date charred wood immediately beneath the lapilli. Their combined age model and historical evidence support a single eruption around 1700, with a reported 95.4% range of 1675–1778 CE. The Nisg̱a’a Adaawak place the activity in salmon season. The age is approximate. Earlier assignments of an isolated fourteenth-century event rely in part on older wood in the rampart.

Use the two periods in [Le Moigne et al. (2022), Figs. 4–6, 8 and 10](https://doi.org/10.3389/feart.2022.910451).

- **A.** Initial fissure fountaining, formation of the spatter rampart and short-lived satellite activity, including the small red fall near the northern satellite cone. Include primary loose fallout where preserved. The rampart sequence itself contains agglutinate and vent-building material. Lava flows 1 and 2 supply no bed thickness.
- **B.** Main inner-cone explosive activity and extensive, predominantly black lapilli fall, associated with the later ʻaʻā flows 3 and 4. The fall overlaps the earlier vents. Exclude lava, welded spatter, ballistic blocks and cone dimensions throughout. No thickness comes from a density current, ignimbrite, remobilized blanket, vegetation, soil or exposed lava surface.

The field parties excavated the **total local deposit**. `ALL / cumulative_all / certain` describes which quantity was measured, without assuming that each pulse reached each pit. A pit through the deposit measures the whole preserved stack. A pit stopped above its base gives a **minimum on that same total**, including where the earlier material could lie below the excavation. The phase table carries each `SectionID` once and retains the four variable-depth intervals. A and B cannot be estimated separately from these totals. There are no distant core descriptions interpreted as full sections here.

[Gallo (2018), ch. 3, Figs. 3.1–3.3 and section 5.4](https://doi.org/10.14288/1.0366164) describes black lapilli over oxidized lapilli at S22 and S6, also mentioning S21 on the satellite flank. S5 is oxidized throughout the sampled material. The red-brown S6 base need not be the red satellite fall. Fig. 3.2 labels S21 at G34 and S6 at G50. Their **54 and 83 cm minima** cover the excavated columns. No defensible numerical split at the contacts or separately labelled S22 depth was recovered. Keep S22a/b and S6 upper/lower as component samples. The later survey reports a massive homogeneous deposit and explicitly leaves the local red material unseparated. No adjacent pits, partly overlapping readings, individual clasts or unit volumes have been added.

## The two surveys

| Source | Inventory | Accepted | Other decisions |
|---|---:|---:|---|
| [Osman et al. (2026)](https://doi.org/10.1007/s00445-026-01941-5), [Supplement 1, Table S1](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-026-01941-5/MediaObjects/445_2026_1941_MOESM1_ESM.pdf), pp. 1–3 | 96 | 75 points, 11 minima, 4 ranges | Three repeated triples, three zero readings |
| [Gallo (2018), Fig. 3.3](https://figures.academia-assets.com/86096598/figure_006.jpg), p. 8 | 57 | 14 points, 14 minima | 27 shared pits, one unresolved zero, one summit label |

### Table S1

[Field ledger](field.csv) uses T01–T96 in printed order. The study reports 96 pits. The published table contains **93 unique positions**. T24–T26 repeat T21–T23 exactly on the same page in the same order, including the 2, 3 and 0.5 cm entries. A distinct position for any missing pit cannot be reconstructed. Retain other positions even in the dense T31–T36 group. Their proximity relative to GPS accuracy warrants the separate omission check.

The investigators chose relatively flat ground away from drainage and slumping, removed moss, topsoil and roots and used a tape to the palaeosol. Their Garmin GPSMAP 64x has stated horizontal accuracy of 3–5 m. Use WGS84 UTM 9N metres (EPSG 32609) to WGS84 longitude, latitude (EPSG 4326, always XY). Check against **Fig. 2d**, including both symbol classes and the three zeroes. The western overprints do not resolve every pit. Retain table positions except for T92, reviewed below.

- `min` means that the base was out of reach. Preserve the stated bound in `Limit_cm`, including all five 150 cm values. The standard fit uses that depth as a point and retains the minimum flag for scoring.
- `var` means that the underlying surface was uneven. T93–T96 give 7–11.5, 4–4.5, 18–23.5 and 2–3 cm. Preserve both ends from the table, even where the map prints only an integer.
- `0.0` means a field zero. Osman et al., p. 4, describe the three points used to draw their zero contour. Preserve T15, T55 and T69 as inspected sites in the [archive inventory](archive-sites.json). There is no calibrated local detection limit. Test T68's 2 mm visibility with full retention and a 5 mm control like T16 with half retention, giving effective scales of **0.2 and 1 cm**. Neither assumption enters the primary fit.

**Independent profile check.** Appendix A1 of Williams-Jones et al. places UCIAMS-215254 and 215255 (CUIAMS in the text) at 55.114327, −128.91154 and 55.114107, −128.91193. They project within 0.55 m of T29 and T30 respectively. Both logs describe about **6 cm of lapilli**, matching the table. The overlying 6 and 8 cm of soil and the 12–15 and 8–14 cm charcoal sampling depths are separate quantities. Count the two profiles once each.

### The earlier map

[Numbered key with western enlargements](station-key.png) · [Every mark and decision](marks.csv) · [Original station labels](https://figures.academia-assets.com/86096598/figure_005.jpg) · [Original thicknesses](https://figures.academia-assets.com/86096598/figure_006.jpg) · [Thesis and captions](https://www.academia.edu/79352925/History_and_Dynamics_of_Explosive_Volcanism_at_Tseax_Cone_British_Columbia)

The [UBC record](https://open.library.ubc.ca/collections/undergraduateresearch/52966/items/1.0366164) was unavailable here. DataCite confirms the thesis DOI. The accessible author copy, field chapter, tables, appendix and 2026 data release yielded no further coordinate table for the **28 additional depths**. Use only published red spot depths and orange excavation minima, in cm, in Fig. 3.3. Ignore the topographic labels and the later isopachs. Fig. 3.2, p. 7 (1969 × 1479), supplies sample hints by local pattern. Its labels are partly obscured and the text refers to 30 sampled holes. They do not identify all the digging stations. `G` IDs refer to the **thickness map**. Sample hints are never position controls.

The original Fig. 3.3 JPEG is 1979 × 1475. Coordinates refer to the centre of the selected pixel, origin (0, 0) at upper left, x right, y down. Fit an affine from [x, y, 1] to Table S1 easting and northing in metres by least squares. The two output columns are in [provenance.json](provenance.json). G02, G11, G26, G39 and G40 match T13, T06, T15, T84 and T05 by location pattern, symbol class and value. Residuals at those five controls average 0.53 m and reach 0.84 m. **22 additional matches** average 1.28 m and reach 2.30 m, chiefly checking the western traverse. The southern extension lies beyond this control network. These are registration residuals for shared stations, not independent GPS accuracy estimates.

A pixel spans about 1.29 m, in agreement with the 680 m scale bar. A 13-pixel marker spans about 17 m. For example G34 at (834, 627) maps to approximately (506416, 6107589) after metre rounding. Round once before the WGS84 conversion. The shared positions cluster within 2.4 m. The closest additional mark is more than 13 m from any printed S1 location. Neither separation alone nor GPS precision proves that two pits sampled an identical section.

**Visual review, 23 December 2026.** A second reading by the same reader used the full images, enlargements of the western overprints, the northeast zero and the two oxidized sequences, and a comparison with S1. The `?` entries at G16 and G17 are overprints. Around G14–G20 the plotted 4, 1 and 2 labels cannot all be assigned securely. Use S1 at every match, including half-centimetre western beds printed as integer values and the later 74 cm minimum at G38/T83. G08 and G09 have adjacent 6 and 5 labels. Use T07 for G08 and **5** at the eastern G09, testing 6 and omission. G44 has a visible zero among positive sections. G05 is also labelled zero and corresponds to **0.5 cm** at T10. Retain G44 as unresolved. G48 is an orange **10000** at summit sample S1 within 10 m of the vent. A shovel excavation 100 m deep is unsupported. The thesis calculates cone volume separately from pit depths. Keep that label out of both the fall fit and the archive probabilities.

For a local visual replay put the linked `figure_006.jpg` in the working directory outside Git. Set `audit` below to this audit directory. With Pillow the following makes the full numbered overlay and a raw and marked neighbourhood for every decision. The public key is a fresh plot of the station facts. The thesis artwork and underlying commercial imagery stay with the original provider.

```python
import csv, hashlib, json
from pathlib import Path
from PIL import Image, ImageDraw

audit = Path("data/audits/sii-aks-1700")
source = Path("figure_006.jpg")
hashes = json.loads((audit / "provenance.json").read_text())["source_sha256"]
assert hashlib.sha256(source.read_bytes()).hexdigest() == hashes[source.name]
original = Image.open(source).convert("RGB")
overlay = original.copy()
for r in csv.DictReader((audit / "marks.csv").open()):
    x, y = int(r["x"]), int(r["y"])
    card = Image.new("RGB", (496, 136), "white")
    crop = original.crop((x-124, y-56, x+124, y+56))
    card.paste(crop)
    card.paste(crop, (248, 0))
    for image, u, v in [(overlay, x, y), (card, 372, 56)]:
        draw = ImageDraw.Draw(image)
        draw.ellipse((u-9, v-9, u+9, v+9), outline="cyan")
        draw.text((u-30, v), r["mark"], fill="white", stroke_width=1, stroke_fill="black")
    draw.text((4, 115), "{mark}  {x},{y}  {colour}  {label_cm} cm  {decision} {match}".format(**r), fill="black")
    card.resize((1488, 408), Image.Resampling.NEAREST).save(r["mark"] + ".png")
overlay.save("numbered.png")
```

## Shoreline check

**T92 is a 150 cm minimum beside the lake.** The printed 507069 E, 6107586 N lies 31.6 m **inside** the BC Freshwater Atlas polygon. It plots in open water on Gallo's registered aerial base at approximately (1338, 629). All S1 measurements are land pits. Osman et al. place the northern 150 cm symbol east of the nearby 140 cm pit in both Figs. 2d and 3a. The printed coordinates would put it west of that pit.

Use `pdfimages -f 3 -l 3 -j paper.pdf stations` on the published article. Fig. 2 is object 38, 2031 × 1747. White minimum symbols distinguish the pits. The centroid of the bright interior at (1451.26, 920.99) maps to **507115 E, 6107566 N** using the eight neighbouring unambiguous white symbols in `shore_check`. Use the same origin convention and affine procedure as above. Maximum fitted residual 0.51 m, maximum leave-one-out registration error 0.76 m. Fig. 3a on p. 5 independently places the mark around 507111 E, 6107570 N using the local grid. It reuses the same survey. Adopt the larger-scale Fig. 2d fix, about 50 m from the tabulated point and 13.4 m inland. Keep the original triple, investigate the difference with the field team if notebooks emerge, and compare the printed point and omission. There is no change in thickness.

GSHHG alone misses these small inland lakes. The observation maps add [two Freshwater Atlas rings](lakes.geojson) for the Melita Lake area. [Province of British Columbia, Freshwater Atlas – Lakes](https://catalogue.data.gov.bc.ca/dataset/freshwater-atlas-lakes), keys 329313067 and 329313207, retrieved 23 December 2026 from layer 226 in WGS84. The file contains the query and response digest. Keep polygon vertices rounded to eight decimal places, using one mask for water, land tint and outline. A separate WFS delivery of the same provincial layer puts the two T92 positions 32.8 m in water and 12.2 m inland. All 118 adopted locations fall on land. G42, about 12 m from the shoreline, is also sensitive to shoreline date and map resolution. These polygons depict modern water. Regional locators retain GSHHG. [Copernicus GLO-30 source, attribution and rebuild](terrain.json) covers the observation plates. **Contains information licensed under the [Open Government Licence – British Columbia](https://www2.gov.bc.ca/gov/content?id=A519A56BC2BF44E4A008B33FCF527F61).**

Use the [GVP Tseax River Cone entry 320100](https://volcano.si.edu/volcano.cfm?vn=320100), 55.1109° N, 128.8991° W, as the main vent. It agrees with the Fig. 2d symbol, G48 and the [Jones et al. (2022)](https://doi.org/10.1038/s41467-022-30501-6) location to tens of metres. The northern satellite is a separate source about 0.47 km away. One effective centre cannot reproduce two independent vent geometries. The offset cone on Osman Fig. 1c (roughly 506600 E, 6107000 N) and the rounded Le Moigne coordinate are alternatives only.

## Search record

23 December 2026. Looked for additional spot data, original station files, horizon logs and earlier reports in English and French, with Nisg̱a’a place names and oral history terminology.

- **Source area.** Searched `Tseax River Cone`, `Aiyansh`, `Sii Aks`, `Wil Ksi Baxhl Mihl`, `Nisg̱a’a Adaawak`, `Crater Creek lapilli`, `Gallo S21 S22 S6`, `dépôts de téphra` and `épaisseur des cendres volcaniques vallée de la Nass`. Checked GVP, BC Geographical Names, provincial and federal survey listings, UBC thesis references, DataCite and journal supplements. Searches for archived tables in data repositories and available paper holdings gave no further pit register.
- **Other material at the vents.** [Le Moigne et al. (2020)](https://doi.org/10.1080/17445647.2020.1758809) map lava morphology and bathymetry. Le Moigne et al. (2022) describe 18 grain and component stations. The Jones supplement and source workbook give individual clast axes, masses, density and vesicularity. Williams-Jones et al. give RG-S16 and RG-S25 geochemistry positions about 47 and 26 m from G27 and G42. Those records supply no independent depths or confirmed re-location of the mapped pits. TS-S40a likewise locates satellite lapilli. Exclude the 75 measured bombs in Gallo and the paleomagnetic drill cores in lava.
- **Receiving archives.** Searched Upper and Lower Melita, Lava Lake and the Vetter Creek and Nass valleys for soils, bogs, cores, `tourbière`, `carottage lacustre` and `forage`. Extended to Kitsumkalum and Meziadin lakes, Gingolx, Nass Inlet, Chatham Sound and Dixon Entrance with `ash layer`, `sediment core`, `cruise` and `ODP IODP`. No identified correlated bed or target hole requiring register verification emerged. The mapped lava margins, offshore terrain and village histories supply no extra depth. These are limits of this search. No archive absence was inferred from silence.

Reopen for Gallo's original GPS and sample sheets, an S22 log, the T92 waypoint, resolution of the table repeats, or a correlated distal ash horizon. The next useful evidence would resolve the local red fall or extend the short transects. More tracing of derived outlines cannot recover these fields.

Run `python -m benchmarks.minimum_fit_inputs --direct-sections sii-aks-1700` and `python -m pytest -q tests/test_minimum_fitting.py -k sii_aks` from the project root to replay the section, coordinate, lake and qualifier checks. Osman et al., Bulletin of Volcanology **88**, 18 (2026) supply the tabulated facts under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ledgers describe deduplication, the one mapped position correction and unit encoding. No source PDF is redistributed.

## Sensitivity to the field evidence

The [diagnostic refits](sensitivity.csv) hold the model settings fixed. Use the registered reported rows, apply only the named changes, regenerate minimum-as-point input with `fitting_bytes` and fit `angular-reach+gap-thinning` in accelerated mode. For comparison, sample its median with `sample_field` at 60 bearings and 193 radii, integrate with `within_cells` and read the vent and the four one-kilometre compass points directly. The table uses the same coarser quadrature for **all** variants. It tests input choices separately from held-out prediction and the signed publication grid. Group names joined by `+` denote joint omissions.

| Change | Sites | Diagnostic bulk, million m³ | Area ≥1 cm, km² | Area ≥5 cm, km² |
|---|---:|---:|---:|---:|
| All retained | 118 | 3.339 | 53.47 | 2.92 |
| S1 alone | 90 | 2.965 | 37.16 | 2.75 |
| Omit the 14 additional excavation minima | 104 | 2.498 | 17.99 | 2.87 |
| Omit the 14 additional measured depths | 104 | 4.479 | 101.36 | 2.89 |
| Omit six southwest pits G27–G32 | 112 | 4.083 | 86.53 | 2.91 |
| Omit G34, G49 and G50 near oxidized deposits | 115 | 3.202 | 49.87 | 2.93 |
| Omit the five 150 cm minima | 113 | 3.376 | 53.35 | 2.90 |
| Omit T62 and T63 in the northeast | 116 | 14.900 | 352.81 | 51.05 |
| Omit T68 in the southeast | 117 | 3.788 | 58.67 | 2.95 |
| Set three conditional 0.2 cm ceilings | 121 | 3.141 | 61.83 | 2.82 |
| Set three conditional 1 cm ceilings | 121 | 2.960 | 52.19 | 2.87 |

The most consequential check is at **T62 and T63**, two 3 mm deposits 44 m apart. Both readings appear in the table and Fig. 2d. Their omission makes the integrated field about **4.46 times larger**. The data indicate rapid thinning along that traverse, with little control on its flanks. In contrast, the effect of removing just the five deepest incomplete sections is about 1%. Fitting a minimum at its threshold can depress proximal thickness estimates.

The 22 matched check stations can replace the five map controls as a group. This gives 3.337 million m³. Removing the four G pits within 20 m of S1 returns 3.326 million m³. Treating G09 as 6 cm gives 3.331 million m³. The printed T92 position yields 3.338 million m³. Omitting T92 yields 3.412 and omitting T87 with T92 yields 3.478 million m³. None of those comparisons justifies adding overlapping readings.

**Vent sensitivity is large.** Jones's position (55.11085, −128.89944), the rounded Le Moigne coordinate (55.112, −128.900) and the small-scale Fig. 1c cone proxy (55.109667, −128.896542) yield 5.400, 1.166 and 5.939 million m³. The two closest centres are only about 22 m apart. The thin fan is particularly sensitive to changes in site bearing. The accepted centre follows the crater evidence. No choice of position, observations or settings was made to match the published volume.

### The field zeroes

At each zero, evaluate the primary fit's local predictive distribution including site variation (`fit.distribution(xy, True)`) at the registered location. The fifth percentile gives the effective visibility limit below which observing no bed would have less than 5% probability. This check is out of sample for the three absences.

| Pit | Fifth percentile, cm | P(below 0.2 cm) | P(below 1 cm) |
|---|---:|---:|---:|
| T15 | 0.082 | 21.6% | 77.6% |
| T55 | 0.892 | 0.11% | 6.2% |
| T69 | 0.051 | 33.9% | 85.0% |

**T55 challenges the eastern edge.** Neighbour T54 has 3.5 cm of fall about 43 m away. A 2 mm recognition scale would strongly contradict the prediction at T55. A 1 cm effective threshold would just clear the 5% test. Neither retention nor visibility was calibrated at that pit. Retain the conflict and avoid treating the smooth eastern boundary as a measured limit. G44 is an unresolved label and supplies no absence likelihood.

## How far does the field evidence reach?

**The volume depends mostly on unobserved ground.** The outermost pit, T63, is 2.72 km from the main vent at 52°. The 1 cm line runs 18.94 km at 36°. Within 7.5° of that axis the farthest control is T84, a 58 cm minimum just 1.30 km from the vent. The field evidence supports dispersal northeast, but gives little control over the length or width of that lobe. [Osman et al., pp. 5–7](https://doi.org/10.1007/s00445-026-01941-5) report about 3 km to the northeast and 2.5–3.4 million m³ for the blanket. Agreement near their high end is weak evidence given the shared observations. Cone and rampart volumes fall outside this comparison.

![Median contours, local topography, excavation sites and the two lakes](https://raw.githubusercontent.com/siyulai21/tephra-fallout-isopachs/15ddfac177b02ea5a233d791fbbda6ffe7fff860/data/audits/sii-aks-1700/terrain-check.png)

The [three-scale reconstruction](../../../eruptions/sii-aks-1700/README.md) shows the full extrapolation. Here the same signed median grid is drawn over GLO-30 and the provincial lake polygons to resolve the survey area. The western pits follow a steep margin. T62 and T63 lie east of the longest axis. No pits sample the lake bed. Contours crossing water imply a predicted fall surface without any test of underwater preservation.

- **Near the vent** the peak is 124 cm, 76 m northeast of the main vent. The closest pit lies 215 m from the vent. The 64 cm loop contains six pits, but misses all six measurements of at least 64 cm and 12 of the 16 qualifying minima. The map falls short of 19 of 25 minima at their stated depths. T92 gives at least 150 cm where the median is only 20 cm. Even the southeast T66 measurement (17.1 cm) exceeds its prediction (2.0 cm) eightfold.
- **Through the survey** the longest 2, 4, 8, 16 and 32 cm radii are 2.54, 1.74, 1.26, 0.93 and 0.67 km. The 4 cm line misses 30 of 58 qualifying measurements. Of the four ranges, only T93 contains the median. The largest discrepancy is at T95, with 5.6 cm against 18–23.5 cm. The two outer 0.3 cm pits T62 and T63 sit inside the 1 cm line at modeled thicknesses of 1.37 and 1.31 cm.
- **At full extent** the 1 cm loop encloses 113 of 118 sites and 56.69 km². The 2 cm loop encloses just 5.53 km². All seven doubling levels resolve as single loops and the 2% chord test finds no sharp turns. Nevertheless 76.3% of the median integral lies outside the station hull, 74.6% beyond the maximum survey radius and 57.0% where the median is below 1 cm. The 26.7° southwest gap accounts for only 0.8%. The long northeast extension dominates the uncertainty.

### Volume and prediction

Angular Reach + transport trend and Angular Reach + gap thinning yield identical median arrays and scores. The gap correction stays inactive on the full survey and in all nine held-out fits. Both integrate to **3.443 million m³** of bulk fall. Integrating the local quartile surfaces gives 0.981 and 15.006 million m³. These local quantiles cannot supply a joint volume interval. Continuing the selected thickness–area curves gives 0.922 million m³ by segmented exponential, 1.248 by power law and 0.903 by Weibull. The much larger direct integral depends strongly on the thin tail.

| Withheld | Measured log loss | 95% coverage | Minimum exceedance loss | Range loss |
|---|---:|---:|---:|---:|
| Geographic blocks | 1.548 | 97.6% | 0.879 | 2.672 |
| Quadrants | 1.609 | 94.5% | 0.892 | 2.616 |
| Outer band | 2.016 | 85.2% | 1.685 | 2.947 |

All numerical checks passed with the same partitions. Scores average populated folds equally. Geographic fold 3 covers 19 of 21 measured beds. The outer band covers 23 of 27 and tests just one minimum and two ranges. Its low coverage cautions against projecting still farther downwind.

A **local comparison** with Angular Reach + smooth narrow uses the same 118 sections and splits. The median integrates to 3.765 million m³ (pointwise quartile integrals 0.923 and 21.77). The three laws above give 0.967, 1.380 and 0.928 million m³ in that order. Measured losses are 1.557, 1.543 and 2.041 with 96.4%, 94.5% and 85.2% coverage. Minimum losses are 0.890, 0.873 and 1.601. The 1 cm radius grows to 20.36 km, with a detached 2 cm loop and 76.6% of the integral beyond the survey radius. This alternative provides no independent support for the distal deposit.
