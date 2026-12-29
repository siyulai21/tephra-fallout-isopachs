# W fallout from Atitlán caldera, Guatemala

[Interactive map](https://siyulai21.github.io/tephra-fallout-isopachs/#atitlan-w/Single) · [Reconstruction](../../../eruptions/atitlan-w/README.md) · [Survey](../../inputs/atitlan-w-reported.csv) · [Phase register](../../inputs/atitlan-w-phases.csv) · [Replay input](../../inputs/atitlan-w-fitting.csv) · [Checksums](provenance.json)

The main result depends on four western Gulf of Mexico ash beds correlated to W. Removing them changes the whole-section estimate from 240 to 42 km³. The [sensitivity table](sensitivity.csv) shows their effect on reach as well as volume.

## What fell

[Rose et al. (1987)](https://doi.org/10.1016/0377-0273%2887%2990054-0), pp. 59–61, describe basal basaltic-andesite scoria grading through streaky, banded and grey mixed pumice into biotite-rich rhyodacitic to rhyolitic Plinian pumice. The last makes up over 95% of the unit. The mapped W fall covers this entire progression. The site data give no separate thicknesses for these components. A general description of a transition over a few tens of centimetres cannot partition any one station. There is no distinct package to map separately.

Use **160 ± 9 ka** from zircon double dating at G17-42 in [Cisneros de León et al. (2025)](https://doi.org/10.1029/2024GC011953), Table 1, consistent with the 158 ± 3 ka sanidine age. This is the W eruption of cycle III, older than Los Chocoyos. Exclude both W flows, including the block-and-ash deposit, the Molino paleosol, the unconfirmed interleaving Barahona ashes near Patzicía, older Atitlán tephras, and the younger H and I events.

## Counts and scope

| Evidence | Sections | Complete | Partial | Local thickness |
|---|---:|---:|---:|---|
| Rose Fig. 3 field points | 16 | 16 | 0 | 0.8–9 m |
| G17 road cuts | 2 | 1 | 1 | about 2 m and at least 2 m |
| PI-7 CP11 | 2 | 2 | 0 | 8 and 12 cm |
| Gulf W1 | 4 | 4 | 0 | 3–6 cm |
| Pacific C22 | 1 | 1 | 0 | 4 cm |

Each of the 25 physical sections supplies one reading. There are 24 distinct positions. The terrestrial target is the whole local W succession, including the one truncated exposure. The seven water sites record undifferentiated distal ash. A complete local ash bed does not establish which part of the eruption reached the core. No mapped points are summed, no deposit thickness is inferred between contours, and the map repeats of core measurements add no weight.

## Reviewing the marks

[Numbered overview](marks.webp) · [Close-ups by group](groups.webp) · [Coordinates, literal labels and decisions](stations.csv)

These are original plots of picked data. The source plates and enlarged crops remain with the licensed copies. To check a reading, locate its number in the ledger and use the source frame below. Coordinates run right and down from the upper left. Checks on 29 December 2026 were repeat readings by the same reader, with the legend, adjacent symbols and original logs. They provide no independent validation.

![Locations of field and core marks](marks.webp)

![Reading groups with local labels and units](groups.webp)

### R3 · Guatemala

Fig. 3 on p. 60 of Rose et al. distinguishes **data points in metres** from isopach labels and from X marks of uncertain thickness. The authors describe a field survey of the fall as a unit, treat the two flows separately, report a maximum of 9 m and distinguish weathered or lost exposures (pp. 59–60). I infer whole local fall for the 16 measured points. Fig. 3 does not document both contacts at each one. I tested each reading as a minimum as well as by omission. Marks 17–27 are the eleven X symbols. None gives a lower threshold or a containing interval. The 1, 3 and 5 m lines, town squares and lake outline provide no thickness data.

For the edition in [provenance.json](provenance.json), use unrotated PDF page 4 (576 × 771 pt), native 2400 × 3210 monochrome scan, image object 36. Extract that image without resampling. Crop the half-open box (220, 321, 1160, 1006) in pixels. Add (220, 321) to a ledger position to recover a full-image position. Check the adjacent type within ±43 px horizontally and ±27 px vertically, enlarging by nearest neighbour. Original and enlarged reads in mark order agree at **0.8, 3.7, 3, 3.5, 6, 3.2, 5, 6, 9, 4, 4, 8, 6, 6, 3.5, 1.0 m**. Multiply by 100 for centimetres.

* At 1 a small round dot sits on the continuation of a dashed line. The adjacent 0.8, dot size and gap to the next dash support a point. Dropping it gives 245.7 km³. At 4 the last character has a flat top like 5. Reading 3.6 instead gives 240.2 km³.
* At 6–8 the dots by 5 and 6 locate two stations, in addition to the dot upper right of 3.2. The spacing and raised dots differ from the baseline decimal in 3.2. At 11–14 four dots give four separate readings. The two X symbols at 25–26 nearly meet. No coordinate has been merged across phases.

Use the 20 km bar from x = 116 to 279, north up. One pixel represents about 123 m. Tie the map to the basin enclosing the vent, where the station density is highest. Use the western, eastern, southern and northern extremes of the full GSHHG lake polygon in tile `f/8/10/2`. Fix the scale, then average the four translations.

| Extreme | x, y in crop | Longitude, latitude | Residual km |
|---|---|---|---:|
| West | 218, 272 | −91.282778, 14.708056 | 0.59 |
| East | 368, 298 | −91.114444, 14.693333 | 1.04 |
| South | 249, 352 | −91.249444, 14.618333 | 0.63 |
| North | 320, 239 | −91.172222, 14.750278 | 0.35 |

In degrees, longitude = −91.53368623 + x × 20/(163 × 107.70) and latitude = 15.01435718 − y × 20/(163 × 110.65). Use the unrounded mean translation for replay. Output decimals retain the transform. Allow kilometre-scale positional uncertainty near the lake and substantially more outside the controls.

| Independent town check | GeoNames ID | Square x, y | Residual km |
|---|---:|---|---:|
| Totonicapán | 3588258 | 154.5, 95 | 0.4 |
| Mazatenango | 3592609 | 127, 381.5 | 13.8 |
| Pochuta | 3591210 | 394, 374.5 | 6.1 |
| Antigua Guatemala | 3599699 | 703, 395.5 | 2.2 |
| Guatemala City | 3598132 | 877.5, 345.5 | 2.5 |
| Escuintla | 3595803 | 661, 615.5 | 3.5 |

The southwest town symbols make a poor regional datum. A least-squares affine fit through all six centres misses the four lake extremes by 3.0–6.7 km. The bar-based registration preserves the eastern lakeshore positions. A similarity fit to the four shore controls and the town affine fit bound two alternative readings of the map geometry. The source is a basin proxy at 14.70024° N, 91.18249° W ([GeoNames 3599628](https://www.geonames.org/3599628/)), consistent with the inference on p. 60. The old vent is unresolved. Test the modern lake centroid and four 4 km offsets. Registration and vent choices are independent of model performance.

### G17 · Road to Quetzaltenango

Cisneros de León et al. (2025), §§2.3 and 3.1, Figs. 1a, 2a, 2d–e and 3, identify two additional cuts northwest of the lake. Check their locations against the event fields in the linked PANGAEA tables. Their closest R3 numeric marks are 8.4 and 10.1 km away respectively. The logged samples have distinct locations and sections.

* **G17-42**, [Table S2](https://doi.org/10.1594/PANGAEA.973417) and [zircon data](https://doi.org/10.1594/PANGAEA.973420). The valley section exposes a white fine-lapilli pumice horizon with rare lithics. Use the approximate 2 m bed thickness. Fig. 2d shows a band between contrasting material, the description assigns the thickness to the deposit, and the authors report no truncation here. Infer a complete local bed, with a minimum and an omission test for possible concealed base or valley accumulation. G17-36 at a different cut is about 2.5 m of W ignimbrite. Exclude it.
* **G17-70**, [Table S1](https://doi.org/10.1594/PANGAEA.973421). The 2 m of stratified white pumice lapilli is the top of the tilted succession. The discordant younger cover could cut out upper W. Treat 200 cm as an interpreted minimum, retaining the measured remnant in survey replay. Leave out paleosols and G17-71, 72 and 73 below it. The glass data support W at 70 and distinguish the older beds.

### PI-7 · Lake Petén Itzá

[Kutterolf et al. (2016)](https://doi.org/10.1016/j.quascirev.2016.08.023), Figs. 1B and 11, pp. 205–207, Table 1 p. 211 and p. 217. Following the authors' CP11 identification from glass and texture, read **7A-30E-3, 81–89 cm** and **7B-40E-1, 0–12 cm** as separate 8 and 12 cm ash beds in neighboring holes. Zero here is a section coordinate. The authors describe two beds of these thicknesses, identify and reject reworked sands elsewhere, and report generally intact, graded deposits. Infer both complete. The top of the 7B interval at a section boundary is a particular risk, so test that bed alone and both beds as minima. Site PI-7 contributes two physical logs to one geographical group in validation. Mark 41 repeats 8 cm and adds no third bed.

[Martínez-Abarca et al. (2025)](https://doi.org/10.1594/PANGAEA.974170) give event ICDP-2004/03-PI7 at 16.99539° N, 89.79474° W in 46 m of water. Use this shared site position. Its location immediately south of [PI-1](https://doi.org/10.1594/PANGAEA.974169) and southwest of [PI-6](https://doi.org/10.1594/PANGAEA.974167) agrees with Fig. 1B. The [7A record](https://doi.org/10.58052/CDR0000UC) instead repeats 16.5482° N, 90.4543° W for holes at seven sites in the PETEN-11197 series, 86 km from PI-7 and outside the lake. Separate surveyed collars were unavailable. No artificial separation was applied.

### K11 · Western Gulf of Mexico

Use **italic point labels** in the WFT panel of Kutterolf et al. (2016), Fig. 11 p. 216. The caption distinguishes distal readings from bold contour labels. The brown OPT series belongs to another eruption. The black diamonds refer to [Rabek, Ledbetter & Williams (1985)](https://doi.org/10.1016/0033-5894%2885%2990044-4). Kutterolf et al. p. 207 correlate **W1** with CP11. The Gulf paper's original age model differs. This assignment relies on the later correlation, with no new glass match assumed. CP10, Y8 and D are Los Chocoyos.

Use unrotated PDF page 17, 595.276 × 793.701 pt, at 6 pixels per point, then recheck the crowded diamonds within (326, 356, 362, 387) and the Pacific dots within (369, 435, 395, 451) at 13–16 pixels per point. The ledger records page points. For example, in PyMuPDF use `doc[16].get_pixmap(matrix=fitz.Matrix(16,16), clip=(369,435,395,451))`. For the axis ticks use piecewise linear interpolation in each adjacent pair. The graticule repeats from the upper row.

| Coordinate | Tick positions in points | Geographic values in degrees |
|---|---|---|
| x | 313.47, 350.10, 386.54, 422.97, 460.36, 497.80 | −100, −95, −90, −85, −80, −75 |
| y | 535.30, 495.95, 458.205, 420.465, 383.44, 345.655, 303.62 | 0, 5, 10, 15, 20, 25, 30 |

At this scale a 2.35 pt diamond spans about 33 km. The lake star misses PI-7 by 12.3 km and marks 36, 38 and 39 miss the matching Meteor 228, 223 and 222 events by 13.6, 10.4 and 10.5 km. Keep approximate symbol centres for Gulf positions. The coordinates carry no navigation precision.

* Reads at overview and enlargement give 5 and 5 cm at 28–29. At 29 there is raster overprint at the end of the label. No second reading can be isolated there. The 3 cm to the left of the close pair and 6 cm below right give 3 and 6 at 30–31 in both reads. Assignment follows label proximity. Reversing these labels changes Single by 0.22 km³. Dropping the pair together adds 38 km³.
* The W1 ash layers are presented as measured bed thicknesses in the deposit inventory. I take these as whole local beds, subject to marine compaction, bioturbation, transport and correlation uncertainty. No individual contact descriptions were available for these four. Their collective minimum and omission tests are essential. Marks 32–34 have no defensible distinct number. No thickness is inherited from a nearby point or line.

### Pacific · Why C22 is 4 cm

[Kutterolf et al. (2008a)](https://doi.org/10.1029/2007GC001631), §4.2.1 pp. 10–11, Fig. 8a and Table 1, identify C22 at **Meteor M66-230**. The primary layer extends from 269 to 273 cm below seafloor. Exclude the reworked pod at 228–232 cm. The log distinguishes primary ash from pods, and [Kutterolf et al. (2008b)](https://doi.org/10.1029/2007GC001791), paragraph 17, confirms 4 cm. The authors do not recognize the proximal mafic base in this core. Its absence from the description of the distal primary bed gives no basis to add a value for scoria. The [PANGAEA cruise register](https://www.pangaea.de/expeditions/events/M66/3b?format=textfile) locates M66/3b_230, alias M66/3_230GC, on 17 November 2005 at 17:15 UTC, at 11.74867° N, 90.52050° W. This nominal position agrees with Fig. 1A of the 2016 paper and lies within 11.9 km of K11 mark 40.

The later map's blue **3 cm** by 35 remains real but unresolved. My first reading associated it with 229 by position. It lies 13.7 km from that core and 135 km from 230. The original cruise log places no C22 at 229. The 2008 authors also cite an occurrence in [Bowles et al. (1973)](https://doi.org/10.1130/0016-7606%281973%2984%3C2371%3AIODVAL%3E2.0.CO%3B2) at 242 cm below seafloor in RC-12-32. That depth gives no thickness. Neither the position nor the thickness of that particular ash bed could be confirmed independently. I withdrew the provisional 229 assignment and reran the analysis using 230. The map and core log might overlap, so only the identified bed enters. Marks 36–39 provide no additional attributed W measurements. The 2008 paper's station assignments distinguish C21 and C23 at several of the same sites.

## Search and outstanding records

Search on 29 December 2026 used English and Spanish, including accent-free names. Sources comprised Crossref, DataCite, PANGAEA, the available paper collection, the papers' references, and project and cruise registries. Some OpenAlex and Crossref queries were rate-limited. This is a targeted search with incomplete access.

* **Highlands.** Searched “Atitlán tephra W fall deposit Guatemala Rose pumice Pleistocene sites thickness McLean”, “pómez W caldera de Atitlán Guatemala tefra espesor afloramientos paleosuelos sondeos marinos sedimentos lacustres” and “Atitlán pómez W caída depósitos tefra espesor estratigrafía Guatemala ceniza lagos turberas”. Traced the Rose references to McLean (1970, University of Washington), Koch & McLean (1975, GSA Bulletin 86, 529–541) and Eggert & Lea (1978, Dartmouth). No accessible station list displaced Fig. 3. The recent age paper and [its data collection](https://doi.org/10.1594/PANGAEA.973416) provide the G17 additions. Repeated glass or zircon analyses do not supply new stations. The younger stratovolcano's Holocene record and studies specific to Los Chocoyos cannot supply W thicknesses.
* **Receiving archives.** Searched “Lake Peten Itza drilling project PI-7 coring Hodell PISDP”, “Petén Itzá sitio de perforación PI-7 Guatemala coordenadas testigos tefra”, 7A, 7B and PETEN-11197, including the ICDP logging project and DataCite. PI-7 alone yields CP11 in Table 1. The bog and other lake searches yielded no further measured W sections. The main Kutterolf text and Table 1 agree. Its supplemental files were inaccessible.
* **Marine and boreholes.** Searched “W-Fall Atitlán”, “Guatemala sedimentos marinos perforación 494 capa W”, “Ceniza W-1 pómez W Golfo de México tefracronología sedimentos marinos”, “W1 ash tephra bed Atlantic Caribbean Mexico Rabek core Y8 W1”, M66/3b, RC12-32 and variants. [DSDP 67 Site 494](https://www.deepseadrilling.org/67/volume/dsdp67_02.pdf) provides no securely identified W thickness here. The stratigraphic leads at 494 and 569 in Cisneros de León et al. Fig. 1 concern older beds and younger I, respectively. Checked the [2018 regional study record](https://doi.org/10.1029/2018GC007832), [Ledbetter (1985)](https://doi.org/10.1130/0016-7606%281985%2996%3C77%3ATOMTAT%3E2.0.CO%3B2), the original Meteor papers, NOAA sample index, Marine Geoscience Data System and Lamont repository routes. Some archive and publisher endpoints were unavailable. The Cambridge record for Rabek gives the W1 marker but access stopped at the abstract. Recovering its named cores and contacts, the RC-12-32 log, and the original numeric file for Fig. 11 would help resolve the largest uncertainty. No additional Caribbean W measurement could be tied to a core.

Only observational facts, original graphics and calculations are included. [PANGAEA](https://www.pangaea.de/) sample and site datasets cited above and [GeoNames Guatemala](https://download.geonames.org/export/dump/GT.zip) coordinates are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Positions derived from the field map are my calculations. See the [shoreline assets](../../../src/empirical_isopach/assets/shorelines/) for the lake mask. The [receipt](provenance.json) records SHA-256 values for the papers, event tables, control gazetteer and accepted files.

## What the field supports

The [whole-section Single](../../../docs/sections/atitlan-w.json) integrates to **240.39 km³ of bulk fallout**, with 121.58 km³ in the core and 118.81 km³ (49.4%) in the tail below 5.66 cm. Direct spatial quadrature of the displayed field gives 240.38668 km³. The extended-perimeter screen and the long unsampled interval between the near field and the Gulf make a precise volume hard to defend. For context, Kutterolf et al. (2016) report 151.5 km³ of tephra from their mapped distribution. Their outline, extrapolation and treatment of flows differ. Neither that number nor the early 3–8 km³ dense-rock estimate in Rose was a fitting target.

I inspected the terrain and nested lines at widths of 67, 550 and 3,650 km and tested the exported polygons against all sections. All eight levels close and contain the basin proxy. All 18 field positions plot on land and all seven core records in water under the full GSHHG mask. The source lies within the modern lake.

* Near the lake the thickest line encloses four readings, including the 900 and 800 cm columns. **Single misses four of six** measurements at or above 512 cm. The signed survey in the case comparison misses three. The 256 cm Single line misses R15. R01 gives 80 cm where the fit gives 279 cm. Local accumulation, erosion and position error cannot be separated here.
* The 8 and 16 cm lines extend 667 and 376 km, respectively. Both PI-7 beds share a prediction of 16.65 cm. The outer 4 cm line encloses 23 sections and reaches about 1,054 km. It misses G28 in the Gulf (3.42 versus 5 cm) and M66-230 (0.87 versus 4 cm). The thin western flank and the unsampled 135° sector clockwise from the Pacific core are poorly constrained.
* Hold the two holes together throughout. In the four spatial blocks the segmented map's mean absolute log error is **2.051** on 24 measured beds and **0.534** to the admissible side of the one minimum. The outer quarter withholds all seven lake and marine beds together. Error rises to **4.279**. Before segmentation the corresponding errors are 0.850, 0.376 and 1.820. These development scores show weak distal prediction. The [signed survey](../../../eruptions/atitlan-w/results/steered-phase-shapes/README.md) replays the 200 cm minimum as a point for fitting and scores it as an exceedance event. Its 232.2 km³ and 95.8% geographic coverage refer to that separate comparison.
* The survey's native median integral is 410.9 km³. Integrals of the pointwise quartile surfaces are 175.5 and 1,173 km³. There is no joint volume interval. [Fitted segments, power law and Weibull](../../../eruptions/atitlan-w/results/steered-phase-shapes/volume-methods/volume-methods.csv) give 219.6, 1,487 and 431.1 km³ under the same extended-perimeter selection. This spread reinforces the sensitivity to continuation beyond the observations.

### Reproducing the sensitivity table

The preliminary map-only Pacific identification was superseded on finding the original C22 log. I had seen that preliminary fit when I froze the revised 84 scenarios and standard folds. No model settings were tuned. To replay [sensitivity.csv](sensitivity.csv), vary copies of the phase register and rerun the stock Single reconstruction. Use the segmented field, compare the longest radii at 8 and 16 cm and evaluate all original positions even for omitted rows. Flags V, R8 and R16 mark absolute relative changes over 20%, X a change by more than a factor of two at any original site. Ten runs cross the volume threshold. The table includes the baseline.

| Change | Single km³ | Interpretation |
|---|---:|---|
| Omit the four Gulf readings | 42.12 | 8 cm reach contracts to 241 km. Dropping one Gulf core at a time gives 216–279 km³. |
| Use four Gulf minima | 42.55 | Loss of a two-sided distal thickness constraint matters almost as much as omission. |
| Omit M66-230 | 167.05 | One southern core strongly affects the inferred footprint despite the low fitted value there. |
| Omit both PI-7 holes | 236.05 | Keeping only 7A or only 7B gives 223.20 or 251.39 km³. |
| Read both PI-7 beds as minima | 295.63 | The local preservation judgment affects distal shape. |
| Omit all distal sections | 36.34 | The terrestrial survey alone cannot constrain the far field. |

The Omit column names dropped sections. Each `weaken-` case replaces that measurement by a minimum with a partial section. The `partial-` groups do the same for G17-42, R01, 7B, Gulf or all marine cores as named. `both-partial-7` applies to both PI-7 holes and `full-70` treats G17-70 as complete. These are counterfactual preservation tests. `pair-36` changes R04 to 360 cm. `swap-pair` interchanges G30 and G31. Offset cases translate all Gulf positions 0.15° east or west. Proxy cases shift the source 4 km along the named bearing or to the GSHHG centroid (−91.192584, 14.701978). Shore and affine cases use the alternative registrations described above.

For `pac-thin` substitute 3 cm at 230. For `pac-dot` and `pac-alt` substitute 3 cm at the map symbol and at registered 229 (−91.51083, 12.25100), respectively. For `pac-extra-dot` and `pac-extra` retain 230 and add the disputed reading at those respective positions. The four location tests give 191.94, 205.06, 227.72 and 252.54 km³. The primary choice follows the identified log regardless of volume.
