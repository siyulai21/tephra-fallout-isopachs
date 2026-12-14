# Historical evidence and repeated surveys at Mount Fuji

The [GSJ survey](../README.md) and the older papers often describe the same outcrop. This directory separates evidence for a bed’s thickness from evidence for its position, age or correlation. The case ledgers give the adjudication for each locality. The [snapshot register](revisions.json) and the pre-map receipts in [Ōsawa](osawa-plates.json) and [S-18](east-plates.json) preserve earlier observation hashes. Each historical inclusion or reassignment can be checked against a corresponding survey variant.

## Search and source hierarchy

On 13–14 December 2026 we followed the compilations back to individual sections and then forward to revised descriptions, a map erratum, regional field inventories and later summit and lake work. Search terms included 富士火山, 新富士, 宝永, 大沢, 三島岳, 剣ヶ峰, 湯舟第二, 湯舟2, 湯船, S-22, S-18, 小富士, 御殿場, 大沼, 山中湖, 滝沢, 須走 and site and sample identifiers. The target units extend beyond the road sections, into the Fuji foothills, the Ashigara and Sagami basins and the southern Kantō plain. Search routes included GSJ open files and maps, J-STAGE, CiNii, conference proceedings, municipal excavation summaries, KAKEN reports and English-language indexes. The [source list](../upstream.json), [additional references](context-references.json) and [coverage notes](context-sections.json) identify the editions inspected.

* OFR 702 has the largest common station register. OFR 732 has component logs and revised interpretations. In the [22 shared profiles](comparison.json) the [physical-bed crosswalk](exposure-crosswalk.csv) records 37 unchanged assignments, 9 reassignments, 6 rows without a target bed and 1 deeper exposure. Counts refer to rows across all three horizons. A later paper can repeat an error or report a shorter exposure. We used component thicknesses, contacts, samples and location to decide each exception.
* For Miyaji’s 1988 survey, the numbered index and correlated section columns are partial controls on the distribution maps. We found no complete matching station table for the anonymous marks. The printed local numerals can add measurements. A contour label, a line through a section, or the absence of a number cannot.
* At Ōnuma, the table resolves only one pair of bed thicknesses. The other sections require Figure 2. At Koyama’s road sections we prefer the written values and use the graph to check their association and to measure the minimum visible exposure at 77.
* The GSJ plates permit checks on values absent from a table, particularly Ōsawa and the Kōfuji S-18 minimum. The [Ōsawa](osawa-marks.csv) and [eastern](east-marks.csv) mark inventories keep every station used for registration, all labels under dispute and the repeats. Only the adopted station values enter the fitting files.

## Miyaji (1988)

[Activity history of Younger Fuji Volcano](https://doi.org/10.5575/geosoc.94.433), Figures 1, 3 and 5. The [map transcript](miyaji-marks.csv) includes initial and independent readings and a record of disagreements. Of 96 candidates on Yu-2, 64 are plotted thicknesses, 11 are zeros, 5 include an unresolved plus, 3 remain uncertain and 13 are screened out. Of 67 on Ōsawa, 62 are plotted thicknesses. Margins, dashes, parts of numerals and contour labels survive in the candidate list for review. The 53 [Hōei marks](miyaji-hoei-total.csv) are whole-event evidence on a different panel. None represents an opening-unit measurement.

### Position

The three [frame definitions and control residuals](map-registration.json) preserve the scan geometry. The two ticks on either axis define the printed meridian and parallel independently. The scale bar gives metres per horizontal pixel and the scan densities correct the vertical scale. We convert local east and north offsets to a point on the Bessel ellipsoid, then apply the recorded Tokyo-to-WGS 84 pipeline. The crater centres, the named Suginasawa exposure and [Lake Yamanaka](yamanaka-source.json) are independent checks. The lake proxy uses the edge of a connected level surface in [GSI elevation tiles](yamanaka.csv). The crater symbols can differ from the true vents.

| Independent check | Tokyo interpretation, m | WGS 84 interpretation, m |
|---|---:|---:|
| Summit, index / Yu-2 / Ōsawa | 255 / 223 / 189 | 679 / 644 / 600 |
| Hōei crater, index / Yu-2 / Ōsawa | 238 / 204 / 159 | 695 / 553 / 547 |
| Suginasawa, index / Yu-2 | 415 / 395 | 710 / 648 |

The coherent Tokyo solution has smaller residuals at all eight checks. An independent inverse azimuthal-equidistant projection on Bessel, then EPSG:4301 to EPSG:4326, reproduced the 160 rounded plotted positions within 0.69 m. This checks the calculation. The source can still displace an outcrop by hundreds of metres. The `historical-wgs84` comparison moves the whole legacy panel together.

We searched for possible repeats within **800 m**. This covers the observed crest offsets and roughly twice the Suginasawa residual, allowing for errors in two different registrations. It is a triage distance. A shared name, matching beds and sample identifiers can establish a repeat across any distance. Two stations explicitly distinguished on a map or separated by height, drainage, host or stratigraphy may both survive inside the search radius. The case `historical-positions.csv` files preserve both geographic solutions and both nearest neighbours in the starting survey. The case-specific repeat comparisons test unresolved choices.

### Section ties

The [21-section transcript](miyaji-logs.csv) records contact picks and a second reading where available. We compare thicknesses measured against the five-metre scale with candidate printed numerals and trace the guides across section boundaries. For an interval the calculation allows two pixels at each contact and each scale endpoint and rounds outward to whole centimetres. See the [section replay](../../../../benchmarks/pacific_fuji_miyaji.py). A thin ash band, a soil horizon containing scoria and a discrete fall bed carry different information.

The lower horizontal leader leaving section 356 is distinct from the diagonal above it. Following that lower guide, S-18 continues through sections 930, 933, 230, 216+218 and 980 above the older succession. Mistaking the separate lower S-17′ leader at the preceding section would change the assignment. The `without-lower-guide` trial removes the affected readings. The broken Yu-2 guide at 980 traverses soil. The diagram supplies no independent Yu-2 thickness there. Section 573 is tied to GSJ Loc. 115 in Yamamoto et al. (2020) §3.7. Both its older section and its revised log remain in the corresponding case records.

## Peat, silt and terrestrial sections at Ōnuma

[Miyaji and Suzuki (1986)](https://doi.org/10.4116/jaqua.25.225), pp. 226–227, Figures 1 and 2, Table 1 and §§2–3. The [source receipt](ohnuma.json) includes all five sections, source raster hashes, scale readings, map ticks and four terrain-control groups. The map lacks a geographical grid. The scale and north define the geometry. The [fit](ohnuma-registration.json) compares the drawn 450, 500 and 550 m contours with local elevations. The all-group position of 361 is 138.9531181° E, 35.2962563° N. The 11.45 m terrain mismatch describes elevation. Shifts of the best positions using the low and high control groups provide a horizontal registration check.

Two readers checked [ten site and horizon pairs](ohnuma-logs.csv) on the original scan. They recorded upper and lower contacts for every exposed bed. The table’s 10 + 7 cm Yu-2 and 11 cm S-18 identify 361 by the subdivision in the upper bed and the thickness of each bed. At 953 the approximately 9 cm upper bed rests directly on gravel. The lower bed is unexposed. Section 953 and the nearby compatible 8 cm mark MY88-Y081 contribute one upper observation. At 951 and 923 the upper and lower scoria have discrete contacts in silt. The neighbouring central peat section 361 and the eastern section 927 are distinct in the original map and descriptions. The cross-section spacing on Figure 2 cannot establish map distances. A shared indication of the pair and intact contacts support conditional inclusion. Settling, compaction, local erosion or lake focusing remain plausible. Both the silt subset and the Ōnuma contribution have omission tests.

## Other regional checks

[Izumi et al. (1977)](https://doi.org/10.4116/jaqua.16.87), [Uesugi et al. (1987)](https://doi.org/10.4116/jaqua.26.59) and [Koyama (1998)](https://doi.org/10.18940/kazan.43.5_349) have separate [map scales and directions](context-map.json). Keep the [shore checks](context-map-checks.csv) separate from the [Koyama elevation comparisons](koyama-terrain.json). The latter discriminate exposures 58 and GSJ Loc. 147 under several elevation tolerances. A landform match can constrain a location without establishing the horizon.

The [regional site register](context-sites.csv) includes outcrops in the 1996 Quaternary inventory, dated sections, records of mean maximum grain size, cores and possible repeats. The original strings and locality-specific limitations matter. In particular the published pairs for KT-27 and KT-40 miss the named districts. At KT-23 the 5 cm band encloses the labelled scoria and soil. A sharp primary upper contact still needs an excavation section or photographs. A host-width comparison is possible but the presence alone supplies no upper limit. Additional dated and chemically identified sections in the Japanese literature and field registers would be especially useful at the summit and north of the mountain.

## Replaying the historical controls

Use the shared [source replay](../README.md#replay-from-the-repository-root). These additional commands check the preserved derivations without access to the literature copies.

```sh
python -m benchmarks.pacific_fuji_context
python -m benchmarks.pacific_fuji_ohnuma
python -m benchmarks.pacific_fuji_east --verify
```

To inspect original pixels, supply the locally held article PDFs and Poppler `pdfimages`. The program for Miyaji writes the unmarked and numbered panels, close-ups and section checks under `results/pacific/miyaji-review`. The original works retain their publication rights. The [receipt for the controls](context-map.json) and each case’s station and mark tables remain available independently of these files.

```sh
python -m benchmarks.pacific_fuji_miyaji_visual --paper "$MY88"
python -m benchmarks.pacific_fuji_context --paper KO98 "$KO98" --paper UE87 "$UE87" --paper IZ77 "$IZ77"
python -m benchmarks.pacific_fuji_ohnuma --paper "$MS86"
python -m benchmarks.pacific_fuji_osawa --paper YA14 "$YA14" --paper TA16 "$TA16" --paper YA20 "$YA20"
python -m benchmarks.pacific_fuji_east --verify --paper TA16 "$TA16" --paper YA20 "$YA20"
```

Here `MY88` and `MS86` identify the two papers linked above. `KO98`, `UE87` and `IZ77` identify the three regional studies. `YA14`, `TA16` and `YA20` refer to [Yamamoto (2014)](https://www.gsj.jp/data/openfile/no0606/openfile-606.pdf), [Takada et al. (2016)](https://www.gsj.jp/data/MISC/PDF/GSJ_MAP_MISC_012_2016_D.pdf) and [Yamamoto et al. (2020)](https://doi.org/10.9795/bullgsj.71.517).
