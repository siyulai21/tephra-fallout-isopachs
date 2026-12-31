# Campanian Ignimbrite worldwide occurrence review

The [Italian section crosswalk](rosi.md) replaces ten readings with 19, including three new locations and removal of three probable repeats. The survey still has 226 observations. The phase register has 273 rows for 227 sections. Its SHA-256 is `1707067b202b9de10b4570fab5e993b16c807caa0748a958286c6fe92e574857`.

The [ODP Leg 160 review](leg160.md) adds one partial Y-5 section at Site 964. The regional survey retains 226 observations. The section register has 264 rows for 227 sections. The [Lamont log review](lamont.md) refines 14 positions and checks recovery at 17 cores. The Lamont phase SHA-256 was `6bb75282db3e4e1a0eb638fe8663224f6d31a1eef3e34618e4d5b084762f59b1`.

The [field and station audit](field-20261229/README.md) adds Vlasca and Săgeata, narrows the Rasova limit to 10–30 cm and updates two Tyrrhenian stations. The [Vema and Conrad core logs](grain-modes.md) add one Y-5 bed and refine the partition at two more cores. That edition covered 226 sections with 263 phase rows. Its phase SHA-256 was `671f70409334409a42b0ee08db6a679839a7d654d8cc7c5aff1334e42bd675b2`.

## Marine transect across the southern Aegean

The [Expedition 398 logs and glass comparisons](aegean398.md) support a conditional 24 cm ceiling in U1598A and a 12 cm ash bed in U1599A. Both assignments to Y-5 are provisional. Neither resolves an eruptive pulse. That edition covered 223 observations, with 259 phase rows. The earlier counts and hashes below refer to prior editions.

[Reported observations](../../../inputs/campanian-ignimbrite-aegean398-reported.csv) · [Fitting input](../../../inputs/campanian-ignimbrite-aegean398-fitting.csv) · [Current receipt](aegean398-provenance.json)

Expedition 398 [phase register](../../../inputs/campanian-ignimbrite-phases.csv) SHA-256 `1f9dd20c9289012e985b688a56234931cb169dd1aa508594f315f0b6844530ff`.

## Lake Ohrid terrace cores

[Reported thicknesses](https://github.com/siyulai21/tephra-fallout-isopachs/blob/43a4a2eb89bd00ee6dfd3ae8cb670f8911916226/data/inputs/campanian-ignimbrite-ohrid-reported.csv) · [Fitting data](https://github.com/siyulai21/tephra-fallout-isopachs/blob/43a4a2eb89bd00ee6dfd3ae8cb670f8911916226/data/inputs/campanian-ignimbrite-ohrid-fitting.csv) · [Phase register](../../../inputs/campanian-ignimbrite-phases.csv) · [Current provenance](ohrid-provenance.json) · [Ohrid maps, contacts and position checks](ohrid/README.md)

**Co1200 and Co1201 are separate cores about 1.1 km apart.** [Lindhorst et al. (2010), pp. 3533–3535, 3541](https://doi.org/10.5194/bg-7-3531-2010) locate them on different terraces and describe distinct glass-correlated Y-5 beds. Replace the pooled OH-NE range of 16–35 cm with **35 cm** at OH-Co1200 and **16 cm** at OH-Co1201. Both records represent the visible main bed. Shoreline registration places each core to within several hundred metres. Lake transport could affect the lower terrace in particular.

The Lake Ohrid edition applies the [two core records](ohrid/stations.csv) after the [marine station corrections](marine-stations.csv) to the [earlier ledger](localities.csv). It retains 281 locality decisions, 221 accepted sections at 219 positions and 60 archive probes. The survey contains 144 measurements, 55 minima, 12 upper limits and 10 two-ended ranges. The phase table has 257 readings in 162 complete and 59 partial sections. No phase subdivision was inferred at Ohrid.

Ohrid phase SHA-256 is `c29efa6cebd13ccccef0baa67002f101d4cacc058512eac4eaed6e710b29e74c`. See [the previous tables and figures](https://github.com/siyulai21/tephra-fallout-isopachs/tree/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs). The remaining sections describe the preceding reviews and their original sample counts.

## Core positions checked against cruise records

The [station corrections](marine-stations.csv) supersede the coordinates in the [earlier locality ledger](localities.csv) only for the listed IDs. Retain every bed, qualifier and eruption assignment. The [reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/campanian-ignimbrite-occurrence-review-reported.csv) counts each log once. All rows at each affected [section](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/campanian-ignimbrite-phases.csv) move together. A shared core can record different eruptions at different depths.

For **27 Y-5 records** the displacement from two-decimal positions is 153–576 m. Most of this is rounding. The 27 sections contain 31 readings, including four split Plinian and co-ignimbrite pairs. Keep the two measured components disjoint at RC9-191, V10-69, V10-67 and RC9-185. At TR172-42, TR171-21, RC9-189 and RC9-190 the component estimates disagree with the logged beds. Keep the logged beds undivided. V10-68 already matches the station register.

* **Vema and Conrad.** Match the piston core ID and cruise, padding RC9 to RC09. The PANGAEA event catalogue gives station dates, depths and positions. For example, RC09-191 on 24 July 1965 has a depth of 2,345 m, consistent with [Martí et al., Table 1](../../../sources/campanian-ignimbrite/Marti-Table1.csv). TR171-21 and RC09-185 are **different cores**, even though both round to 34.45° N. Their water depths are 2,785 and 2,858 m.
* **Trident.** Read core number on p. 3 of each URI report (TR171 Table 1 and the single TR172 core list, called Table 1 here). In TR171, use the first column, distinct from the last column of ship station numbers. Where the TR172-19 scan is faint, use [Duman et al., supplementary table 3, row 73](../../Minoan/occurrence-review/duman-crosswalk.csv). The Minoan logs supply independent cross-checks on core keys and minute conversions. TR172-42 lies at 40°01.5′ N, 14°33.1′ E. The cruise list prints 748 m water depth while Martí gives 728 m. Retain the core ID and measured bed of 21 cm. The 528 cm recovery reaches the logged 405 cm interval.
* **V10-58.** Use the finer coordinates in [Downey, p. 153](https://www.maajournal.com/index.php/maa/article/download/258/204/390) for the [same Vema core](../../Minoan/occurrence-review/marine-stations.csv). The 2,283 m water depth agrees with V10. The younger 59 cm minimum is a separate deposit.

Decimal degrees are degrees plus minutes divided by 60. Retained decimal places support reproducibility and do not imply modern GPS accuracy. Offsets use the great-circle distance from each previous location with mean radius 6,371.0088 km. Event dates and elevations in the ledger refer to the ship deployments.

| Source inspected | SHA-256 of the retrieved edition |
|---|---|
| [V10 events](https://www.pangaea.de/expeditions/events/V10?format=textfile) | `3de3f6c9992062e4a48adbf925ed649d114c1c9e9599bdb7a2d07c80cf902809` |
| [downey](https://www.maajournal.com/index.php/maa/article/download/258/204/390) | `b5e6b8aaae2fd6948bad48a0eb6a09655ea97377d3dcd3c91be09577d278e009` |
| [V14 events](https://www.pangaea.de/expeditions/events/V14?format=textfile) | `35e24b95e843948d373996aa460880cc6e07bbaf050103273d1256682404fa12` |
| [RC09 events](https://www.pangaea.de/expeditions/events/RC09?format=textfile) | `35d8890b51eacc9382e8da371f7b1b86375c387361f6f35c9f931ec6b775ae75` |
| [TR171](https://web.uri.edu/wp-content/uploads/sites/916/TR171.pdf) | `8a6de6e27d3a5590e157ab75b1d72b8455f1295990b048fe3b91be2702edd848` |
| [TR172](https://web.uri.edu/wp-content/uploads/sites/916/TR172.pdf) | `c9276b066f906db17f22f80b78c50bcd8f848b566cdf803d5cd3ce5853c415ca` |

### Effect on the Y-5 fit

The [revised fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/eruptions/campanian-ignimbrite/README.md) gives **344.93 km³** against 344.88 previously. Outer-band intervals cover 49 of 51 measurements in both editions. The median at V10-49 remains low at 3.0 cm against a 10 cm bed. A more precise core location does not resolve local sediment redistribution.

## Local section coverage

**campanian-ignimbrite** · Of the previously undecided sections, 138 were judged complete and 3 partial. Use the five paired Plinian and co-ignimbrite sections and the undivided CI or Y5 marker inventories as local totals or bounds. Allow for material outside the interval at Ohrid where shards enter overlying sediment, CET1 at the erosion surface and the Stalać host horizon.

These judgments supersede earlier unresolved coverage labels. They include inferences from survey context. Phase attribution and measurement bounds are unchanged.

The review reconciles **280 site and source decisions** for Plinian and co-ignimbrite airfall from the 39.85 ± 0.14 ka Campanian Ignimbrite. The principal dataset grows from 201 to **220 observations at 218 positions**. Fifteen newly listed localities and four earlier occurrence records acquired quantitative evidence. Rasova’s published maximum replaces its earlier point reading. All 248 earlier decisions are traceable by ID. The 32 new entries include field occurrences and records with gravity transport or inadequate local thickness evidence. [Date of the eruption](https://doi.org/10.1038/srep45940) · [Full locality ledger](localities.csv) · [41 new or revised field assessments](field-records.csv) · [Previous 201-observation audit](../black-sea/README.md)

| Field evidence | Reported measurements | Reported minima | Upper limits | Two-ended ranges |
|---|---:|---:|---:|---:|
| Principal observations | 142 | 55 | 12 | 11 |

The fitting CSV treats the 55 minima as measurements at the stated minimum. It preserves their field qualifier and both ends of every interval. Read the `kind`, `value_cm` and `upper_cm` fields for modeled values. The `source_value_cm` field can contain core depth, description or a disturbed thickness. The locality age is the eruption reference age unless a cited field study supplies independent chronology. The 60 geolocated archive probes include some sites already represented by a bound in the fit. [Reported CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Campanian_Ignimbrite_occurrence_review.csv) · [Fitting CSV](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/eruptions/Campanian_Ignimbrite_occurrence_review_fit.csv) · [Input and source hashes](provenance.json) · [Archive evidence](archive-probes.json)

## Named cores and regional follow-up

| Core or locality | Evidence and decision |
|---|---|
| MD01-2430, western Marmara high | A normally graded **14 cm** bed at 15.06–15.20 mbsf carries the CI chemical signature. The overlying 6 mm sulfide-rich mud is separate. |
| MRS-CS18 and MRS-CS27, İmralı Basin | Independent MT2 beds at 2.030–2.110 m and 13.835–13.880 m give **8 and 4.5 cm**. Glass chemistry supports both correlations. |
| KET80-04, Tyrrhenian Sea | Reanalysis confirms C-13. The earlier 445 cm and later 442 cm refer to sample depths. The depleted core supplies an occurrence with unresolved atmospheric thickness. |
| DED87-07 and DED87-08 | In 07 the basal >12 cm unit is a syn-eruptive submarine gravity flow. Later redeposition and a separate chemical population affect higher laminae. In 08 a different study sampled a **~35 cm** bed interpreted as primary. Keep the two holes separate. |
| KET80-03, KET80-11, KET82-18 and KET80-22 | C-13 lies at 363, 325, 485 and 320 cm. The first three retain occurrence status and have separate C-10 horizons. KET80-22 was already fitted at **12 cm**. |
| CET1, CET2, CT85-5, CT85-6 and POS522/51 | At CET1 the largest local CI-host span supports **≤4 cm** conditional on retention immediately above an erosional surface. The CI-rich carbonate mud at CT85-5 gives a conditional **≤44 cm**. The overlying 10 cm turbidite is a separate unit. CET2, truncated CT85-6 and three amalgamated units at POS522/51 give no defensible atmospheric thickness. |
| Aegean core series | The Aksu article export adds four CI samples missing from the aggregate index. Seven sites yield two numeric widths and five field-log bounds. In the Chios Basin KC-13 has **14 cm** at 225–239 cm, with a chronological assignment and no retrieved independent local glass match. |
| M25/4-12 and JO 2004-1/1a | Albert’s Calabrian Rise type core provides **2.5 cm**. At Ohrid, the Albanian composite has an **11 cm** two-unit bed inside a **17 cm** shard-bearing horizon. The two JO drillings were 5 m apart and contribute one record. |

[Çağatay et al.](https://doi.org/10.1016/j.margeo.2015.01.005) · [Wulf et al.](https://doi.org/10.1016/j.quascirev.2021.107285) · [Flynn et al., including the independent core crosswalk](https://doi.org/10.1016/j.jvolgeores.2026.108781) · [Aegean source figure, close-ups and calculations](aegean/README.md) · [Ohrid field account](https://doi.org/10.1016/j.crte.2010.03.007)

## Land sections and archaeological sites

At Santuario the sampled Plinian fall supplies a **60 cm minimum** for the entire eruption. At Grotta del Cavallo the silver-grey CII layer yields **5–20 cm** in surviving exposures. Erosion weakens the upper endpoint. A red overlying archaeological layer also has the field name “CI”. Castelcivita, Magura and the Treska valley preserve quantitative thicknesses of deposits affected by wash, cave transport or slope redistribution. Their field profiles remain in the ledger. Rasova gives a local maximum of **30 cm**. Stalać supplies a conditional **70 cm** ceiling from the containing loess unit. Neither environmental proxy amplitudes nor uncalibrated shard counts measure ash bulk volume. [Santuario sampling](https://doi.org/10.1038/s41598-025-01100-4) · [Cavallo excavation supplement](https://doi.org/10.1038/s41467-024-51546-9) · [Rasova field study](https://doi.org/10.2478/s13386-013-0143-4) · [Stalać field study](https://doi.org/10.1038/srep36334)

At **Borshchevo 5** the southwest wall X218–Y46 preserves **12 cm** in unit 6b, between 2.70 and 2.82 m. Thin lenses and frost tails outside those contacts are recorded separately. Giaccio et al. analyzed a 15 cm exposure. Hoffecker et al. describe a usual 5–20 cm and localized thinning below 1 cm. Lisitsyn gives 25 cm as the excavation maximum. Use the measured wall once and compare a ≤25 cm interpretation and omission. The location 51.343° N, 39.122° E approximates the joint B5/B6 archaeological parcel, with about 1 km site uncertainty. It is the rounded mean of eight boundary vertices, converted from МСК-36 zone 1 with the Krassovsky ellipsoid, central meridian 38.483333333°, false easting 1,250,000 m and false northing −5,212,900.566 m. The v33 dating index combines Kostenki 9 and B5 under one label. Five other excavations at Kostenki now have separate occurrence records. [Excavation log, Fig. 3](https://www.researchgate.net/publication/288265110_Cultural_layers_of_Kostenki14_and_Borschevo5_sites_connected_with_layers_with_tephra) · [Ash geochemistry](https://doi.org/10.1016/j.jvolgeores.2007.10.007) · [Independent field account](https://doi.org/10.1016/j.jhevol.2008.08.018) · [Parcel vertices](field-borshchevo-parcel.csv) · [Heritage register](https://base.garant.ru/18181232/)

## Search coverage and open evidence

The search log gives literal English and regional-language queries, including Cyrillic, Greek, Arabic and Hebrew scripts. We followed station IDs, tephra codes, archive names, core cruises, field workers and synonyms through author publications, national excavation reports, thesis registers, data exports and later correlations. The crosswalk covers the full Martí locality compilation, Engwell marine and lake table, POS513, RESET, the earlier Black Sea review, Flynn’s C-13 table, European caves and candidate lookalikes. Localities without retrieved quantitative evidence remain available for subsequent review. [Searches and outcomes](field-search.csv) · [Compilation, alias and rejection crosswalk](field-crosswalk.csv) · [Primary sources, locators and inspected-file hashes](field-sources.csv)

The Greek dissertation reports Y-5 collectively in two cores southeast of Syrna. The public abstracts do not identify which hole or holes contain it or give the contacts. The register lists a full-text embargo through June 2028. In Bulgaria the national field inventory locates Toplitsa near Kunino. In Ukraine the glass from Roxolany matches Ciomadul. Croatian excavation reports attribute Ždrilo and Vlakno ash to Neapolitan Yellow Tuff. Northern Eifel mineral profiles, the disturbed Dead Sea horizon, anonymous eastern S2 records and cave shard counts retain the qualifications from the preceding audits. No surveyed absence or zero is implied by unsuccessful searches. [Greek dissertation](https://doi.org/10.12681/eadd/61997) · [Bulgarian excavation register](https://naim.bg/issuesFiles/AOR_2011.pdf) · [Roxolany glass data](https://doi.org/10.1002/jqs.2879) · [Croatian field proceedings](https://www.speleo.hr/wp-content/uploads/2024/12/Speloarh-kongres-2024_Zbornik-sazetaka.pdf)

Run `python -m benchmarks.european_airfall --verify` to replay the reported and fitted tables from the pinned field evidence. [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#campanian-ignimbrite) · [Principal fit, geographic holdouts and volumes](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/eruptions/campanian-ignimbrite/README.md) · [Omission and weaker-bound fits](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/campanian-occurrences/README.md) · [Preceding immutable edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/d15c2be997d63a4a334879a00ab74d65ab1967d4)

## Plinian and co-ignimbrite phase register

The [phase table](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/campanian-ignimbrite-phases.csv) has **256 readings in 220 sections**. It uses the same 218 positions and section keys as the [reported survey](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d9b2fd7a97667dd0424d68138be385a6cad6041d/data/inputs/campanian-ignimbrite-occurrence-review-reported.csv). Two pairs of Italian records coincide only at the precision of S2. Keep Italia28/47 and Italia31/60 separate. The published survey retains one observation per log for the principal reconstruction.

SHA-256 of the phase table is `72de91a722215c1527d4abfb1158711bdbbe286287813c1e4259985f90f645ea`.

### Medial Plinian pumice fall (PPF)

[Station key and decisions](plinian-key.png) · [Literal readings and review positions](plinian-layers.csv) · [Numbered map and paired station cards](../second-review/figures/README.md) · [Source identities](../second-review/sources.csv)

In [Scarpati & Perrotta (2016), pp. 1150–1152](https://doi.org/10.1130/B31331.1), Fig. 3 gives the layers present from A through E. The numbers **inside** those columns identify samples. Thicknesses come from the small numerals beside station diamonds in Fig. 4. We excluded contour lines, boxed contour labels and blank areas. The cumulative panel measures Plinian fallout alone. All 45 sections therefore remain partial for the eruption, even where all five layers occur. For joint use the units are A, B, C, D, E and Coignimbrite.

* **11 splits, 41 readings.** At 4 the A, C, D and E labels give 33, 2, 7 and 4 cm. The 46 cm cumulative label checks this partition. Use no extra row for 46 or for B. At 9 the upper A diamond reads 34, above station 10. The D top is eroded, so 22 cm gives a minimum. At 13 the erosion mark in Fig. 3 and the >57 cm total make the preserved 16 cm of D a floor. At 22 and 24 the signs are printed on D and E respectively. At 6 and 36 half-centimetre C labels give 50.5 and 14.5 cm against integer totals 50 and 15. Keep the printed precision, including the eroded D at 36 as a minimum.
* **13 single layers** match the log and printed minimum. **21 grouped readings** retain Fig. 3 membership with the one cumulative PPF measurement or bound. Orange cells in the key are candidates only. At Visciano (7) they sum to 129 cm against 112. Section 10 has its own 112 cm diamond. The assignment of Italia29 remains uncertain. At 28 the apparent sum matches but the E mark is near 33. At 34 and 35 one pair of labels could refer to either log. At 43 only A has a legible value. A wavy top in Fig. 3 (10 and 34) or an open E label (12, 16, 20 and 21) makes the preserved PPF a floor even where the cumulative label omits the sign. No residuals or redistributed thicknesses enter the table.

**Recheck on 24 December 2026 UTC.** The same reader checked panel readings against enlarged station windows and Fig. 3. This is a self-check. The ledger records the candidate, decision and reason, including every unresolved association. A dash marks an unread or unassigned value in a logged unit. The paired [profile IDs](../second-review/figures/profiles.csv) supply the georeferencing and its uncertainty. The five additional panels supply no new geographic positions. Within each panel, affine alignment to distributed diamonds gives review centres in original pixels from the top left, rounded to the nearest pixel. Centres locate the neighbourhood even for unlabelled stations. Check the adjacent marks before reading. The assigned labels agree on rereading for the splits. Seek a second reading of the grouped rows.

To check a station using a local copy of the cited paper, extract page 5 with `pdfimages -f 5 -l 5 -j paper.pdf sp`. The 2901 × 4055 JPEG has SHA-256 `a8b7160f59d1ef76efc15557b5083e5dce4d3d885903b49f67bb3498eccf699d`. The following makes an unmarked card for section 4, layer A. Substitute the two numbers in any ledger `*_xy` cell. The article and extracts stay local.

```sh
x=1741
y=3514
convert sp-000.jpg -crop "172x80+$((x-86))+$((y-40))" +repage -scale 300% card.png
```

Ledger SHA-256 is `69364d5e2f8176c9f12defba5881ce3c59e4a2a0fb424753db3a9df7bf233c0d`. Run `python -m pytest -q tests/test_phases_schema.py -k campanian` to compare the phase rows to both station keys, qualifiers and totals.

### Proximal sections and distal ash

* The proximal lower coarse lapilli correlate to A–D (p. 1152). At Trefola the three logged thicknesses give a minimum of 25 + 60 + 800 cm. P1 and P2 retain the conditional minima after subtracting the entire mixed upper 200 cm packet. The upper stratified deposit includes currents alongside the equivalent of E. Trecase and the western well retain 500 and 220 cm of basal pumice. R03-SM preserves the reported 20–25 m as a 2,000–2,500 cm component interval. Santuario gives about 60 cm. The last four have uncertain internal membership within the Plinian package. All seven logs remain partial.
* Of the ten [Martí et al. pairs](../../../sources/campanian-ignimbrite/Marti-Table1.csv), the [Methods and Table 1](https://doi.org/10.1038/srep21220) distinguish the sharp lapilli to vitric ash break at Monticchio J10 (16.5 + 13 cm) from grain-size estimates. J10 counts as complete. Keep the matching estimates at MONTEN, V10-69, V10-67 and RC9-185 as ambiguous. Use the logged contact at RC9-191. Do not treat them as direct contact measurements. In the [Engwell crosswalk](../second-review/engwell.csv), TR172-42, RC9-190, RC9-189 and TR171-21 give 21, 4.5, 9 and 1.5 cm against component sums of 15, 4, 10 and 2.5. Use the logged thickness once. [Wutke et al., §4.2.2 and Fig. 6A](https://pure.port.ac.uk/ws/files/1653093/Wutkeetal_Revised_PostPrint.pdf) describe a 23 cm bed and roughly equal portions but the basal subdivisions alone give 12.5 + 4.1 cm. This does not support splitting 23 equally or adding another J10 observation.

  **Four bimodal cores with conflicting totals.** [Martí et al., pp. 8–9, Geological datasets, Dataset 1](https://nora.nerc.ac.uk/id/eprint/513668/1/srep21220.pdf) selected ten deposits with distinct grain-size modes. Their Table 1 assigns both Plinian and co-ignimbrite contributions to the four cores below. This supports an `ambiguous` attribution at each of these sites. Bimodality alone does not prove separate contacts or the presence of every Plinian subunit. Keep `undifferentiated_distal` except at RC9-189, where [Fig. 4](grain-modes.md) provides an independent contact. Never rescale the estimates to force agreement.

  | Core | Engwell Table 1 no. | Logged bed (cm) | Martí Table 1 estimates (cm) |
  |---|---:|---:|---:|
  | TR172-42 | 26 | 21 | 11 + 4 |
  | RC9-190 | 29 | 4.5 | 1.4 + 2.6 |
  | RC9-189 | 32 | 9 | 5.2 + 4.8 |
  | TR171-21 | 15 | 1.5 | 0.32 + 2.18 |

  The inference is specific to the named samples. The broad discussion of unimodal distal ash on p. 9 supplies no site-specific split for the rest of S2.

* The [POS513 contact intervals](../../../sources/minoan/pangaea_937486.tsv) support 13 complete visible beds. Keep the published 8 cm at 53 (7.5 cm span). At 32 the core catcher interrupts recovery. The [locality logs](localities.csv) and [Aegean panels](aegean/README.md) support nine further bounded beds at LC21, KL51, Co1215, Co1204, MD01-2430, MRS-CS18, MRS-CS27, KC13 and MAR03-49-N13. Their phases remain unresolved. [Lz1120](https://doi.org/10.5194/bg-7-3273-2010) ends after 5 cm of ash, G1 lacks its top and I08T-30.14 has a 7 cm extraction gap. The latter retains a conditional ceiling only.
* [ODP Leg 160, ch. 5, Hole 964A](https://www-odp.tamu.edu/publications/160_IR/VOLUME/CHAPTERS/ir160_05.pdf) gives 36°15.623′ N, 17°44.990′ E, within 16 m of the [event register](https://www.pangaea.de/expeditions/events/Leg160). Retain that shipboard position. The 3 cm I3 description in Vakhrameeva et al. §4.2.6 identifies the bed. Sample 964A-1H-2-125.5 alone cannot establish recovery at both contacts.

The tally is **161 complete and 59 partial sections**. The 141 inferred decisions include 78 unimodal entries without bounding logs, 38 Y-5 correlations without secure whole-bed coverage, five field-log bounds and 20 diverse host or preservation cases including Co1202 with glass in overlying sediment. Seek the original section sheets before promoting these. [Smith et al.](https://doi.org/10.1007/s00445-016-1037-0) give pooled estimates and [Bellucci et al.](https://amq.aiqua.it/index.php/amq/article/download/569/502) describe adjacent Campanian tuffs. Neither yields a new isolated site reading here.
