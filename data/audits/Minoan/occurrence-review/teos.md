# Teos-2018-02 and Anatolian lake cores

30 December 2026 UTC · [Teos station and offsets](teos.csv) · [Source and input hashes](poseidon-provenance.json) · [Previous register](https://github.com/siyulai21/tephra-fallout-isopachs/blob/134863493834ab4b48cedc0709c809658c7ea073/data/inputs/minoan-phases.csv)

At **D26-129** keep one **10 cm** measurement and move the point 889 m to the inferred drilling area. The [reported survey](../../../inputs/minoan-poseidon-reported.csv) and [fitting copy](../../../inputs/minoan-poseidon-fitting.csv) still cover 168 sites. The [phase register](../../../inputs/minoan-phases.csv) still covers 191 sections. This correction applies to the undivided local Minoan bed. No precursor or main-phase split follows from the drilling work.

## What the field report measured

[Duman et al. (2026)](https://doi.org/10.1007/s00445-026-02028-x), Supplementary Information 2, sheet 1 row 129, list one 10 cm Minoan reading at Teos, 38.17958333° N, 26.78328333° E, as archaeological. Sheet 2 row 30 identifies [Vardar, İlhan & Öner (2020)](https://doi.org/10.26650/JGEOG2020-0014). The [crosswalk](duman-crosswalk.csv) preserves that record.

Check all 11 profiles in [the original article](https://dergipark.org.tr/tr/download/article-file/1179458#page=8), Table 1, pp. 330–333. Only **Teos-2018-02** (TEOS-02) has a reported 10 cm tephra layer. Read the end of the left column across to the top of the right column on p. 331. The 580–600 cm depth range locates the observation. The authors state a 10 cm thickness within it. Figure 7 labels that same 11 m drive. The marine to coastal marsh transition underlies the archaeological deposits. The field log treats the horizon as one identifiable bed within a longer sequence. Infer complete local preservation conditional on limited redistribution in shallow water.

The authors initially consider Santorini and Nisyros, then report preliminary elemental agreement with the Minoan eruption on pp. 331–333 and in the extended abstract. The annotated photo still carries a question mark. The 3320 cal BP determination at 10 m belongs to **Teos-2019-01**, a different hole in marine sediment. It cannot directly date this ash. No other local bed thickness is given for 2018-01, -03, -04 or 2019-01 through -07. In particular, 2019-06 stopped at 2.5 m. No absence or numerical limit follows for any of them.

## Reconstructing the drilling area

The Table 1 coordinates for 2018-02, E 482191.60 and N 4228959.01 m, put it 3024 and 3298 m from 2019-05 and 2019-06. According to p. 333, these holes are about 170 m northwest and 200 m southwest of 2018-02. The 2018-02 point in Fig. 4 is between those latitudes, east of both. The printed coordinates put it north even of 2018-03 and -04, reversing the order shown in Figs. 4–5. The 2018-01 row also fails its reported tie to 2019-06. Do not transpose the 2018 rows or take the compiler's settlement point as a drill fix.

Use the measured 2019 grid and the two written offsets. Independent checks on Table 1 give 356 m between 2019-01 and -03 (reported about 350 m east), 442 m from -03 to -04 (about 450 m north), 495 m from -04 to -05 (about 500 m west) and 66 m from -06 to -07 (about 60 m east). The field map checks the order only. No position or thickness was digitized.

* The control centres in metres are (481796.88, 4225960.98) and (481758.56, 4225689.21), 274.46 m apart. Intersect circles of nominal radii 170 and 200 m. The western solution at (481658, 4225862) puts both controls to the east. Only the eastern solution at (481903, 4225828) satisfies both directions.
* Assume UTM zone 35N at Seferihisar. Transform easting first from EPSG 32635 to 4326 and round to **26.7934° E, 38.1802° N**. The earlier Duman point would be 802 and 743 m from the controls under the same projection. The nearest other fitted section is D26-171, 45.96 km away.
* The paper does not specify a datum. Substituting ED50 / UTM 35N (EPSG 23035) gives approximately 26.7929° E, 38.1785° N. Perturbing each nominal distance by ±20 m gives intersections within 36 m of the adopted point under WGS84, or up to about 220 m under ED50. This is a sensitivity check on an approximate position, with no formal survey error assigned. Test the previous point and omission if this interpretation matters. A dated field sheet or author correction could supersede the offset solution.

## Other Z-2 leads

DergiPark searches included “Teos Vardar”, “Teos paleo”, “Santorini külleri”, “Gölhisar tefra”, “Gölcük Santorini”, “Köyceğiz gölü sondaj”, “Madra tefra” and “Karagöl Santorini”. Crossref and DataCite searches followed Santorini, Thera, Minoan tephra, Z-2 and eastern Mediterranean marine cores. Greek and Turkish broad searches through OpenAlex returned rate limits. Use the named Turkish reports and [RESET catalogue](https://intchron.org/archive/RESET/RESET/index.json) for the observations below.

* [Yiğitbaşıoğlu (2003), pp. 72–73 and Table 1](https://dergipark.org.tr/tr/download/article-file/691784#page=4) describes participation at Gölhisar and a 1–4 cm layer over peat at approximately 2.5 m, varying with microtopography. [QUEST703/9](https://intchron.org/public.php?record=reset/Golhisar_Golu) likewise places the 1993 sample at 2.5 m with a 0.04 m range. The archive identifies the lake, with no separate drive fix. K23-082 is the [GHA/B composite](https://doi.org/10.1002/jqs.1062), 4–6 cm at 275 cm. Retain its section-specific range. The two accounts may overlap. Do not duplicate the site or replace the composite limits with variation across the lakeshore. Seek a crosswalk to the individual drives.
* The same report repeats up to 12 cm at Gölcük and 9 cm at Köyceğiz, consistent with K23-083 and K23-081. [Sullivan's QUEST722/9 record](https://intchron.org/doi/10.1038/333552a0) places the 12 cm bed at 8.94 m. [Vardar & Öner (2016), pp. 23–24 and 29–32](https://dergipark.org.tr/en/download/article-file/690685) report an average of 10 cm for the Gölcük G1–G3 group. Individual readings cannot be recovered from the mean. Their 5–10 cm Eşen transect is D26-122. Bayraklı hole 8 includes another compositional population.
* Of 489 RESET records, nine have a Minoan (Z2) entry in the Tephras series. Besides those two lake records, GeoB 7622-2, 7624-1 and 7625-2 give sample depths of 400, 451 and 467 cm without recorded widths. MAR03-25 N3 is at 20/45 cm on two depth conventions. TR172-22 QUEST923/9 has a 0.045 m sample span and LC21/12C/0.940/V a 0.01 m span. Neither independently supersedes the [logged beds](field-20261229/README.md). WP4_GRE_VM06 is an unlocated proximal sample. No additional whole-bed measurement follows from those sample records.

The [receipt](poseidon-provenance.json) identifies the source files. The published articles and full database stay at their hosts.

## Location and attribution sensitivity

Moving D26-129 by 889 m changes the [Single estimate](../../../../eruptions/minoan/README.md) from 32.1950 to 32.1952 km³ and Joint from 30.7543 to 30.7525 km³. The Single 2 cm line still reaches about 554 km east-southeast. The relocated 10 cm bed lies well above the local Single prediction of 3.89 cm. The new point does little to resolve that discrepancy.

The preliminary correlation matters more to the joint result. Omitting the bed gives 32.196 km³ for Single and 32.923 for Joint. If the layer retained the full local fall plus other sediment, treating 10 cm as a ceiling gives 32.221 and 32.849 km³. Neither alternative identifies a phase. The current joint map includes 10.08 km³ of unassigned excess.

Single mean absolute log errors on measurements stay at 0.883 in spatial blocks and 0.941 in the outer quarter to three decimals. Using current splits in both editions, 85 unchanged block measurements and 34 unchanged distal measurements give 0.880 and 0.958 respectively in both fits.
