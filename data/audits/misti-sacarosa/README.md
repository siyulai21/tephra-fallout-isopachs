# Sacarosa fallout from Misti, southern Peru

The 38.5–32.4 ka cal BP Sacarosa eruption left fine basal pumice and a coarser upper package west and southwest of the volcano. The catalogue covers both in 40 sections, including 13 minima. At the three separately logged sites, the underlying and overlying reworked beds remain outside the totals.

[Reported evidence](../../inputs/misti-sacarosa-reported.csv) · [Fitted thicknesses](../../inputs/misti-sacarosa-fitting.csv) · [Disjoint phase table](../../inputs/misti-sacarosa-phases.csv) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#misti-sacarosa) · [Reconstruction](../../../eruptions/misti-sacarosa/README.md)

## What the thicknesses represent

Sacarosa fills a gap in the Central Volcanic Zone. This is the first Peruvian case in this edition. [Harpel et al. (2023)](https://doi.org/10.1007/s00445-023-01654-z), *Bulletin of Volcanology* 85, 46, pp. 2–5, 7–9 and 15–20, correlate [Legros's D1](https://doi.org/10.1016/S0895-9811(00)00062-6) with Sacaroso (Mariño), Sacaroide (Cacya) and Sacarosa (Cuno). Use the modeled calendar range. The often quoted 33,690 ± 230 radiocarbon years at MI16-133 dates associated material.

The two well sorted, massive fall layers have a diffuse internal contact. `Lower` denotes the finer basal layer and `Upper` the coarser material above it. These names describe textural packages within one fall. Both contain two pumice types. Counting each pumice type as a separate layer would duplicate thickness. The target excludes Cogollo, Anchi, Conchito, Chuma, Ceniza Gris, flow deposits, ignimbrite and reworked material.

The survey selected flat or gentle surfaces without obvious excess from dry ravel. A dark, often charcoal-bearing paleosol commonly marks the base. Figure 2b–c shows younger cover and Fig. 2a gives schematic stratigraphy. Specimen depths and drawn heights there give no additional bed thicknesses. The authors map the local deposit as a unit. I take unqualified thicknesses as complete where the map gives no contrary indication, based on that sampling protocol and the explicit distinction between full values and minima. This is a section judgment from context. The paper does not describe both contacts at every dot.

- The 37 mapped sections each contribute one `ALL` / `cumulative_all` row. This specifies the target of measurement. The 13 greater-than readings constrain only the preserved part of that target. Each is `minimum` and `partial`, with the operator retained in the source record. The section model treats each as a lower bound. The source survey replay fits the stated floor. The other 24 are complete.
- Three logged sections each supply exactly two disjoint rows at a common physical section. Each contributes one sum to the survey and fit. All three are complete. The 43 phase records therefore represent **40 sections, 27 complete and 13 partial**. With three direct measurements per package, neither reaches the eight-site requirement for separate maps.

## Three sections in the later survey

[Cueva & Mariño (2025), INGEMMET C100](https://hdl.handle.net/20.500.12544/5309), pp. 28 and 32–33, Fig. 3.9 and the two documents in Anexos 1–2, identify these three columns. [Bed ledger](logs.csv) gives the Annex 1 plate numbers separately from the map IDs. The text describes up to four successive levels, the first fine and the rest coarse. All numbers below are cm, from base to top.

| Section | Logged fall | Treatment of contacts and location |
|---|---|---|
| C04, Carretera a Charcani V | 45 + 52 = **97** | Bounded by reworked material of 30–35 below and 2–3 above. The header repeats the Tres Arbolitos fix (236228 E, 8194526 N, 3357 m). Use the upper Sacarosa sample MIS-VR21-021D in Annex 2, 233454 E, 8198282 N. |
| C06, Nuevo Perú | 45 + 65 = **110** | Exclude underlying reworking and the separate fine ash above. The location 231326 E, 8192392 N agrees within 5 m with the MIS-VR21-020 suite and the prose reports 1.1 m. |
| C16, Cementerio San Luis | 10 + (20 + 60 + 4) = **94** | Organic, charcoal-bearing soil below and Ceniza Gris above bound the fall. Keep the three contiguous coarse levels together as 84. The group label says **101**. The four listed beds leave 7 cm unexplained. Test 101 separately without allocating the difference to any bed. Use the printed 233192 E, 8189292 N. |

I interpreted the grid as WGS84 UTM 19S (EPSG 32719). On a 1072 × 1516 rendering of Fig. 3.9 the 230, 240 and 250 km easting ticks lie near x = 163, 344 and 525. Northings 8200 and 8190 km lie near y = 301 and 483. The accepted fixes project to about (226,332), (187,439) and (221,496) on the three markers. The repeated C04 header would put the section several kilometres away. Transform easting then northing to WGS84 longitude and latitude.

The closest Harpel picks are H26, H30 and H37, respectively 110, 233 and 137 m away. These exceed a symbol radius (about 86 m). The studies do not establish identical cuts, and the thicknesses differ. Retain separate locations and test omission of each survey's nearby sites. Reoccupation is possible. No heights were transferred between maps. The Pastores column on plate 6 does not identify a further Sacarosa bed. The regional 120 cm maximum refers back to the field survey. C100 also distinguishes “Sacarosa SE” in the southeast. Its Laguna Salinas columns (plates 12–13) use Granular. Neither a common name fragment nor a similar age establishes correlation with D1.

## Reading Fig. 1b

The original [INGEMMET](https://hdl.handle.net/20.500.12544/4753) and [IGP](https://hdl.handle.net/20.500.12816/5453) copies supply the same [unmodified Fig. 1](figure-1.jpg). Panel b labels local deposit thickness in cm. Panel c labels average maximum pumice diameter in cm. Neither the clast sizes nor any isopach, dashed or solid, supplied a thickness. Panel c provides a check on positions only. Its corresponding terrain is displaced about +1 px right and +575 px down from b. These panels do not represent successive falls.

**[Numbered station map](numbered.webp)** · [H01–10](readings-1.webp) · [H11–20](readings-2.webp) · [H21–30](readings-3.webp) · [H31–37 and X75](readings-4.webp) · [Picks and readings](marks.csv)

Harpel et al. (2023), [Fig. 1](https://doi.org/10.1007/s00445-023-01654-z), reproduced under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per pp. 20–21. The map and reading sheets add cropping, enlargement, leaders, IDs, rings and notes. The files are `Harpel-The_late_Pleistocene_Sacarosa.pdf` and `Harpel_et_al_2023_Bulletin_of_Volcanology.pdf`. The JPEG on p. 2 (image objects 62 and 34 respectively) is 1500 × 1275. Use the upper left outer corner as origin, x right, y down, pixel centres at half integers. The numbered crop covers [475,1499) × [0,595). Each unmarked detail starts at floor(x) − 46, floor(y) − 29 and shows 92 × 58 native pixels enlarged fourfold by nearest neighbour. The marked copy locates the pick. The four reading sheets use lossless WebP. The compressed, numbered overview serves only as a locator. The [source digests](provenance.json) distinguish the editions.

**Reconciliation remains provisional.** Methods (p. 3) gives 40 localities, 36 thicknesses and 28 clast measurements. I count 38 potential thickness labels including an overprint, associated with 37 apparent station centres. The 37 map readings plus three later sections happen to give 40. They do not reproduce a roster of the authors' 40 sites. Neither the discrepancy of one thickness nor the identities of the four localities without reported measurements can be resolved from the map. H numbers identify picks in this audit. First and check readings are two inspections by the same reader on 27 December 2026. No unseen station was generated to force a count.

- H02/H03 each have a 40 beside a dot. H08/H09 carry >12 and 80. H15's >30 crosses a line. In the tightest groups H26/H27 (90 and 102), H30/H31 (118 and >60) and H33/H34 (>34 and 110), two labels flank elongated, touching marks. The estimated centres are only about 2–4 px apart. The assignments follow the adjacent lobes. These are uncertain pairs, never added to one another. The sensitivity checks exchange labels, drop one member per tight pair and exchange H29 (>53) with H30.
- H20 has 83 beside the northern dot. Immediately below, 75 and >38 compete for H19. There is no clear third dot. Retain only the shared weaker constraint >38. X75 records the position of the numeral alone, excluded from the model. Also test 75 at H19 and omission of this cluster.
- H17 has 87 beside its own dot, close to the dated MI16-133 section. An earlier column gives 83. I tested that thickness as an alternative at H17. It supplies no independent station.

### Geographic registration

Assume WGS84 for the geographic frame. Fit a plane to each coordinate separately by ordinary least squares on [the frame ticks](ticks.csv), using the `Used` column. With (x,y) as above and angles in degrees, the rounded transformations are

```text
longitude = −71.7866563 + 0.000322320360 x − 0.000003898270 y
 latitude = −16.2194920 − 0.000003377173 x − 0.000310362166 y
```

**The first two printed longitudes are inconsistent with the terrain.** At this latitude the printed 71.70°, 71.55°, 71.40° W would stretch east–west distances by about 50% against the 10 km scale (about 290 px). Use 71.60°, 71.50°, 71.40° W across the top and corresponding bottom ticks, consistent with panel c. Retain the four printed right-edge latitudes and assign matching values to the opposite ticks. Maximum absolute fitted residuals are 14.34 m east–west and 41.19 m north–south. These are internal residuals. The dots are about five pixels across at 34.5 m/px. Decimal places preserve the transform for replay.

Independent checks on the correction follow.

- H17 at (823.8,253.4) gives 71.52212° W, 16.30092° S, about 16 m from MI16-133 in Table 5. H37 at (903.5,448.2) gives 71.49719° W, 16.36165° S, about 44 m from MI17-09. MI15-23 near Pastores has no comparably close dot or independently linked thickness. Dating samples add no bed widths.
- I compared 24 patches of the background relief with [Copernicus DEM GLO-30](https://doi.org/10.5270/ESA-c5d3d65) tile S17 W072, bilinearly sampled at pixel centres. For eastward and downward finite differences p and q, use (18 + 0.707(p + q)) / √(35² + p² + q²). Subtract a Gaussian blur (σ = 5 px) from each image, divide by its standard deviation and clip at ±1.8. Centre 92 × 92 windows at x = 598, 738, 888, 1028, 1182, 1305 and y = 136, 243, 348, 471. Peak normalized correlations within ±18 px fall within two pixels per axis (at most 98 m diagonally). This checks registration, leaving ambiguity within dense groups. Copernicus DEM © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the EU and ESA.
- The [INGEMMET C60](https://hdl.handle.net/20.500.12544/310) crater pair 242900, 8196400 fits 19S as easting then northing by magnitude and position against the Misti symbol. This gives the common vent (−71.406013, −16.299676). It represents the modern crater. Perturbations below check uncertainty in the ancient source.

## Search and stopping decisions

I looked for field tables before recovering the missing positions and thicknesses from the map. On 27 December 2026 the search covered the English and Spanish aliases above, French stratigraphic terms for D1, the INGEMMET and IGP catalogues, ALICIA, Crossref, DataCite and OpenAIRE. OpenAlex access was limited. Follow-up searches included *caídas volcán Misti Chachani Charcani*, *tefra Sacarosa Yura Aeropuerto*, *Sacarosa Misti Moquegua Camaná Mollendo*, *Misti Sacarosa testigos perforaciones* and place names on the outcrop maps.

- The [USGS release](https://doi.org/10.5066/P9R5WD9B) describes dates, whole-rock geochemistry and pumice density in its metadata. I could not establish a station thickness table there. Online Resources 1 and 3 at Springer were unavailable through the endpoints tried. The [UNSA thesis](https://repositorio.unsa.edu.pe/handle/UNSA/8587) is indexed as 2019 (ALICIA UNSA_da2bc02e60f217040c3ecc076eddbfe2). The handle and three bitstream requests returned HTTP 503. The underlying field roster remains an open lead.
- [Cuno et al. (2018)](https://hdl.handle.net/20.500.12544/4257), pp. 882–884, give 32 outcrops and 59 samples. I resolved 28 blue clusters in Fig. 1 at 912 × 645. [Overlay](overlay.csv) records their centres and nearest offsets. Use the printed grid as UTM 18S with E = 860000 + (x − 99) × 10000/186.1 and N = 8200000 − (y − 158) × 10000/186.2. In [82,400) × [178,410) take eight-connected groups of at least seven blue pixels (B−R > 64, B−G > 32, R < 140) and check against the visual map. For example P01 at (349.8,197.7) gives E 873477, N 8197868, or 71.50637° W, 16.27124° S, 16 m from H24. Twenty-six centroids fall within 109 m of later picks. P15 (71.52626° W, 16.31088° S) and P28 (71.63462° W, 16.36558° S) have occurrence evidence only. No key assigns thicknesses to those clusters. Fig. 2a gives the earlier 83 cm section discussed above. The 34 cm Yura column in 2b has no unique marker.
- [Preliminary sections](https://hdl.handle.net/20.500.12544/1627), Figs. 1–4, include 125, 83, 78 and 20 cm and discuss 68 cm and 18–20 cm at about 22 km. The [later summary](https://hdl.handle.net/20.500.12544/2606) includes 120 and 24 cm. The C60 Alto Cayma 60 cm example (pp. 42–43, Figs. 4.18–19) and 40 and 74 cm in the prose lack unique fixes. Distance and sector alone cannot disambiguate repeat sections. [Los Jazmines](https://hdl.handle.net/20.500.12544/1021) repeats a regional 40–75 cm range. Its 50 cm is Fibroso I. Other [regional](https://hdl.handle.net/20.500.12544/388), [historical](https://hdl.handle.net/20.500.12544/3945) and [hazard](https://hdl.handle.net/20.500.12544/5163) records yielded no additional geolocated D1 thickness distinct from Autopista or other falls.
- Receiving-area searches included *Laguna Salinas tefras Pleistoceno*, *Lago Titicaca cenizas volcánicas Misti*, *Sacarosa Arequipa cenizas turbera bofedales*, *Misti Sacarosa Aguada Blanca perforación*, *Misti tephra cores Peru margin*, *Peru marine ash layers ODP Leg 112* and lake, peat and borehole variants. I checked [Pouclet et al., ODP 112, ch. 28](https://doi.org/10.2973/odp.proc.sr.112.167.1990), including southern sites 679–682 and 688, and the four tables 773726–773729 under [PANGAEA.773730](https://doi.org/10.1594/PANGAEA.773730). No secure D1 tie emerged to justify assigning a hole or ash interval. A correlated distal bed with a measured thickness or primary station keys would warrant reopening the search. Erosion and burial east of Quebrada San Lázaro preclude inferring a zero from absence of exposure.

## Whole-section reconstruction

The [primary map](../../../eruptions/misti-sacarosa/README.md#primary-reconstruction) uses the [section model](../../../docs/methods/section-evidence.md) with 27 complete logs and 13 minima. It gives **0.4594 km³ bulk**, including 0.1853 km³ (40.3%) beyond the 45.3 cm anchor. The spatial blocks scored 18 of 27 measurements and 12 of 13 minima, with mean absolute log distances of 0.246 and 0.022. No outer-quarter prediction was scorable. The survey holdouts below cannot fill that gap.

## Source survey comparison

The [survey replay](../../../docs/methods/steered-single-field.md) uses all 40 section values, 8.63–22.45 km from the crater. [The survey fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c998c758d1f1bb2876f2b1452c56118117e54d53/eruptions/misti-sacarosa/README.md#source-survey-comparison) broadly follows southwest dispersal. At 32 cm it reaches 24.4 km toward 241° and encloses 39 stations. H01 sits beyond that line with 24 cm. At 64 cm the model misses 13 of 20 thick measurements. Smooth closed curves obscure considerable variation across adjacent outcrops. No proximal site anchors the 195 cm peak. About 89.6% of mapped bulk volume lies outside the station convex hull and 41.6% lies in the 308° bearing gap. These fractions overlap. All sites are inland. Local ravines can affect preservation.

The survey estimate of **0.4803 km³ bulk** combines 0.1968 inside the 38.1 cm anchor and 0.2835 (59.0%) beyond. Only five ranks pass the limited-perimeter screen. Native median and pointwise quartile integrals are 0.3777 and 0.208–0.947 km³. They give no joint volume interval. Fitted exponential segments give 0.3923 and Weibull gives 0.3609 km³. The 45.08 km³ power-law result is unstable. Harpel et al. discuss about 3 km³ bulk (1.1–1.3 km³ dense rock equivalent) after allowing for a distal ash segment. The surveyed sector cannot resolve that far-field contribution. The survey estimate is conditional on the thinning law and the retained sites.

### Survey reproduction and sensitivity

Run `python -m pytest -q tests/test_phases_schema.py -k misti` to replay the graticule, censoring, UTM fixes and component arithmetic. Run `python -m benchmarks.verify_sources --case misti-sacarosa` for the registered input checks. The [seven holdouts](../../../eruptions/misti-sacarosa/results/steered-phase-shapes/folds.csv) used fixed section splits, without tuning. Mean measured log losses across populated folds are 0.803 geographic, 0.952 quadrant and 0.598 outer band. Mean absolute log errors are 0.474, 0.532 and 0.203. Measured coverage is 100% at 95%, but only 48.6%, 62.9% and 77.8% at 50%. Geographic fold 2 predicts 42.6 cm for H37 (95% limits 5.45–332.66 cm) against 114 observed. The wide interval covers a substantial miss. Mean exceedance losses for minima are 0.340, 0.463 and 0.001 separately. The outer band has just one minimum. Nearby outcrops may be dependent.

[Fixed sensitivity runs](sensitivity.csv) use the accelerated fit and a 720-angle, 193-radius grid. Compare displayed thickness at the original 40 coordinates, maximum 8 and 32 cm reach, native integral and segmented estimate. `LargestFactor` is the largest ratio in either direction relative to the base map. A blank volume denotes a failed terminal screen. Flag twofold thickness changes or bulk shifts over 20%. The choices below and the omission groups were set before fitting.

| Change | Effect |
|---|---|
| Omit each section in turn | 0.457–0.537 km³. The largest estimate omits H01. |
| Move the vent 1 km in each cardinal direction, or move all H sites by 150 m on each axis NE or SW | 0.428–0.525 for the vent, 0.468–0.493 for the map shifts. |
| Use 101 for C16, 75 for H19 or 83 for H17 | 0.480, 0.471 and 0.481 respectively. |
| Exchange H26/27, H29/30 or both H30/31 and H33/34 | 0.480, 0.487 and 0.479 respectively. Dropping H27, H31 and H33 gives 0.455. |
| Omit the C columns, omit H26/27/30/31/37 near them, or omit central H17/19/20 | 0.493, 0.486 and 0.484 respectively. |
| Omit all minima or double their thresholds as a stress test | 0.493 and 0.417. No change reaches a twofold local thickness shift. |
| Omit southern H29–37, C06 and C16 | 0.969 with short brackets, just over twice the base volume. Maximum 8 cm reach increases from 44.9 to 61.8 km. |
| Omit western H01–05 | No supported segmented estimate. The native integral rises to 0.550. |

The western and southern survey boundaries dominate these comparisons. An original section register could settle the overlapping dots and San Luis total. Distal primary ash would do more to constrain the volume.
