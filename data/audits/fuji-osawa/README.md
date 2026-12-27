# Mount Fuji Ōsawa scoria fall

The working horizon is **Ōsawa (Os, A-9), approximately 1400 BCE**, with summit beds attributed to Syk. The [GSJ framework](https://doi.org/10.9795/bullgsj.71.517) and OFR 732 Table 1 row 48 supply the correlation and rounded age. The western and southwestern flank pattern is strongly supported. The source is buried or modified and the opposite side of the edifice is sparsely observed.

| Survey | Count |
|---|---:|
| Locality and evidence rows reviewed | 322 |
| Measurements | 117 |
| Lower limits | 2 |
| Upper limits | 2 |
| Two-sided interval | 1 |
| Distinct fitting positions | 122 |
| Geolocated archive queries | 43 |

[Reported observations](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/fuji-osawa-gsj-reported.csv) · [Fitting input](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/replay/fuji-osawa-gsj-fitting.csv) · [Locality ledger](localities.csv) · [Archive](archive-sites.json) · [Provenance](provenance.json)

The reported table preserves one-sided limits and both interval endpoints. Following the [minimum-fitting convention](../../../docs/methods/reported-minimum-fitting.md), lower limits enter the fit at the preserved minimum. Upper limits remain upper-censored. The ledger keeps excluded evidence and the original site identifiers. Empty cells indicate no quantified constraint. A separate archive query permits a model comparison without adding another observation.

## Correlation and field evidence

The [source inventory](../../sources/fuji-holocene/README.md) and [earlier surveys](../../sources/fuji-holocene/history/README.md) document station indexing, alias searches, earlier logs, chemical checks and map registration. The register includes all 233 localities of GSJ OFR 702. Accepted IDs comprise 89 in that register, three additional summit profiles, a scaled trench section, 27 measurements from Miyaji’s map and two measurements from later GSJ maps.

**Age.** FJM103, Beta-136402, charcoal in the deposit, gives 3110 ± 50 radiocarbon years BP after correction. Yamamoto et al. (2005) report 1485–1270 BCE for the calibrated interval. OFR 606 uses the identifier FJM324, which belongs to another dated sample. The [chronology register](../../sources/fuji-holocene/history/chronology.csv) records both. Loc. 6 at Anmoyama has a measured 61 cm. The charcoal coordinates near Tenmoyama differ by about 224 m. We preserve the [sampling site](comparison-sites.csv) as a related occurrence and test moving the reading there or omitting Loc. 6.

**Proximal evidence.** Five observations fall within 2 km of the modern C036 centre. The measured and minimally preserved thicknesses include proximal welded and agglutinated ejecta. They need not behave like distal loose fallout. Source migration, ballistic trajectories, steep bedding and welding may all affect the central thickness pattern. The quantity reconstructed is bulk thickness as preserved under the specified unit attribution.

| Profile | Reading and decision |
|---|---|
| FJ626-10, Shakanowariishi | Six Syk beds including welded agglutinate, 1464 cm. Test omission of this largest observation individually. |
| FJ626-11, Yoshida Sengen Shrine | 300 + 400 + 40 cm preserved. An inclined upper unconformity makes 740 cm a minimum. |
| FJ626-18, Kusushidake | The separate beds are `>500`, 350 and `>150` cm. Their sum gives a minimum of 1000 cm. |
| FJ702-059, Shirokusa-nagare head | OFR 626 p. 8 lists five beds totalling 740 cm below the 260 cm unit reassigned to S-17. |
| FJ702-091, Fujiyoshida Station 8 | 220 + 150 + 120 cm. The slump annotation belongs to the overlying Msd unit, separated from this bed by 180 cm of Gnm. |

The 400 cm Sc-Syk attribution at Ginmeisui was revised to S-17. The [unmatched 400 on Figure 16](../../sources/fuji-holocene/plate-review/YA20/YA20-O028.png) could also refer to other summit horizons with this thickness. It supplies no additional Ōsawa reading. The [chemistry records](chemistry.csv) support checking the published unit associations. Samples from one profile do not create independent thicknesses.

**Flank sections and limits.** At Shirotsuka the 70 cm section spans 0.67–1.37 m above the Kg marker. The OFR 702 longitude 138.79091° E puts the trench on the opposite side of Fuji. [Takada and Kobayashi (2007)](https://doi.org/10.9795/bullgsj.57.329) §3.1 and Figure 2 locate GS-FJ-1 at the southeastern summit of the approximately 1400 m cone. We use the rounded high point of GSJ C053, 138.6877° E, 35.3266° N, from the [GSI terrain subset](../../sources/fuji-holocene/shirotsuka-dem.csv). The retained summit proxy has a separate omission comparison. The [A03 reading card](../../sources/fuji-holocene/section-review/A03.png) gives the independent 5–10 cm trench interval at Tenshokyosha east. [Readings](section-readings.csv) and [controls](section-controls.csv) give the source pixels and scales.

The Os label in [Ishizuka et al. (2007)](https://doi.org/10.9795/bullgsj.57.357) §§7.5 and 8.2 explicitly states `層厚2cm以下` at Usuyama and Higashiken (194 and 200). Kg is identified immediately below. We treat these as two local ceilings of 2 cm conditional on retention and comparable packing. Compaction or loss could make them too restrictive for initial deposition. We test 4 cm at both sites under at least half retention and remove both in a separate trial. A blank row or a lone zero gives no comparable ceiling.

## Recovering the map observations

* Miyaji (1988) Fig. 5 has [67 candidate marks](historical-marks.csv). The [62 mapped readings](historical-positions.csv) were compared with the [original sections](historical-sections.csv) and [nearby GSJ stations](localities.csv). The principal screen retains 27. The isolated 3 cm at MY88-O060 lies 12.96 km from C036 and has a separate omission trial. The map and the numbered index have distinct scales and control residuals.
* [Yamamoto (2014) Fig. 21](../../sources/fuji-holocene/plate-review/YA14/README.md) shows 57 dots. [Takada et al. (2016) Fig. 10](../../sources/fuji-holocene/plate-review/TA16/README.md) reprints them. [Yamamoto et al. (2020) Fig. 16](../../sources/fuji-holocene/plate-review/YA20/README.md) shows 88. The [registration report](map-registration.csv) gives 38 and 33 controls on the two distinct maps, with median held-out errors of 73 and 50 m and maxima of 210 and 267 m. The 2 km bars reproduce 2031 and 1960 m. On the earlier map the graticule check gives 54 m for Tokyo and 406 m for modern coordinates. These are alignment tests on schematic printed maps.
* The [paired mark ledger](map-checks.csv) records control membership and remaining uncertainties. The unnumbered [72](../../sources/fuji-holocene/plate-review/YA20/YA20-O038.png) and [16](../../sources/fuji-holocene/plate-review/YA20/YA20-O082.png) occur on both maps. Their positions agree within 26 m across editions. The 72 is about 700 m northeast and 64 m above the historical 65 at MY88-O038. They lie near different roads. The 16 and adjacent 18 are separate dots on both maps. The proximity of the marks requires omission tests, particularly because the apparent precision of the cross-edition match exceeds the geographical precision of either plate.
* Two older 60 cm marks disappear or move in the redraw. The [9 cm](../../sources/fuji-holocene/plate-review/YA20/YA20-O019.png) reading near Loc. 69 coincides with an S-22 measurement. The 0 near the Fuji interchange lacks a detection threshold. We keep these open and compare the older 60s and possible 9 separately. Swapped or changed labels at numbered sites are tested together by edition.

## Evidence for volume and extent

[Coverage](coverage.csv) and [directional support](sector-support.csv) show 57 quantified sites southwest, 27 west, 23 northwest, 10 south, 3 north and 2 northeast. The two northeastern sites are within 1 km of C036. The east and southeast sectors contain **no quantified station**. There is no empirical zero across that gap. Downwind observations extend to about 20.94 km southwest. A complete map or Earth integral depends on interpolation across the mountain and continuation outside the measured footprint.

[Tajima et al. (2022)](https://doi.org/10.18940/vsj.2022.0_173), P2-34, report multiple peaks in southwestern subunit thickness and frequent erosion at the top of Os-S5. They question a single dispersal axis and discuss multiple sources as a possibility. Their Figure 1 photograph and the 2–3 cm internal bands in Os-S4 provide no independent whole-unit reading. The open question is whether the peaks track source or wind changes, variable preservation, or a combination. Resolving it needs their geolocated subunit logs and evidence of surface completeness.

The [source checks](source-checks.json) include the published Legros minimum-volume calculations at four levels. The largest is 0.2104 km³ from the 64 cm area. This comparison uses a prior contour interpretation and an assumed thinning law. It does not constrain the field fit.

The [28 planned alternatives](sensitivity-plan.json) isolate the source, summit, interpretation of the ceilings, field contacts, nearby exposures, dated-site position, duplicate criteria, datum and map revisions. The western-source test moves the origin halfway toward the easting of the western headwall. It is a geometric sensitivity to the uncertain origin. The most useful additional evidence would be independent thicknesses east of the summit, documentation of the buried source and the original field logs for the unnumbered western marks.
