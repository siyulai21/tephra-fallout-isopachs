# Askja layer D at the northeast rim

[All decisions](../localities.csv) · [Originals and picks](../../../sources/askja-1875/sections.json) · [Controls and residuals](controls.csv) · [Numbered close-ups](rim-readings.png) · [Image checks](checksums.json) · [Refits](../wrapped-sensitivity.csv)

On 13 December 2026 we revisited the 29 March 1875 D horizon using the [Carey et al. full text](https://www.academia.edu/2759298/Tephra_dispersal_and_eruption_dynamics_of_wet_and_dry_phases_of_the_1875_eruption_of_Askja_Volcano_Iceland), dissertations, sample registers, maps and logs. We searched for the original station tables and coordinates before reading figures. We found two usable complete sections. D includes local D2 and D4 where present, consistent with the bulk D unit mapped by Sparks. The outcrops can include locally welded or fountain-fed material. The fitted values describe the preserved bulk unit.

## ASK-X1 · 179–200 cm from a scaled section

[Carey, Houghton and Thordarson (2010), Fig. 2](https://link.springer.com/article/10.1007/s00445-009-0317-3/figures/2) identifies the right log as X1. [Original](../../../sources/askja-1875/Carey-2010-F2.png) · [Contacts and metre bar](Carey-log.png) · [Location in Carey (2008), Fig. 6, p. 177](https://www.soest.hawaii.edu/earthsciences/wp-content/uploads/2025/09/Carey_RJ_2008_Dissertation.pdf#page=191) · [Source map](../../../sources/askja-1875/Carey-2008-p177.jpg) · [Marked peninsula](Carey-map.png)

* With the upper left as origin, y increases down the 708 × 468 plate. In the right log near x = 513 the D5 top, four internal boundaries and D1 base fall at y = 23, 40, 58.5, 91, 118 and 144.5. Exclude underlying UC2 and overlying E–F. The 1 m bar runs from 78.5 to 144. The ratio gives 185.5 cm. A second reading of the same plate from 22.5 to 145 gives 187 cm.
* The rough top and line widths admit top y = 18–24, base 144–146 and bar length 64–67 px. Rounding the outer combinations down and up gives floor(100 × (144 − 24) / 67) = 179 and ceil(100 × (146 − 18) / 64) = 200 cm. Fit one interval. The endpoints describe the reading uncertainty only.
* Extract the embedded JPEG on PDF page 191 (object 788), then crop from (630, 560) to (1985, 1720). The X1 arrow points at (782, 410), reread (783, 410). Fit the ten shoreline ties to Öskjuvatn in ISN93 (EPSG 3057). In metres, east + i north ≈ 602480.568 + 509062.301i + (5.76539444 + 0.26096609i)(x − iy). This gives 607096.10 E, 506902.56 N or **65.044631° N, 16.725358° W**. The fitted RMS is 49.7 m and maximum 103.9 m. Four unused shore ties differ by 24.7–310.5 m and Víti by 65.4 m. The alternative uses the 2 km bar and Víti anchor.

## ASK-0761 · 290 cm reported at 07-61

[Meara (2011), pp. 91–94, Figs. 5.15–16 and Table 7.7](https://era.ed.ac.uk/server/api/core/bitstreams/64485065-d8e6-4513-ab03-f577542b431d/content#page=115) gives 2.9 m for D1–5 with a straight contact on C2. The 5.5 m section includes 1.6 m of C2 and 1 m of C1. The [log](../../../sources/askja-1875/Meara-F5-15.jpg) and photographs describe one succession. Photos credited to Carey do not add stations.

The printed 64°02.571′ N, 19°18.305′ E in Table 4.1 and the description conflict with the named locality even if longitude is reversed. Use the D symbol on [Fig. 4.3](../../../sources/askja-1875/Meara-F4-3.jpg), p. 62 (PDF page 85, object 209). The [three marked squares](Meara-map.png) give D at (237.5, 573.5), reread (238, 573), C at (241, 578.5) and B at (217.5, 596.5). Retain the latter two only as identity checks.

Align Víti at (231, 567) and the Öskjuvatn bounding-box centre at (220, 583.5) to the [IS 50V geometries](../../../sources/askja-1875/viti-lakes.geojson). The similarity transformation has approximate intercept 575657.570 + 558445.435i and slope 96.9511 + 15.8841i in the same convention. The D square gives 607792.99 E, 506616.44 N or **65.041841° N, 16.710790° W**. Two ties give no independent residual. The symbol alone spans roughly 0.7 km. The alternate position uses north up and the lake width anchored at Víti. These are locality estimates. The decimal places allow replay.

## Possible repeats and unresolved records

X1 plots only about **56 m from ASK-D-011** (426 cm), inside the registration uncertainty. Site 07-61 lies about 282 m from ASK-D-016 and 753 m from X1. These are later logs with different thicknesses, no common station code and no established repeat visit. Retain each once. Independence of the exposures is uncertain. [Sensitivity runs](../wrapped-sensitivity.csv) drop each new section, both together, or both nearby Sparks readings, and change the two map registrations together. Removing both additions restores the preceding input hash. The model still smooths over the local contrast between the two logs.

The [additional evidence register](../../../sources/askja-1875/other-records.csv) records what remains unresolved.

* Carey surveyed 488 localities across units. No station-by-unit file was recovered. The ten downwind and four radial sections in Carey (2008), pp. 168–178, Figs. 4–7, have different subunit offsets. Summing across unmatched points would create a section. The distal 2 cm account has no unique position. Scandinavian reports pool 0.3–3 mm of fresh C and D. The inferred split and compaction cannot establish site-specific compacted D.
* [Janebo (2016), §5.2 and Fig. 5.1](https://www.soest.hawaii.edu/earthsciences/wp-content/uploads/2025/09/Janebo_MH_2016_Dissertation.pdf) covers 73 sample locations. We found no matched thickness table in the chapter or appendices. Nearby contour labels cannot supply the missing readings.
* [Shoemaker et al., Table 1, Fig. 4 and §§4.1.1–3](https://ntrs.nasa.gov/api/citations/20240009232/downloads/HollibaughMappingSTI.pdf) and the [USGS radar records](https://doi.org/10.5066/P9QATARQ) constrain cover over ice. T5, T2, B7 and the channel banks preserve mixed or incomplete material. The cover can include the 1961 eruption, ice and redistributed pumice. Neither reflector depth nor trench depth bounds original D.

The [builder](../../../../benchmarks/askja_sections.py) replays the controls, thickness arithmetic, selections and illustrations. Repeat readings are self-checks. The [previous 134-site release](https://github.com/siyulai21/tephra-fallout-isopachs/tree/7b455d243ae9319840431f0144d34ecb47a03f4d/eruptions/askja-1875) retains the preceding maps and the [original input identities](https://github.com/siyulai21/tephra-fallout-isopachs/blob/7b455d243ae9319840431f0144d34ecb47a03f4d/data/audits/askja-1875/provenance.json).
