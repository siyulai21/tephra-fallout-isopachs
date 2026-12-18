# What can be recovered from the Taal publications?

[Decision and figure](README.md) · [Numerical checks](CHECKS.md) · [Initial scope](PLAN.md)

## Sources and use

Reviewed 18 December 2026 UTC. Page numbers count from the start of the PDF. Paragraph IDs refer to the archived XML. All times are Philippine time (UTC+8).

- **A** · M. I. R. Balangue-Tarriela et al. (2022), [Analysis of the 2020 Taal Volcano tephra fall deposits from crowdsourced information and field data](https://doi.org/10.1007/s00445-022-01534-y), *Bulletin of Volcanology* 84, 35. [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8889389/). The [input](levels.csv) transposes the seven isopach pairs from Table 3 (p. 11), dropping colours and the separate maximum grain sizes. Table 1 (p. 5) confirms levels, break, limits and errors. SHA-256 of the extract is `d313ebdcf0b302aa6b57d90025137f9dfd7d51620dbc6ceebf78491fe7559052`.
- **B** · A. M. F. Lagmay et al. (2021), [Hazardous base surges of Taal’s 2020 eruption](https://doi.org/10.1038/s41598-021-94866-2), *Scientific Reports* 11, 15703. [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8333357/). A cites B (CR30). There are shared researchers and overlapping eruption imagery. Treat repeated estimates as one line of evidence.
- © The respective authors, [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/), subject to individual credits. Our transcriptions, pixel positions, unit conversions, calculations, diagram and interpretations are adaptations or new work. No endorsement is implied. No basemap, original illustration, identifiable submission, photograph, social post or software is redistributed. The [code](../../benchmarks/taal_geometry.py) measures publication graphics only. No site values or positions come from the drawn contours.

## Which deposit was recorded?

A pp. 3–5, 9–11, Figs. 1–4, Table 2, Par9–13, 22, 24, 33–41, 54. The intended main event spans 12 January 13:00 to 13 January 04:28 in Par38. Fig. 4 gives about 04:00. Fig. 2's intense seismic interval around 17:00–03:00 is shorter. A mentions southwest transport, a swing north-northeast and later southwest dispersal. The reporting map opened the morning of 13 January. A retained 167 thicknesses from 247 reports after photo checks. Many were estimates. Fieldwork looked for preserved surfaces but was delayed one to two weeks, allowing removal, remobilization and later accumulation.

A Table 2 records further ashfall including Talisay in the 14 January 08:00 entry. See the [PHIVOLCS 13 January update](https://www.phivolcs.dost.gov.ph/eruption-update-for-taal-volcano-13-january-2020-03-20-am/) and the [Smithsonian chronology](https://volcano.si.edu/showreport.cfm?wvar=GVP.WVAR20200108-273070) for the changing activity. A report time alone cannot date a bed. No crosswalk from submissions and field visits to a deduplicated survey was recovered.

| A, Fig. 3 | Published thickness | Working interpretation |
|---|---:|---|
| a, b · Quezon City | <1 and 1 mm | Preserve censoring and uncertain site identity. The broad ≤1 mm summary adds no reading. |
| c · Lipa City | 2.5 mm | Ledge and ruler. The printed precision exceeds what we can check visually. |
| d · Westgrove Heights, Silang | 5 mm | Ruler on a covered surface. The 1–4 cm regional description in Par37 cannot replace it. |
| e · Talisay | 40 mm | Strongest named stratified section, reported at 9 km. One thickness with four layers. |
| f · Agoncillo | 110 mm | Scaled exposure. Par34 refers to e and f for a regional 10–30 mm class, inconsistent with both captions. Keep the more specific readings. |
| g · north shore of Taal Volcano Island | 400–500 mm | Estimate from the near burial of a boat. A credits the later video frame to a 13 January GO Batangas post. Hull geometry, water level, substrate, timing and material remain uncertain. |

Par37 distinguishes a light grey base, dark grey ash with lapilli, the thickest brown ash, and a light grey top at Talisay. The basal layer is reportedly absent at Tagaytay. The record leaves individual depths, phase correlations, positions and dated contacts unresolved. Do not divide 40 mm into four arbitrary contributions or code the missing base as zero. The captions preserve useful measurements for future matching. Resolving the published stations and overlap matters more than inferring a location from a town centre. Fig. 1's pin classes also have an apparent gap between 0.03 and 0.30 mm. We did not classify individual pins.

**Three incompatible labels.** The innermost contour around the island is 45 cm in Tables 1 and 3, 40 cm in Fig. 4a, and 40 **mm** in Par41 (p. 10). Literal 4 cm cannot surround a smaller area than 10 cm in a nested sequence. The boat estimate supports the centimetre scale. Its midpoint coincides with the table, without documenting how the level was chosen. The published 40 mm section at Talisay is a separate record. The claim of no island crowd reports (Par35) can coexist with a separate video proxy.

**Rim and surge.** A p. 4, Par22 reports roughly 1 m of fall near the rim where the authors identified no surge, alongside an 11 cm maximum clast. Retain the observation with unresolved location, contacts and timing. The authors used it to assess the Weibull fit. B Par8, 10–11, 15–17, 23, 30–32, 39 and Figs. 2–5 describe terrain differences and southeast exposures visited 30 January and 13 February **2021**. Subtle cross-bedding near the rim could escape surface inspection. Local planar beds may include fallout. Coastal surge thickness averaging 0.9 m does not corroborate the rim value. No evidence puts these measurements on the same exposure or the northern boat. Different sectors and genuine superposition remain plausible.

B reports 19 ± 3 million m³ **bulk** surge on the island, separately from 10 ± 1.6 million m³ dense rock equivalent. A pp. 14–15, Par56–57, 70 uses the upper fallout estimate plus 0.019 km³. Even its Fig. 6 central Weibull value plus that term gives 0.10942 km³ if fully additive. The record does not establish how much overlapping material either estimate contains. We cannot add or subtract a known independent layer.

## What would resolve it?

Searches by title, DOI, Taal / Taal Volcano Island, Talisay, Agoncillo, #iTalaAngTaalAsh, *kapal ng abo*, *sukat*, UP / NIGS / NOAH, PHIVOLCS, GIS, KML, shapefile, Zenodo, Figshare and Mendeley found no verified native polygons, fitting input or linked field register in the material examined. A lists a MOV supplement. [UP terrain data](https://pcieerd.dost.gov.ph/news/up-opens-up-map-data-for-taal-eruption-affected-areas/), [Copernicus EMSR418](https://mapping.emergency.copernicus.eu/activations/EMSR418) and [Manila Observatory imagery](https://mapsanddata.observatory.ph/wp-content/uploads/2020/12/TAAL_Eruption_20200305.pdf#page=15) are leads for terrain, response or surface cover. None of the descriptions checked identified A's thickness archive. This is a bounded search. Private submissions and identifiable pin data were outside scope.

Reopen first with the seven original GIS features, coordinate system, any clipping or water mask, **enclosed area versus band area** field definitions and actual fitting file. Check the outer polygon first. For a site reconstruction seek an authorized anonymized station key, surfaces, dates, repeat readings, and proximal logs separating fall, surge and later material. A dated Talisay section and Tagaytay comparison could test the missing basal layer. Neither a contour nor an unreported area establishes a station or an absence.
