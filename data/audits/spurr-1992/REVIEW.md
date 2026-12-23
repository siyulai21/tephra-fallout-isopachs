# Interpreting the 1992 Crater Peak fallout

[Survey overview](README.md) · [Original tables](../../sources/spurr-1992/) · [Map checks](plates/) · [Additional evidence](SEARCH.md) · [Validation support](SPLIT-DESIGN.md)

## Target and evidence

Reconstruct the total primary airborne fallout separately for 27 June, 18 August and 16–17 September 1992, local dates in Alaska. At each site the target spans the eruption's complete fallout sequence. Retain the total where a near-source deposit grades from an early fine horizon into layers A and B, or where individual layers cannot be separated. Avoid adding layer measurements to their own total. Other episodes, flow deposits, mixed annual layers and clasts described only by size are outside the target. Near the vent, mixed emplacement and overlap with earlier ash remain possible.

McGimsey, Neal and Riley (2001), [USGS OFR 01-370, pp. 2–3](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive), distinguish field depth from dry loading. They collected over measured areas on snow or hard surfaces and dried samples before weighing. Snow can exaggerate apparent bed thickness. Wetting can compact ash, and wind and water can redistribute it. The authors observed public reports overstating thickness by as much as threefold. That experience warrants scrutiny of individual records. It supplies no universal conversion. Neal and colleagues (1995), [USGS Bulletin 2139](https://doi.org/10.3133/b2139), chapter 7, p. 68, report little significant reworking at most sites during the early surveys, despite some wetting and compaction. Retain specific surface warnings and collection dates in the localities files.

| Event | Sample or observation lines | With mass and area | Distinct weighed stations | With numeric depth or limit | Distinct stations with depth or limit | Accepted numbered stations |
|---|---:|---:|---:|---:|---:|---:|
| June | 12 | 10 | 8 | 12 | 10 | 10 |
| August | 68 | 57 | 40 | 37 | 27 | 24 |
| September | 76 | 72 | 52 | 46 | 34 | 32 |

Numbers count the [original sample lines](../../sources/spurr-1992/samples.csv) and numbered sites separately. A station can have a known depth and no weighed sample or vice versa. This distinction helps explain the various sample totals quoted in the text. Two June place reports are additional to these tabulated records. The site ledgers preserve all 27 omitted stations from August and all 24 from September.

## Rules applied before modeling

1. Group observations by eruption and numbered site, including continuation lines. Preserve the [original field and sample identifiers](sample-checks.csv). A numbered location can have multiple measurements of one fall on different surfaces. Count one depth constraint there. Keep the range of credible local readings. The widest observed span may include unsupported intermediate values where replicates do not overlap.
2. Interpret reported positive depths in millimetres and divide by ten for centimetres. Preserve reported inequalities and both range endpoints. The numerical model's point type includes rounded values. The interval type represents a constraint on the local bed, with no claim that the endpoints are confidence limits. Keep absence, trace, light dusting, zero and unmeasured records in the archive when there is no numerical local threshold.
3. Use only a paired loading on the same line for a consistency check. Dry mass in grams divided by area in square metres gives g/m². Dividing this loading by the depth in mm gives an **apparent bulk density in kg/m³**. For a range, use the upper depth for the smaller density. A strict thickness ceiling gives only a strict lower bound on density. Disagreement may reflect rounding, incompletely sampled surfaces, laboratory transfer or the use of distinct patches. The check cannot establish which quantity to change.
4. Withhold numeric records when the field description indicates unquantified redistribution or severe diffusion, or when every thickness allowed by the reading requires a bulk density above the report's 2,600 kg/m³ dense-rock reference. That reference is a diagnostic against an implausibly dense loose deposit. It is neither a measured local grain density nor a universal physical bound. Evaluate the raw readings in separate challenges. Do not convert mass-only records into bed thickness.
5. Prefer the [table coordinates](station-positions.csv) unless independent evidence supports reassigning a specific row. Retain disputed plate positions separately. The [map review](plates/) covers the datum, survey scale, origin and local terrain checks. A shared location across episodes remains eligible once per episode. Repetition of an event account in a later paper cannot create a second exposure.

The [sample check](sample-checks.csv) records the apparent density endpoints, mass arithmetic and the final station decision on every source line. A line can describe an unmeasured surface at a site where another line supplies the accepted thickness. `disposition` describes the individual line and `station_decision` describes the site. `accepted_id` points to that site. A loading reported only in the table's summary column for a single sample is used for that sample. For repeated determinations use the individual loading. Marked exclusions from a **loading mean** need separate assessment for depth.

## June

[Tables 1 and 2](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Plate 8](../../sources/spurr-1992/usgs-ofr-01-370-fig8.pdf) · [Sites](june/localities.csv) · [Alternatives](june/sensitivity.csv)

Miller and Beget measured the first eight stations on snow on 3 July 1992. The two closest stations lack measured-area samples. McGimsey and Neal revisited the June layer in old snow on 22 September 1993 at stations 9 and 10. The year of collection does not define the eruption.

**Stations 2 and 3.** Table 1 station 2 is field J3, 80 mm, with no mass. Station 3 is field J2, 35–40 mm, with 27,720 g/m². The caption of Figure 8 says the map numbers increase with distance. [The near-source map](plates/fig8-1.png) puts 2 southwest of and closer to Crater Peak than 3. The [account on p. 3](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) places all six measured-area stations between 17 and 64 km. A literal numerical join would place the first of these at 12.736 km. Reversing the two *coordinate rows* in Table 2 gives 12.736 km for station 2 and 17.575–63.723 km for stations 3–8.

Holding both disputed symbols out of the map calibration, their [residuals](plate-registration.csv) fall from 6.243 and 6.012 km to 0.191 and 0.453 km. This supports the reversal on the basis of survey design and position alone. Retain the printed measurements and the 6.413 km alternative displacement. Stations 5 and 6, at 37.94 and 38.49 km, agree with their own symbols to about 270 m and remain in printed order despite nonmonotonic depths.

**Stations 9 and 10.** The 1.9 m and 85 cm values in the notes describe burial in snow. The two paired samples at each site report ash spans of 5–7 and 3–4 mm respectively. Neal and colleagues explicitly attribute the excess thickness of the two late sites to percolation through recrystallized snow in [Bulletin 2139, figure 2, p. 68](../../sources/spurr-1992/usgs-b2139-p068-fig2.png). Treat the largest reported span at each as a conservative ceiling of 0.7 or 0.4 cm, conditional on the original bed fitting inside that span. The authors did not report inequalities. Material loss or compaction could violate this assumption. Test both literal ranges and omission.

**Named places.** The [Smithsonian account of 27 June](https://doi.org/10.5479/si.GVP.BGVN199205-313040) gives about 0.3 cm of sand-sized ash at Finger Lake, roughly 100 km north of the volcano. Of the [four identically named Alaska lakes](place-checks.csv), GNIS 1402052 is the only one consistent with that direction. It is 80.4 km away at 6.3°, 20.8 km from station 8. A different lake at 100.8 km is southeast. Use the rounded report with the northern lake's reference point. The actual exposure and observer are unknown.

[Eichelberger and colleagues, p. 11](../../sources/spurr-1992/usgs-b2139-p011-manley.png), give about 1–2 mm jointly at Denali National Park and Manley Hot Springs, around 260 and 420 km north. Manley is a named community 424.1 km from the vent. [Neal and colleagues, p. 67](../../sources/spurr-1992/usgs-b2139-p067-manley.png), identify the town's report. [Swanson and colleagues, p. 133](../../sources/spurr-1992/usgs-b2139-p133-manley.png), document ash sample SS-2. The sample confirms occurrence without supplying an independent thickness or proving the same exposure. Use the full 0.1–0.2 cm envelope for Manley. The statement does not assign endpoints to places. Preserve a ceiling-only interpretation and separate omissions for both named places.

Denali National Park is geographically extensive. Kantishna (260.3 km) and Wonder Lake (256.2 km) both fit the description. Observing the cloud over Kantishna does not locate a thickness reading. The town of Denali Park lies 324 km away. Keep the park report outside the principal data. Two alternatives use one plausible placement each. Tanana's trace lacks a numerical limit.

**Near-source scope.** Station 1, at 0.66 km north of the mapped vent, gives 60 cm. The crater terrace and mapped southern snowflows described in Bulletin 2139, chapters 8 and 10, do not justify assigning their thicknesses to it. Preserve this influential station and test its omission. The earlier 1992 written communication plotted in [Figure 9](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) predates collection of stations 9 and 10. Its seven distance points differ markedly from the table. The graph gives neither individual coordinates nor an unambiguous crosswalk and therefore contributes no extra field rows.

## August

[Tables 3 and 4](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Plate 11](../../sources/spurr-1992/usgs-ofr-01-370-fig11.pdf) · [Sites](august/localities.csv) · [Alternatives](august/sensitivity.csv)

Most field samples date from 21 August to 9 September, before the September eruption. Other records came from local observers. The nearest accepted site, A2, is 3.93 km from the vent and reports an uneven 100–200 mm. A1 records a loading but no thickness. At A3 the implied 1,948 kg/m³ and the discordant ridge elevation warrant scrutiny. Preserve the depth and test omission of the two ridge sites A3 and A4. Modern elevations and all alternative placements are in [the terrain audit](plates/#checks-against-terrain-and-other-records).

| Site | Observation | Decision |
|---|---|---|
| A8 | 10 mm diffused through granular snow with 384 g/m² | Withhold. The 38.4 kg/m³ apparent density and the note indicate a mixed snow horizon with uncertain ash depth. |
| A13 | 2–4, 4–5 and 6–8 mm | Keep one 2–8 mm envelope. The authors omit the first loading from the average. Test retaining only the latter two rock samples as 4–8 mm. |
| A22 | 1.5–2 mm with 5,600 and 5,456 g/m² | Withhold. Even the upper endpoint implies 2,800 and 2,728 kg/m³. The two replicate mass calculations agree reasonably with each other. Rounding or mismatched support remains possible. |
| A27 | 3 mm on a cabin porch | Withhold. The field team questioned reworking. Its likely direction is unknown. |
| A30 | Gift shop, school and car hood at Hope | Keep the 1 mm car-hood depth alone. The first two have no depth and the school sample is questioned. Pairing 1 mm with the station mean would misidentify the surface. |
| A34 | Two picnic-table samples at Crow Creek Mine | Keep one 1.5 mm reading. The authors' mass selection does not change the depth. |
| A47 | Picnic table and office rain gauge in Anchorage | Keep one 2–3 mm interval from field 49. The rain gauge supplied mass only. Test the map position and omission. |

A20 is an explicit <1 mm. A18 and A39 are negative observations without a threshold. A38 carries a trace alongside a zero loading. None of the latter three defines a zero-thickness boundary. At A48 the two printed pairs of 0.02 g and 0.07611 m² imply about 0.263 g/m² each, compared with 0.263 and 0.920 in the loading column. Preserve the discrepancy. Neither sample has a depth. The [source search](SEARCH.md) covers named town and school reports.

## September

[Tables 5 and 6](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) · [Plate 16](../../sources/spurr-1992/usgs-ofr-01-370-fig16.pdf) · [Sites](september/localities.csv) · [Alternatives](september/sensitivity.csv)

Most samples date from 17 September to 5 October 1992. S1 reports 100–200 mm between glaciers at 3.34 km from the vent. Miller and colleagues in Bulletin 2139 chapter 8, pp. 81–83, describe August and September pyroclastic flows mainly on the south and east flanks, with some lobes extending up to 3.2 km **from the crater rim**. A radial distance from the mapped cross cannot separate emplacement processes. S1 lies northeast and the authors report it in the fallout table. Keep its interval and test omission.

- S2 at CRP has diffuse ash in snow with no depth. At S4 the four to six inches describe snow containing scattered clasts. Neither can supply a coherent ash bed. S3 and S5 have explicit local ranges at [disputed positions](plates/#checks-against-terrain-and-other-records). Retain Table 6 and preserve alternatives.
- At S6, 0.5 mm in snow and 2,405 g/m² imply 4,810 kg/m³. At S49, 0.5 mm on metal and 1,605 g/m² imply 3,210 kg/m³. A second S49 sample collected on paper gives 1,461 g/m² without a thickness. The mass agreement strengthens the discrepancy. Neither pair justifies moving a decimal point or choosing a new censoring threshold. Withhold both and preserve literal challenges.
- At S7 the excluded incomplete collection agrees in depth with its partner. At S43 all three readings are 3 mm despite exclusion of the bridge-curb mass. At S42, truck and old snow samples report 3–4 mm despite loadings of 3,695 and 5,625 g/m². Each site contributes a single constraint. S25 was frozen at the snowpack base. Retain its measured depth with compaction unresolved.
- At S51 the two ranges are both 1–3 mm. The preferred loading of 5,647 g/m² needs at least 1,882 kg/m³ even at 3 mm. Some allowed depths are implausible. This motivates a separate omission test without narrowing the reported interval. A second test uses the crowded map symbol.
- S11, S26 and S45 report <1 mm. S34 and S54 report <0.5 mm. S54 was observed without collection and its table and plate positions differ by 14.23 km. Challenge both the location and inclusion. S55 has no observed ash and S56 only a light dusting. These last two have no quantitative detection threshold.

## What the published volumes measure

The [OFR, pp. 3–5](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive), and [Table 7](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) give the following estimates. The authors describe their volume objective as minimum estimates. Table 7 provides rounded values without uncertainty intervals. The distinction between the three columns matters.

| Episode | Mass, 10⁹ kg | Bulk volume, km³ | Dense-rock equivalent, km³ | Initial estimate |
|---|---:|---:|---:|---|
| June | 31 | 0.044 | 0.012 | Thickness versus isopach area |
| August | 36 | 0.052 | 0.014 | Loading versus isomass area |
| September | 39 | 0.056 | 0.015 | Loading versus isomass area |
| Combined | 106 | 0.152 | 0.041 | Sum of the episodes |

The June calculation starts with the earlier bulk volume, infers mass using 700 kg/m³ and uses 2,600 kg/m³ for dense rock. The August and September calculations use log loading against square root of isomass area. Their bulk estimates depend on converting mass at 700 kg/m³. The earlier Bulletin 2139, p. 68, uses general mass-based wording for all three. Prefer the explicit June footnote and narrative in the later publication. Published rounding is insufficient to recover exact inputs. These are fallout estimates, separate from flow volumes.

The dry bulk densities measured on selected samples in Bulletin 2139, chapter 7, pp. 69–71, were 1.07–1.32 g/cm³ for June, 0.96–1.09 and 1.13–1.34 for August layers A and B, and 1.09–1.16 and 1.24–1.32 for September A and B. Those values describe a few samples and specific layers. Individual clast densities are different again. Neither the 700 kg/m³ bulk conversion nor the layer values provide measured local densities at the mass-only stations.

For August the authors identify a secondary maximum in **loading** between about 132 and 305 km down-axis. Among stations in this radial band, 13 of 15 have mass data and only A30, A34 and A36 have usable numerical depths. The farthest accepted August depth is at 171.65 km. A43, with 2,620 g/m² at 241.47 km, has no numerical depth. For September, 21 of 22 stations at radii of 182–365 km have mass data and 15 have usable depths. At S42, the table mean of 4,660 g/m² at 279.25 km is close to the abstract's 4,659 g/m² at roughly 300 km. The reported down-axis bounds and the radial screen are approximate comparisons. Neither mass maximum uniquely determines a thickness maximum.

## Limits of the evidence

The most consequential risks are uncertain proximal overlap, lack of direct depth constraints on long distal tails, shared provenance within the survey and rounded place reports. In June the single Manley interval lies about 259 km from the nearest numbered site. In August the thickness record stops inside the region of secondary loading. In September the strongest paired evidence for secondary fallout still comes from heterogeneous surfaces. Every episode has little angular support outside its narrow survey track. The [alternative input tables](README.md#evidence-by-eruption) isolate individual decisions. They do not quantify the full uncertainty or justify selecting an interpretation by closeness to a published volume.
