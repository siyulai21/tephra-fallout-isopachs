# Distal evidence and what was actually collected

**Keep two Barbados mass loadings and their original positions in the archive.** Neither yields a measured bed depth. Their interpretation matters because the nearest principal measurements end within 15 km of the vent and these sites lie roughly 170–175 km away. Constantinescu et al. include both loadings in one U2 inversion. Their own experiment without them shifts the mean erupted mass from 3.1 to 2.4 × 10¹⁰ kg, with overlapping posterior distributions. That comparison is specific to their inversion and assumptions.

[Original table](../../sources/soufriere-st-vincent-2021/constantinescu-s1.csv) · [Inversion cross-check](../../sources/soufriere-st-vincent-2021/inversion-check.json) · [Position checks](barbados-coast.csv) · [U2 alternatives](PROTOCOL.md)

## Loading, sample mass and dates

| Source | Evidence | Implication |
| --- | --- | --- |
| [Constantinescu et al.](https://doi.org/10.1144/SP539-2023-38), [Table S1](https://doi.org/10.6084/m9.figshare.23507363.v1), 78** and 79** | U1 printed zero. U2 thickness dash and loads of 0.007 and 0.021 kg/m². The double asterisk identifies Barbados and the footnote explicitly says only loading was measured. | Keep these as **7 and 21 g/m²**. The inversion files match their loading and position. No collection day, start, stop, collector area or site density is specified in the table. |
| [Cole et al.](https://doi.org/10.1144/SP539-2022-292), tephra deposits and Table 6 | Timed samples on measured areas at two Barbados sites during 10–13 April. No reported ashfall on 9 April. Minor ashfall began by mid-morning on 10 April and intensified. Early rain accompanied fallout on 11 April. | An initial 10 April catch could include ash discharged earlier and deposited after transport. A later sample could contain other eruption units. There is no sample-to-S1 key. |
| [Horwell et al.](https://doi.org/10.1144/SP539-2023-46), [Table 1](../../sources/soufriere-st-vincent-2021/horwell-table1.csv) BB_01, Sample 1 | Collected 10 April, material assigned 9–10 April, dry, northern tiled tabletop, 25 × 25 cm. | The S1-78 position is 483.4 m south of this table. |
| Same, BB_02, Sample 4 | Collected 12 April, material assigned 12 April, dry, Worthing glass tabletop, 25 × 25 cm, 06:00–11:00. | S1-79 is 494.5 m southwest. The sampling date is later than the U2 eruption interval. A nearby station may instead have sampled a different time. |

Both groups could have shared collectors or used different samples from the same campaign. The displacement bearings from the analytical samples to the two S1 locations are roughly 176° and 241°. A single translation does not reconcile the pairs. No positions are moved. At 79 the containing 2020 and 2021 WorldCover cells are both permanent water, the nearest opposite-class centre is 26 m away and the nearest GLO-30 point is ocean at 0 m. This is a geographic warning despite the small local offset. The [coastal check](COAST.md) distinguishes two related land-cover products from the separate terrain source.

At 0.0625 m², a load of 7 g/m² would amount to **0.4375 g**, and 21 g/m² to **1.3125 g**. These are inferred catches **if** those areas and loads belong together. Horwell et al. note a low quantity of Barbados material when discussing leach tests. The XRF protocol uses 0.2 g sample with flux, and the XRD protocol about 50 mg after mixing with a ZnO standard. These are analytical aliquots. None measures the total recovered mass or links the two sets of IDs.

Potential loss includes wind from a smooth table, rain splash or runoff, a late start, clearing between samples, incomplete recovery or ash transported again from surrounding surfaces. A later mixed catch need not even be a lower limit on U2. The explicit descriptions of dry material at collection weigh against assuming washout. The rain note in Horwell Table 1 concerns SV_02–12. It does not flag the two Barbados samples.

## Rain checked independently of the sample descriptions

[Combined station ledger](barbados-rain.csv) · [Timed ash and weather reports](airport-weather.csv) · [Regional coverage](airport-coverage.csv) · [Rebuild](../../../benchmarks/st_vincent_context.py)

The separate [Vincent and Sheldrake data release](https://doi.org/10.6084/m9.figshare.30777779.v1) contains `Grantley_Adams_Daily_Precipitation.csv`. Its April 2021 D10DLY–D12DLY entries are 3.2, 0.1 and 14.3. The supplied headings do not state units or observing-day cutoff. A coral growth or geochemical anomaly in the associated study is not converted to fallout thickness.

At NOAA station 78954000408, the [GSOD daily series](https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/2021/78954000408.csv) gives 0.00 inch I on 10 April, 0.13 inch G on 11 April and 0.00 inch G on 12 April. [Flag I](https://www.ncei.noaa.gov/data/global-summary-of-the-day/doc/readme.txt) means no precipitation data or precipitation occurrence reported, leaving the actual amount unknown. G uses a single 24-hour report. The daily totals can include part of the preceding calendar day. For both the 11th and 12th, FRSHTT includes a rain occurrence.

The [ISD report fields](https://noaa-global-hourly-pds.s3.amazonaws.com/2021/78954000408.csv) include an apparent 3.0 mm for 12 hours and 3.3 mm for 24 hours at 12:00 UTC on 11 April, and 10.0 mm for 6 hours at 18:00 UTC on 12 April. The raw AA fields all carry condition **3**, the start of an accumulated period in the [format document, pp. 13–14](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf). That flag is hard to reconcile with treating the non-missing numbers as completed totals. Do not sum overlapping periods or infer an exact wetting amount from these series. NOAA fields and the separately hosted series could share underlying reports.

Grantley Adams airport (TBPB) is roughly 10–11 km from BB_02 and 31–32 km from BB_01, depending on station metadata. The [Iowa Environmental Mesonet archive](https://mesonet.agron.iastate.edu/request/download.phtml) has `VA VCSH` at 10:00 UTC on 12 April, `-SHRA` at 11:00 and 12:00, and `VCSH` at 13:00 and 14:00. These indicate volcanic ash, showers in the vicinity or light rain showers as applicable. Haze and volcanic ash occur at 14:30 and 15:00. If BB_02’s time is local UTC−4, these overlap the wider 10:00–15:00 UTC exposure. The paper gives a time interval without an explicit time zone on that row. These are distinct positions. Local showers can coexist with a dry sample at the coast.

## Is 1,500 kg/m³ a local conversion?

No independent loose-bed measurement at either catch site was recovered. Constantinescu et al. specify 1,500 kg/m³ as an **average** bulk deposit density citing Cole et al. The latter invoke measured tephra densities of 1,500 kg/m³ for an approximate 0.6 dense-rock equivalent factor in the total-volume discussion. The 2.79 g/cm³ reference in Cole Fig. 8 is used for vesicularity calculations. Applying it mechanically to 1,500 kg/m³ would give 0.538. Different calculations may use different dense material assumptions.

The available [supplement](https://doi.org/10.6084/m9.figshare.22293527.v1) reports **individual clast** properties. It describes weighing wrapped clasts by displacement. The [checked summary](clast-density.json) recomputes sheet 3 from 36 U1 and 34 U2 clasts, with means 1.913 and 1.802 g/cm³. The 16–32 mm selected clasts and their internal pores give no measurement of the interparticle space of distal, fine ash. In particular the thicknesses `100 × 0.007 / 1500` and `100 × 0.021 / 1500` in cm are conditional equivalents, smaller than many individual particles. Preserve phase, capture and packing assumptions explicitly in the [comparison design](PROTOCOL.md).

## The independent occurrence check

The 17 requested ICAO codes returned **4,048 distinct station times from 11 codes**, 8–23 April UTC, routine and special reports. Inspect the raw weather field and separate remarks. The [script](../../../benchmarks/st_vincent_context.py) searches for a standalone `VA` token. Directional ash in remarks need not be present at the airfield. Unreported ash, haze or a missing station gives no absence constraint.

| Station | Evidence in the archive |
| --- | --- |
| Argyle (TVSA) | Eight volcanic ash codes between 15:00 and 23:00 UTC on 9 April. Only 34 station reports returned over the full window. |
| Grantley Adams (TBPB) | 51 volcanic ash codes from 12:26 UTC on 10 April through 18:00 UTC on 13 April. This brackets multiple eruption phases. |
| Hewanorra (TLPL), St Lucia | Three direct codes on 13–14 April. Eleven further reports mention ash in the remarks, including ash to the southeast through south-southwest on the 9th. |

The [European Commission Copernicus EMS activation EMSR509](https://doi.org/10.2905/jrc.vhh0ydg), 9 April 16:04 UTC, reports ashfall recorded at Argyle. The [GVP bulletin](https://doi.org/10.5479/si.GVP.BGVN202105-360150) describes an airport closure on the 9th and regional ashfall overnight 10–11 April. Use the airport as an approximate early occurrence. The arrival time, bed location and thickness are not specified. The [named airfield centroid](emsr509-check.json) comes from the MONIT04 `transportationA` layer. Its difference from the IEM point is 1.64 km, the IEM location lies 635 m outside the airfield polygon. Round the footprint centroid to 0.001° for the U1 probe. Airborne ash alone at the other airports is insufficient for a ground observation.

[EMSR509 site overlay](emsr509-sites.csv) compares S1 with the cumulative `Ash fall` / `Deposit` category in `observedEventA`. The MONIT04 product places 61 of 77 local sites within the category and the GRA v2 product places 67 within it. Both omit the airport centroid. GRA also misses some thick inner sites including 65. The GRA polygon contains a ring self-intersection near 61.16710° W, 13.22515° N in both the JSON and shapefile. Two geometry repairs, linework and structure, agree topologically. The union area in UTM matches the reported 14,720.456 ha after rounding. A separate feature classed `Other` is excluded in both versions.

The products are visual interpretations based on multiple images. Cloud, terrain and evidence of disturbance limit their coverage. The outer edge cannot be assigned a thickness or a transfer threshold for either unit. The two releases share sources. Local GRA and MONIT04 non-overlap is a demonstration of missed field positions rather than a measured false-negative rate for a general detection method.

For the exact source responses and dates see [upstream.csv](../../sources/soufriere-st-vincent-2021/upstream.csv), groups `weather` and `weather-doc`. Retrieve and compare using `python -m benchmarks.st_vincent_context --cache /tmp/st-vincent-2021 --fetch --docs`. The GVP narrative is a separately pinned live report.
