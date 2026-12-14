# Documentary evidence for Soufrière, St Vincent, 1902–03

This archive separates measurements, retellings and inferred quantities. It covers the main May 1902 crisis, subsequent episodes through March 1903, selected follow-up observations in 1907 and later stratigraphy. It also tracks loading and fine ash in Barbados and on moving ships. It supplies **no fitting stations**. Read the [interpretation and limits](../../audits/soufriere-st-vincent-1902/README.md) before using any number.

## How to trace an entry

* [readings.csv](readings.csv) records 171 documentary claims. The source code, page or line, chain of reporting, time window, place and physical support belong together. The `reading` column preserves the relevant number or a short description. It mixes quotations and concise renderings and is not a verbatim transcript. The interpretation column is editorial. `links` contains related IDs separated by spaces, including conflicts, possible shared lineage and explicitly nested components. A blank does not establish independence.
* [chronology.csv](chronology.csv) separates dated descriptions, reported event windows, inspections and publication notices. Some dates are inferred from context, explained in the record. `start_weekday_printed` applies to the first date only. A missing end date does not establish the end of deposition. Dates follow the Gregorian calendar. Local hours are left as printed, with afternoon, overnight and following-day readings made explicit where justified.
* [series.csv](series.csv) gives observer, collection area and sampling limitations for seven time series. [catches.csv](catches.csv) has 37 disjoint intervals **within** those series. Decimal points or middle dots are carried into numerical values. Mixed pounds and ounces are also represented in ounces. [published.csv](published.csv) records 19 printed totals, conversions, variants, cross-references and subintervals for reconciliation, never extra catches. `which` indexes intervals from 1 in time order or selects all. Entries C01–C19 can be traced to the series code.
* [sieves.csv](sieves.csv) retains the published May bin and percentage tokens in two versions, two later statements about the May sample, and a distinct March analysis. Ditto marks and units are expanded by context. Read the [wording and contradictions](../../audits/soufriere-st-vincent-1902/README.md#particle-sizes) before inferring any classes.
* [upstream.csv](upstream.csv) records a public source locator, byte count and SHA-256 for each of 66 files, including scan regions of one newspaper page. They are neither 66 papers nor 66 independent accounts. Only this manifest, short evidentiary excerpts, original annotations and factual data are distributed. The scans, OCR and derivative page images stay outside the repository.

`May7` includes statements attributed to the principal May event even when the reporter arrived later. `May18` identifies a separate smaller event and `MayLate` denotes later inspections and mixed histories. `Sep`, `Oct`, `Nov`, `Jan` and `Mar` refer to the 1902–03 sequence. `PreMar` refers to the period before the main March event and `After` to later observations or inferences. A trailing question mark flags uncertainty of timing or attribution, particularly simultaneous activity on Martinique.

The four kinds are `depth`, `size` (individual clast), `mass` (without area) and `load` (per unit area). Qualitative field reports, including occurrences or non-observations, can have kind `depth` and relation `words` with both numeric endpoints empty. Fractions use exact rational strings. `low` holds a point, approximation, assumption, mean or lower endpoint, `high` the upper endpoint. Original inequalities and the distinction between statements and measurements take priority over calculated decimals. A range can span sites or uncertain estimates. It is not a likelihood interval.

The role records the main limitation or follow-up opportunity. Other limitations remain in the text.

| Role | Meaning |
|---|---|
| candidate | A potentially informative named or localized report to investigate, still inadmissible here as a fitting input |
| alternative | A competing statement or a report with a specific unresolved interpretation |
| linked | Repetition, contrast or derivative, including conversions |
| estimate | Retrospective or otherwise estimated quantity |
| mixed | Disturbed material, possible current involvement, or incompatible surface, path or process |
| preserved | Later surviving unit, with its own spatial and age limits |
| group | More than one locality or surface described together |
| regional | Broad extent, extrapolation, or an unsited claim |
| track | Moving or incompletely located observation at sea |
| context | Timing, particle size, presence, absence or other ancillary evidence |

## Finding the original pages

The following abbreviations are local to this archive. Page numbers are printed folios except where noted.

| Code | Source and edition |
|---|---|
| PR | T. Anderson and J. S. Flett, preliminary report, *Proceedings of the Royal Society of London* 70 (1902), 423–445, [DOI](https://doi.org/10.1098/rspl.1902.0042). Received 11 August 1902. |
| A1 | Anderson and Flett, *Report on the Eruptions of the Soufrière, in St. Vincent, in 1902, and on a Visit to Montagne Pelée, in Martinique*, Part I, *Philosophical Transactions A* 200 (1903), 353–553 and plates 21–39, [DOI](https://doi.org/10.1098/rsta.1903.0010). Read 20 November 1902. Page 413 is misprinted 418. Use the leaf immediately after 412. |
| A2 | T. Anderson, Part II, *Philosophical Transactions A* 208 (1908), 275–303 and plates, [DOI](https://doi.org/10.1098/rsta.1908.0020). Includes the return visit, attributed letters and abstracts and a list of errata. |
| ER, AS | [List of errata](https://doi.org/10.1098/rsta.1908.0021), also A2 p.303. [Abstract of Part II](https://doi.org/10.1098/rspa.1908.0025), *Proceedings A* 80 (1908), 281–284. Same publication history, no independent replication. |
| AN1 | Imperial Department of Agriculture for the West Indies, *Agricultural News* I (1902). Issues of 10 May, 24 May, 7 June, 11 October, 25 October and 8 November. Relevant pages include 23, 39, 44, 60, 201–202, 217 and 237–238. Page 233 checked for the citation in WB3. |
| AN2 | *Agricultural News* II (1903). March report pp.103–104 (28 March), issue notice p.150 (9 May), chemistry p.167 and date on p.168 (23 May). |
| WB3 | *West Indian Bulletin* III (1902), Longfield Smith, “Volcanic Eruptions in the West Indies”. See pp.271, 275, 281–282 and 284–291, including the St Vincent newspaper extract and Watson's diary. |
| WB4 | *West Indian Bulletin* IV, “Notes on Fall of Volcanic Dust at Barbados, March 22, 1903”, pp.92–100. Bound title dated 1904. AN2 p.150 reports appearance of the first issue on 25 April 1903. |
| NG | *The National Geographic Magazine* 13, July 1902. I. C. Russell's account, especially pp.275, 278 and 281–282. J. Page's ship reports from the US Hydrographic Office, pp.299–301. |
| MW | *Monthly Weather Review* 30(5), May 1902, pp.267–268, “Meteorological Conditions Following the St. Vincent and Martinique Eruptions”. The issue month does not date each item. Page 268 refers to July NG. |
| QJ | *Quarterly Journal of the Geological Society* 58 (1902), proceedings p.lxxxiv, D. Morris's letter of 9 May read 28 May. Also J. S. Flett p.368 on sample transmission. |
| DS | J. S. Diller and G. Steiger, “Volcanic Dust and Sand from St. Vincent Caught at Sea and the Barbados”, *Science* 15 (13 June 1902), 947–950, [DOI](https://doi.org/10.1126/science.15.389.947). Scan begins with a JSTOR notice. |
| ES | *The Evening Star*, Washington, DC, Friday 23 May 1902, “Ninety Miles Distant”, Barbados letter dated 10 May signed M. D. A. [Library of Congress, edition 1, scan 17](https://www.loc.gov/resource/sn83045462/1902-05-23/ed-1/?sp=17). The Part 2 masthead says “Pages 17–20” and “TWENTY PAGES”. The first page of the part and scan order support 17. No separate folio confirmed. |
| CO | P. D. Cole, R. E. A. Robertson, L. Fedele and C. Scarpati (2019), [Explosive activity of the last 1000 years at La Soufrière, St Vincent, Lesser Antilles](https://doi.org/10.1016/j.jvolgeores.2019.01.002), *Journal of Volcanology and Geothermal Research*. The `page` field for this source uses **line numbers** of the PEARL author manuscript. Check Figs. 1, 3 and 5 as well. |

The `file` field gives the local name expected by the verifier. Archive.org page URLs such as `n101` use scan index, which can differ from the folio. Requested image sizes may differ from the downloaded raster dimensions. ES URLs specify unscaled image regions in source pixels, including a small second extraction for the board fraction. The original controls the reading. OCR helped find passages but can reverse fractions, numerals, punctuation and bearings.

### Access and attribution

Review the linked sources and their terms before independent reuse. Internet Archive metadata marks the five Royal Society scans PR, A1, A2, ER and AS with the [Public Domain Mark](https://creativecommons.org/publicdomain/mark/1.0/). DS opens with JSTOR's Early Journal Content notice permitting noncommercial redistribution. ES is historical newspaper material served by the Library of Congress. The other periodical scans are cited from their individual archive records without assigning a common licence. The PEARL cover specifies copyright protection, requests citation of the published version and refers users to the rights holder for further reuse absent an open licence. No reuse rights in original publications are inferred from public access.

For the reproducible SI comparisons, optional original verification and main scientific conclusions see the [audit](../../audits/soufriere-st-vincent-1902/README.md).
