# Do the ash beds have independently identified samples?

[Field contacts](../FIELD.md) · [Geometry study](../README.md) · [Factual archive register](archives.csv) · [Offline and original-source checks](../../../../../benchmarks/aniakchak_1931_ash_sources.py)

Three of the five T1 ash beds have identifiers. **No layer-specific assay was located for any of the three in the searches below.** This includes a whole-rock and a glass query for all 21 named specimens in these sections. A catalogue entry, material actually analyzed and a phase interpretation are different evidence. These results leave open field notebooks, laboratory archives and analyses under other names.

## Logged layers and archive identifiers

The [manual transcription](contacts.csv) gives all 38 T1 and T2 beds from bottom to top, retaining the original centimetres or explicit millimetres. [Section descriptions](sections.csv) cover all 37 fitted sites. The [source register](../../../../sources/aniakchak-1931-t1/sources.csv) holds editions of the thesis, PP1810 and MP164. See [Nicholson, 2003](https://scholarworks.alaska.edu/cgi/viewcontent.cgi?article=1090&context=uaf_grad_geosci) pp. 101, 152, 160 and 161. The tables identify sample letters independently of the layer column.

| Site | T1 A | AVO sample ID | T2 check | AVO ID |
| --- | --- | ---: | --- | ---: |
| 66 | No specimen named | | B, ANI-66F | 64522 |
| AC-02 | AC-02F | 65082 | J, AC-02C | 65042 |
| AC-03 | AC-03D | 65122 | B, AC-03C | 65112 |
| AC-04 | AC-04C | 65152 | B, AC-04B | 65142 |
| AC-05 | No specimen named | | No specimen named | |

For 66, AC-02, AC-03 and AC-04, [AVO station 60652](https://avo.alaska.edu/geochem/station/60652), [60902](https://avo.alaska.edu/geochem/station/60902), [60912](https://avo.alaska.edu/geochem/station/60912) and [60922](https://avo.alaska.edu/geochem/station/60922) have 7, 7, 4 and 3 sample links respectively. The [sample records](samples.csv) supply all 21 plus 12 comparison pages. Names, collector, beds, units and layer thicknesses match the transcribed specimens. **ANI-66A is T2 C** (64512), AC-02A is T2 O, AC-03A is T2 F and AC-04A is T2 D. Matching the sample suffix A to the basal bed would fail at every site.

The [2017 GeoDIVA extract](../../../../sources/aniakchak-1931-t1/checks/mp164-samples.csv) from [MP164](https://doi.org/10.14509/29847) and live station entries agree on the specimen assignments and positions. Both trace back to the original work. They repeat 66 near the duplicated 63 position. Example 64522 is at 56.95351° N, 158.25765° W. The log gives 56.95428° N, 158.25558° W. The discrepancy follows the [datum problem](../../POSITION.md). Both differ substantially from the adopted 56.95512140° N, 158.05081574° W in the east. No new position was inferred from the assay search.

## What was measured?

* Nicholson pp. 17–19 describe selective sampling, sieves and grain counts on selected intervals. Scanning the Appendix B sample headers on pp. 164–234 locates AC-01A/B/P but no AC-02 through AC-05 or 66, and no ANI-65A. The 65B/C analyses on pp. 232–233 concern the pumice-bearing layer above the fine ash. At 39 the p. 209 sieve table refers to ANI-39A, the pumice-rich lower bed. The 1.2 cm sandy cap is B. No transfer to the cap is justified.
* A near miss in the sieve list shows why an exact text match still needs checking. On p. 143 ANI-56B occurs both at T1 A-II and T2 C. [AVO 64282](https://avo.alaska.edu/geochem/sample/64282) appends `_dupsampnumb` for A-II, [64272](https://avo.alaska.edu/geochem/sample/64272) uses the bare name for C. Pages 217–219 have ANI-56A, B and C. The section has no corresponding explicit ANI-56C. The sequence suggests a possible printing error. Do not assign p. 218 from alphabetic order alone.
* Nicholson pp. 23–25 describe selected pumices or lavas for XRF and glass analyses by electron microprobe. The ash morphology study used site 16 and ANI-35, with ANI-16A representing T1. The Appendix C–D search found no direct match for the disputed lower units. Scan OCR contains malformed identifiers, so a failed string search cannot be conclusive.
* [PP1810](https://doi.org/10.3133/pp1810) p. 62 reports four basal dacite pumices. In [Appendix B](appendix.csv) the directly relevant B1 descriptions in column I are 18 and 28 (basal lapilli), 246 and 269 (basal pumice). These are plausible comparison samples without a confirmed one-to-one assignment to the four described in that paragraph. Even an exact assignment would concern other sites and coarser material.

## Analytical search and controls

The [AVO public search](https://avo.alaska.edu/geochemsearch/search) distinguishes whole-rock (suffix 1) from glass (suffix 2). [Queries](queries.csv) preserve export row counts, number of distinct numeric `UniqueID` values, number of distinct `SampleID` labels, sample-link overlap and selected reference-column counts. These units of counting differ. For example the glass edifice filter returns 156 rows, 142 IDs and 129 names. The [coverage ledger](coverage.csv) gives **row counts per numeric ID**, limited to samples linked to the thesis, the assay reference searches and explicit controls. Blank MP164 fields can reflect the narrower scope of the frozen extract. Query columns with no hits are omitted from that ledger.

| Filter on 14 December 2026 UTC | Whole-rock rows / IDs | Glass rows / IDs |
| --- | ---: | ---: |
| Aniakchak edifice, 45 | 693 / 385 | 156 / 142 |
| Aniakchak 1931/5 eruption, 293 | 126 / 62 | 8 / 8 |
| Named tephra Aniakchak 1931 | HTTP 502 | 8 / 8 |
| Thesis reference 3658 | 95 / 46 | 8 / 8 |
| Article reference 6132 | 88 / 41 | 0 / 0 |
| Exact 21 specimen labels at the five sections | 0 / 0 | 0 / 0 |
| Eight probes | 0 / 0 | 0 / 0 |
| Same probes plus positive controls | 5 / 3 | 1 / 1 |
| Nine prefix patterns | 4 / 2 | 0 / 0 |

All successful narrower searches returned subsets of the corresponding edifice IDs. The eruption lists have five IDs in common, leaving 65 distinct. None of the searches yielded a specimen label in the 21 or the associated archive station names. AC-05 lacks a linked station here, so the station check cannot establish completeness there.

The eight exact probes were AC-02F, AC-03D, AC-04C, AC-03C, AC-04B, ANI-65A, ANI-66F and ANI-66G. Adding ANI-35, ANI-16F and 97ANB45f returned all three in whole-rock and ANI-35 in glass. The nine prefix patterns returned only ANI-39-1 and ANI-40-1, Browne lava specimens (121921 and 121931). The four DataCite queries in the register for AC-02F, AC-03D, AC-04C or ANI-66 together with Aniakchak found no DOI records. DataCite indexes metadata, which often omits sample names.

### The two kinds of reference disagree

The AVO [2003 thesis](https://avo.alaska.edu/explore/reference/3658) page lists 286 distinct specimen links. The [2011 article](https://avo.alaska.edu/explore/reference/6132) page lists 24, all also on the thesis page. These are 17 at site 16, one each at 35, 36 and 37 and four at 38. The MP164 extract includes 262 thesis-linked labels and all 24 article-linked labels. It does not cover every material on the broader web pages.

Only **three of the 24** article links also occur among the **41** numeric IDs returned by the article whole-rock query. They are ANI-35, ANI-37B and ANI-38N. Within that export 81 of 88 rows list 6132 as major-element reference and 85 list 3658 as trace reference. Seven rows list 3658 in both fields. Preserve row-specific method and reference fields before comparing actual compositions. Multiple rows per ID can represent different analytical fields or methods.

Two counterexamples to using the article links as an analytical inventory are particularly informative.

1. ANI-16F is linked to 3658 and 6132 on the specimen page. It occurs in the 3658 assay search and lacks a hit in the 6132 search. ANI-16DD (62862) has both links and a description of bulk analysis but neither assay search returns it.
2. ANI-31M (71382) is linked on the specimen page only to 9191, PP1810, with the type “pyroclastic density current”, `Q31t?` and no named eruption. It occurs in both numerical reference exports and is absent from the eruption filter. PP1810 B1 row 298 calls RNANI-31M a scoriaceous bomb. Nicholson pp. 250, 260 and 263 include an ANI-31M specimen. Layer M in the field log on p. 121 has sample ANI-31I and reports bombs. This evidence does not license transferring a bomb assay to that whole bed or interpreting the specimen page as a revised emplacement history.

The full [2011 study](https://doi.org/10.1016/j.jvolgeores.2011.08.002) remains an unresolved edition. The bibliographic record, [conference reference](https://avo.alaska.edu/explore/reference/3491), searches for manuscript and supplement copies, and author publication listing did not yield a verified layer table from it. No article-specific claim about the western ash is inferred from the public sample list. The [original search record](../../SEARCH.md) gives publication details.

### Other name collisions

Compare [lookalikes and controls](lookalikes.csv) with [PP1810 Appendix B](appendix.csv), using the exact collector and acquisition year as well as coordinates.

* B1 rows 108–111 and B2 rows 63 and 67 are Dreher's AC-05A–D series from 1997 at locality D. AVO AC-5A–D (116591–116621, step 10) also have Dreher and 1997 but slightly different coordinates. The B1 site is about 23 km from Gardner AC-05, a 2002 section with no named specimens. AVO 98AC2D (66832) has Gardner's name but refers to 1998 and CFE II.
* Bacon's 98ANB65A is basal lapilli (B1 row 28), about 7.84 km from site 65. ANI-65A is the 1 cm silty ash at that site. Bacon's 97ANB45f is basal lapilli on the Cobweb flow. Neither name identifies one of the five sections.
* B1 rows 70–71, ANI-41-01a/b, describe bulk dacite fall at Vent Mountain. The coordinates agree closely with [41-BB](../../pp1810-positions.csv) after a datum adjustment. On p. 157 Browne's section has 29 cm of fall with a 5–8 cm upper part enriched in banded and brown pumice. Its field name ANI02-41-1 differs and the log lacks a clear phase boundary. Fig. 11 assigns 29 cm to T2. Retain the conflict. This also distinguishes Browne's exposure from Nicholson site 41.

## Replaying the sources

The [archive register](archives.csv) gives request and file names, service responses, byte counts and SHA-256 digests of the originals examined. Earlier T1 files retain their source-register hashes. UTC query times are logged at completion of each search/export pair. The unsuccessful named-tephra whole-rock request is explicitly recorded without a file. The response JSON can contain timing fields and live pages can change presentation or records.

Run `python -S -m benchmarks.aniakchak_1931_ash_sources` from the repository root to check field, archive and coverage joins offline. To inspect the originals use a local directory of snapshots. For each successful GET use the URL and exact filename from the register. For `run` rows, send the encoded `form` verbatim to the public POST endpoint as `application/x-www-form-urlencoded`. When that response reports positive `rows`, GET `downloadCSV` immediately using the same public session before any subsequent search. The register puts the expected export after each such request. Do not reuse the results of a different query. No login or private session is required.

```sh
python -S -m benchmarks.aniakchak_1931_ash_sources --raw "$snapshot"
```

This verifies original hashes and regenerates all five extracted CSVs. To compare fresh public responses when transport bytes differ, use `--raw "$snapshot" --compare-fields`. The fixed workbook hash and every extracted field and count must still match. With `--output NEW_DIRECTORY` the regenerated tables are written separately. Keep changing sources separate from the historical snapshots. The [parent audit](../../../../sources/aniakchak-1931-t1/README.md) documents recovery of the underlying thesis images and MP164 records.
