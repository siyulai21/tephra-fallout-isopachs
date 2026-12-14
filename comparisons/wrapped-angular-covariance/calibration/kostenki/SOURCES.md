# Source check for the Kostenki 14 excavation mean

[Registered assumptions](PLAN.md) · [Original crosswalk](../campanian/crosswalk.csv) · [Regional audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/audits/Campanian-Ignimbrite/occurrence-review/field-crosswalk.csv#L26)

The historical catalogue reports **1.4 cm as an excavation mean**. It does not establish the count of sampled sections, their locations, individual values, spread, weighting, the rounding rule or even whether the arithmetic mean of section thicknesses is the intended statistic. Keep this reading separate from the Borshchevo 5 wall to the southeast and the Rudkino interval to the north.

## Evidence identified after registration

The [Introduction, paragraph 6, of Fitzsimmons et al. (2013)](https://doi.org/10.1371/journal.pone.0065839) reports that tephras at Kostenki 14 appear to have been **redeposited**. The authors cite [Sinitsyn & Hoffecker (2006)](https://doi.org/10.1016/j.quaint.2005.12.007), reference 52, for this assessment. I checked the open article text. The warning concerns the site sequence. The passage does not link the interpreted layers individually to the sections that supplied the 1.4 cm mean. The cited chronology paper's title and DOI have been checked, but its full passage remains unverified. The historical catalogue already used Fitzsimmons et al. for records in Romania, including [Urluia](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/audits/Campanian-Ignimbrite/occurrence-review/localities.csv#L129).

The [site description in Seguin-Orlando et al. (2014)](https://doi.org/10.1126/science.aaa0114) describes a burial cutting the ash horizon at Kostenki 14, citing Pyle et al. for the Campanian Ignimbrite. That provides stratigraphic context. It cannot confirm an average thickness, demonstrate an intact primary layer or determine which sections were measured. Only the deposited main text was checked.

Both checks followed the [study registration](https://github.com/siyulai21/tephra-fallout-isopachs/commit/7c61a5246783037e20d6a9a27e36c34636efb9f1), while the single historical fit was in progress and before examining new probabilities. They leave the registered test unchanged. Reworking could raise or lower a measured thickness, concentrate ash unevenly or create several correlated occurrences. None of these changes has a known size here. Do not use a model for averaging repeated beds to estimate a correction for reworking.

## What could resolve the uncertainty?

The most direct check would be the section descriptions or field notes behind [Pyle et al. (2006)](https://doi.org/10.1016/j.quascirev.2006.06.008), together with an explicit link between the reported statistic and measured contacts. Compare them with the sedimentary context of the specific layers described by Sinitsyn & Hoffecker. Look for evidence of transport after deposition, cryogenic deformation, localized pockets or measurements confined to preserved patches. A thickness profile averaged over length has a different weighting from an unweighted average of named sections.

A search of available papers and public records used titles, authors, DOI strings, publisher identifiers and the site variants Kostenki 14, Kostënki 14, Markina Gora, Костёнки and Костенки. Public bibliographic leads included Oxford ORA, Cambridge Apollo, UCL Discovery, Crossref, DataCite, Semantic Scholar, OpenAlex, OpenAIRE and Europe PMC. The [Oxford record](https://ora.ox.ac.uk/objects/uuid:78ed136a-a000-4624-8a9a-664f03010b14) supplies a summary. The [older Cambridge manuscript link](http://eprints.esc.cam.ac.uk/615/1/Pyle_et_al_QuatSciRev25%282006%29.pdf) and [older UCL entry](http://discovery.ucl.ac.uk/315759/) did not provide the primary text during this check. Retrieval failures say nothing about whether a passage exists. These are bounded source checks, without a claim of exhaustive literature coverage.

## Verify the two additional readings

Use the public links to find the cited passages. SHA-256 values identify the exact response bytes consulted on 14 December 2026. A change in repository formatting can change a checksum. The source files themselves are not redistributed.

| Retrieved document | Passage locator | SHA-256 |
|---|---|---|
| [Fitzsimmons et al., PLOS article XML](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0065839&type=manuscript) | `body/sec[@id='s1']/p[6]`, references 51–52 | `13a51a37ccbc7f832f061ad5fa7faba1fe1646fefb660e04f13cfd4d2d2670bb` |
| [Seguin-Orlando et al., Cambridge repository text](https://api.repository.cam.ac.uk/server/api/core/bitstreams/7115f8c5-0e70-495c-aeee-480cdb1fb7dc/content) | Search for `Campanian Ignimbrite ash layer` and reference 26 | `9c9a594033d2d535dd9bf194d9e76c2fc721adaca523461db018d34f9099ac30` |
