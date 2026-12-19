# Evidence and review record

17 December 2026 UTC. Base `47402b9c36b9471e08cb28b13976c6a4cf18408d`. The [field and origin design](PLAN.md) is at `60db6c6c03fc26e6d0a9c5f95f4a6e67259a1228`, the [coast check](COAST.md) at `0637c095f73a39f087da299c5dac266f5f9e7ddf`. The director already knew of a TB-080 residual and the section at Sarokaja. No fit, independent validation sample or station relocation is involved.

[Findings](README.md) · [Distance proof](DISTANCES.md) · [Raster checks and terms](GEOGRAPHY.md)

## Field sources

Digests are SHA-256 of the consulted files, including publisher HTML for the first entry. Dynamic pages can change. Check the cells and page locators again if a rendition differs. Source scans, credentials, extraction text and private notes are outside Git. Public results use factual comparisons, necessary geometry, original calculations and separately licensed grids. No paper, table facsimile, field photograph or figure extract is redistributed.

| Source | Locator and role | Digest |
|---|---|---|
| [Kandlbauer, Carey and Sparks 2013](https://link.springer.com/article/10.1007/s00445-013-0708-3/tables/1) | Table 1, all rows, shared cells, land and sea. Public table checked directly. The 2014 compilation differs in scope. | `b2d41da4b05e426323ec32e19deba72b04efa71de9c9aa0675a9708695d1eecc` |
| [Sigurdsson and Carey 1989](https://doi.org/10.1007/BF01073515) | pp. 245–247, 249–251, 259, 265, 267, 269. Tables 1, 2, 6, 7 and field credits. Same edition as the [marine audit](../marine/REVIEW.md). | `ae0d35e2319292383bb26b27c5d50d84854116d834525217261648c907f8d18f` |
| [Pouget et al. 2023](https://doi.org/10.1007/s00445-023-01683-8) | p. 4 of 14. Reuse of two 1989 sample keys | `755677f075ed179c64599d14dd5ba66e487a2a136a8067c10d47e4b8e55888fc` |
| [Takada et al. 2000](https://gbank.gsj.jp/geolis/geolis_link/200001862/en) | p. 70, Fig. 6. Checked the TB identifiers and dated context on the page | `1def36f99db1432231bc7ae423887598f84284c22dee3a7e147391ed5b8935b3` |
| [Sigurdsson and Carey 1992](https://www.geo.uni-hamburg.de/geologie/bibliothek/mitteilungen-gpi/mitteilungen-gpi-1-90.pdf#page=53) | Hamburg vol. 70, pp. 187–206. Only pp. 187–196 in the copy inspected. p. 195–196 on pre-5 April fallout, its absence at the village and possible erosion | `24d19117998e169583bc4b99a264e7ae72dec827eb52526880641e9a8affd353` |
| [Sutawidjaja et al. 2006](https://journal.esdm.go.id/ijog/article/download/13280/10647) | pp. 53–55. Watch for slumping in the caldera and isopach references west of Moyo | `6208fe58f698ef36234019126a0ada835790bb0d1ff9acd174123a67d528b565` |
| [Sutawidjaja and Rachmat 2010](https://www.iagi.or.id/web/digital/12/2010_IAGI_Lombok_Palau-Moyo-Sebuah-Pulau.pdf) | PIT IAGI Lombok, PDF p. 2, bottom right. Pulau Moyo, tentative attribution | `41148498a46dce42b65b1c70dbbabb2201af372a6727486b9e6539824a66949c` |
| [Abrams and Sigurdsson 2007](https://doi.org/10.1016/j.jvolgeores.2006.11.008) | JVGR 161, pp. 352–361. [Author-hosted paper](https://people.uncw.edu/abramsl/Abrams-Sigurdsson-volgeo-07.pdf), pp. 356–357 for the contacts | `ddc8a63c2927329c828bf1e758a476ee51d4ad6aec6901f133e467a52ec43241` |
| [I Putu Yuda Haribuana, ch. 5 in I Made Geria, *Menyingkap Misteri Terkuburnya Peradaban Tambora*](https://repositori.kemendikdasmen.go.id/4738/1/Menyingkap%20misteri%20terkuburnya%20peradaban%20TAMBORA.pdf#page=89) | Gadjah Mada University Press, second printing 2015, ISBN 978-602-386-032-6. pp. 77–94. PDF page = printed page + 12. Log on 88–89, interpretation 91–93 | `97c89e9305da98da5763de5bd0494c5bbc04218ddd55e4235901ecefe813cdc1` |

The [replay](GEOGRAPHY.md#offline-replay-and-source-integrity) at `eb36bc711a37a981c4d4699316fcc3cfe5ec6888` used Python 3.12.14, NumPy 2.4.6, pyproj 3.8.0 with PROJ 9.8.1, Shapely 2.2.0, GDAL 3.10.3 and Matplotlib 3.11.2. Both the stored windows and the original-tile extraction gave identical tables and a matching image. The 50 cases require no new simulation.

## What was missing?

The [Rhode Island publication record](https://digitalcommons.uri.edu/gsofacpubs/1034/) points to the journal. No full 2013 methods, unrounded station file, keyed field book, matching accession ledger or Bristol thesis text was secured. The public [Hamburg contents](https://www.geo.uni-hamburg.de/geologie/bibliothek/mitteilungen-gpi/mitteilungen-gpi-1-90.pdf#page=53) confirm the separate Carey and Sigurdsson 1992 dispersal chapter, pp. 207–226. That chapter and the remaining pages of the preceding chapter are leads. Searches of the authorized paper collection and public resources did not locate them. A negative search does not establish absence.

Look for the Indonesian field collaboration and NGS 3390-86 credited on p. 269 of the 1989 study. The [university archive inventory](https://web.uri.edu/specialcollections/archives_list/) search produced no verified station register. [Smithsonian NMNH 116570](https://doi.org/10.58151/NHB006N8S) has local identifier T204/88. There is no established link to these TB groups. A chemistry catalogue search was incomplete. A positional match alone cannot connect a sample number to a thickness.

The [GeoNames Indonesia file](https://download.geonames.org/export/dump/ID.zip) supplied search names only, using IDs 1645724 (Dangar Besar), 1634957 (Moyo), 1635732 (Medang) and 1628582 (Sarokaya). [GeoNames](https://www.geonames.org/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), 17 December snapshot `58721910cd72ac04316340c0dcad1739413dce41edd6a17d9ca999dc9a9d44ef`. The relief discrepancy at TB-108 can be checked with `gdallocationinfo -valonly -wgs84 ETOPO_2022_v1_15s_N00E105_surface.tif 117.42 -8.13` (12 m, [previously registered tile](../marine/README.md)). WorldCover, GLO-30, threshold and joint checks followed this discrepancy. They are exploratory.

## First readings and comparison, 17 December

Three readers had separate contexts and the [neutral guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) on the base revision. Each saved a design before reading and an answer before comparison. The two documentary readers knew the target keys. Their searches allowed incidental titles and regional descriptions but excluded the 2013 and 2014 interpretations. The geometric reader had the table only and no assumed origin. None was asked to endorse a decision. Digests below refer to the frozen private files in order of design and first answer. They may remain retrievable in authorized session scratch under the named folders. No enduring private deposit is assumed. The evidence, alternatives and calculations needed to repeat the decisions are recorded here.

| Reader and limit | First answer | Director's check |
|---|---|---|
| Collection history, 13 queries, 55 CPU seconds, 105 MB | Original 1989 paper plus public collection and publication searches. No exact key and complete section for the four leads. Multiple numbers can be subsamples. Found a separate gully trench. Neither Hamburg chapter available to this reader. | Checked the tables and their conflicting footnotes against the scan. Verified the alternate catalogue ID, retrieved part of the first chapter and checked the trench contacts on printed pp. 356–357, correcting the page range in the first note. |
| Regional reports, 13 queries, 50 CPU seconds, 105 MB | Indonesian reports and inventories yielded no keyed total. Identified the separate T7S1 log and its inconsistencies. No figure digitization. | Verified source bytes, original Indonesian bed descriptions, thicknesses, timing, location scope, alternative depths, the island maximum and the contour reference. The regional 50 cm report cannot supply a precise station. |
| Distance reader, 95 CPU seconds, 50 MB | Read five land rows directly. Used scaled metric bounds on triples and a separate rectangle search. Only omitting TB-080 works under joint rounding. Fixed coordinates fail. Returned the 34 and 38.5 km thresholds. | Re-parsed all nine groups, checked the pair failure and reproduced the land decisions and conditional exclusions with geodesic subdivision. Different arithmetic, same table. |

```text
archive
904c4bd360493303fdf6d0e293a5e1534d964af3b7f1416a4c036fd51a91161d
f7132636586f37bea98d935922277970f215e146f6fb54d9865bd9bb1d29f4c1
records
e4c377409afcd130ab183ed53b3154366c64fddfc863ffbd3f4182546c89b3c1
6c55b711dd5959ae3e42fd806f127b6e14c286971bf2493b24d7c752f73c80fb
origin
0c2c83bac87c335173f59a4a8a22be92b5f25665ddbbe80c7a9d500c5e12d768
ced5a157b98323e4f6e524a1e7cba07036163440b98e084d9312270d1c340ce8
```

A fourth specialist **saw** the initial results at `5862d7c00b441462e8afd183c88d08e9bf07cd97`. Using Vincenty and spherical calculations with other initial boxes, the reviewer found no failing bound among 50 global and 50 local brackets and checked all seven witnesses. The wording for the 5 km search could have been read as a square of total width 0.05°. That would wrongly cut off feasible origins. The code already used a half-width of 0.05°. We clarified the proof and implemented a new 16 × 16 refinement suggested by this critique, independently recomputing its lower bound and a feasible upper bound. The director also cross-checked the spherical eight-site example with a separate haversine test and the raster cuts by inverse geotransform.

The four contributions used roughly 30 reader-minutes combined, under a minute of estimated local CPU time across readers. The extra subdivision cost seconds and closed a real gap between a disk bound and the true rectangular problem. The geographic comparison exposed contradictory coastal evidence. Further untargeted searches for TB numbers have diminishing value. Prioritize acquisition records and the trench survey ties.
