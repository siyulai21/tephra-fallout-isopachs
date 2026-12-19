# What was available for a Calbuco sign check?

**Contains data supplied by UKRI.** The BGS [workbook manifest](../../sources/manifest.json) identifies the unaltered Table S3 and locations and grain-size originals under the [Open Government Licence v3](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The [Mingari et al. v1 supplement](https://doi.org/10.5281/zenodo.7259531) is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These are our counts, conversions, crosswalk and interpretations. [Attribution and transformations](../../ledger/REPLAY.md) · [Selection study](README.md)

## Independent readings before comparison

On 17 December 2026 UTC two readers received separate assignments under the [reading guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) at `f698bec51fcd679810236fc12f21be2893473ab9`, guide blob `79ee6ce3b66168e36a5e16a12f34c8f15c8f3247`. Each saw the assignment, input metadata, workspace and access instructions and guide. Neither saw the other inputs, predictions, proposed roster or previous results. Each verified the permitted files, read them as inert data, worked offline in separate scratch and stopped at a recorded answer or the resource limit. The following record preserves both first decisions and checks. The original notes and scripts stayed local. Their digests identify the readings where retained. They are unnecessary for [replay](REPLAY.md).

### Archive alone

Which field records could have been selected and which rules for searching, signing and preassigning thresholds does the archive establish? Require explicit evidence, reconcile endpoints, identities, units and missing entries, and group coordinates only on exact agreement. One thread, six minutes and 15 MiB of scratch allowed. Only the [v1 archive](../../../../../../data/sources/calbuco-2015/calbuco2015.zip), SHA-256 `9b271e1a114167fca6e41bac14cc088b1783913b7a22f13e092041399bc619ac`.

**First answer.** Zero explicit directional reports. The 208 labelled rows represent 207 coordinate pairs. The 45 validation labels C1–C45 support a conditional study of those numbers or 44 location groups. C11 and C22 coincide at 0.03 cm. No exact position crosses the two files. The archive cannot establish which visits were attempted, how numbers were rounded or what the zeros mean.

| In POST_DATA, lines include header | Equal positive endpoints | Unequal positive endpoints | Zero pairs |
|---|---:|---:|---:|
| grl54177.csv, 2–164 | 100 | 59 | 4 |
| reckziegel.csv, 2–46 | 44 | 0 | 1 |

Read endpoints by name because column order reverses. All 208 arithmetic midpoints match `deposit.csv`, including Cz.18 and CAL002, which `clustering.py` lines 48–50 calls ambiguous. The 0.1 cm floor applies to the clustering copy. The delivered table retains 34 smaller values. Neither that floor nor a missing label number defines a detection rule.

* Design SHA-256 `de21124d97ce93390416f62da6932101b65daff2c89875f5c415e13ec24245b7`
* First answer SHA-256 `9ab528a2245d8a598e54ddec985ed5798e4f4f29d3e367077070e500759ab27c`

### Original workbooks alone

Which distinct S3 localities support a strict thickness comparison and can a planned list be recovered? Require one explicit numerical bound and direction. Exclude equality. Match identifiers and exact stored coordinates separately. Check dates, units, alternatives and common instructions. One thread, seven minutes and 12 MiB of scratch allowed. Only the [two original workbooks](../../sources/README.md).

**First answer.** Ten strict single bounds. No sheet establishes predesignation, paired visits, visit hours or a common reporting procedure. The 163 S3 entries include three signs preceding ranges, 55 unsigned ranges and 95 unsigned values in addition to the ten. The location and grain sheets have 147 and 61 entries. Across the three sheets 27 signed cells concern 21 distinct sites.

| S3 row | Locality | Date in 2015 | S3 cm | CalbucoMapLocs row and preserved depth in mm |
|---:|---|---|---:|---|
| 11 | Cz.9 | 28 Apr | >3 | — |
| 19 | Cz.17 | 29 Apr | <1 | — |
| 20 | Cz.18 | 29 Apr | <1 | — |
| 21 | Cz.19 | 30 Apr | <0.01 | — |
| 22 | Cz.n.a.1 | 30 Apr | <0.01 | — |
| 23 | Cz.n.a.2 | 30 Apr | >1 | — |
| 27 | CAL002 | 30 Jun | <1 | 3, fine dusting <10 |
| 32 | CAL022 | 2 Jul | <0.05 | 23, <0.5 |
| 48 | CAL039 | 4 Jul | >1.5 | 40, >15 |
| 53 | CAL044 | 4 Jul | >1 | 45, >10 |

The four companion matches agree by identifier and stored coordinates. Divide mm by ten. CalbucoMapDistalGS rows 15 and 20 repeat the last two. S3 rows 38–40 (CAL028–030) prefix ranges with a greater-than sign. Their companion positions agree only at five decimals. CAL006 mixes a bound with accumulation in the companion sheet. CAL073–079 have questioned signs there. The numeric 0.5 mm accompanies both the strict CAL022 bound and the questioned entries with a different threshold. Leave all these alternatives distinct.

* Design SHA-256 `74057bb3cf27cfc120d7ad491d1a1b8ed7a87a466afc860da33c0ad25c9a9b01`
* First answer SHA-256 `98fc7bf46b024433e8596c3c0dbac5f569be3336ee5fea9160a9b6c5217310b3`

## Director’s comparison, 17 December 2026 UTC

I knew the earlier signed profiles. I independently parsed the workbook XML, checked dates, signs, unit conversion and coordinate matches, recalculated the v1 midpoints and replayed the [station ledger](../../ledger/stations.csv) and [decisions](../../ledger/decisions.csv) against the originals. No conflict between readers survives tracing the data editions. The archive's paired endpoints have lost the information present in S3. Zeros and companion numeric columns supply no additional strict tests here.

The [historical sensitivity](../README.md) restored eight of the ten signs at sites used in the fitted input. The two additional signs came from S3 rows 20 and 27. These define two defensible **conditional** comparisons. They cannot identify how many other visits could have yielded a sign. An independent reading of a transcription does not supply an independent field observation.
