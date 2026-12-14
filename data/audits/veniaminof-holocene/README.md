# How many fallout depths are hidden in Veniaminof sample descriptions?

**Thirty-eight local deposits or sequences have a reported bed dimension at 28 distinct coordinate pairs.** These include one minimum, a variable maximum and several disturbed beds. Only four of these reports name caldera-forming eruption (CFE) #2 as the fall event without a qualifier. An additional record uses “upper” and two question the identification. The seven localities are all north of the summit area. There is no basis here for fitting all 38 reports together or producing a defensible event volume.

## Survey and recovery

[Wallace et al. (2020)](https://doi.org/10.14509/30578), pp. 1–3, describe intentional selection of conspicuous coarse-grained deposits for whole-rock chemistry, including pumice from flows and surface float. Their ≥0.5 cm criterion concerns clast diameter. It gives no thickness detection limit. Sparse sampling, preservation and hand selection affect both what is seen and the material analyzed. All 61 [sample descriptions](../../sources/veniaminof-holocene/specimens.csv) were reviewed. The 36 station IDs represent 34 distinct reported coordinate pairs. Five specimens are explicitly from pyroclastic flows, despite the SampleType dictionary saying all were fall. The field descriptions and report support the flow interpretation.

The [measurement ledger](dimensions.csv) locates every numerical centimetre or millimetre expression in SampleDescription by record, occurrence and zero-based character offset in the decoded text. A clast measured along three axes contributes one expression. Record 60 also mentions centimetre-scale material beneath the fall, with no number. The role of each expression was read manually. The [script](../../../benchmarks/veniaminof_2020_inventory.py) enforces the occurrence counts and shared depths.

| Kind | Mentions | How to use them |
| --- | ---: | --- |
| Bed or sequence | 51 | 50 sample rows. One repeats the same total internally. |
| Portion within a bed | 62 | 30 distinct portions. Upper and lower fractions may be subsampled repeatedly. |
| Clast size | 40 | Including 3 cm in a flow, record 23, and the 2 cm long axis in record 51. |
| Other or unresolved | 4 | An adjacent zone, soil, an ambiguous dimension and an ash parting. |

[Review](review.csv) covers every source row exactly once. The first and last numbers are inclusive. A [package](packages.csv) groups samples interpreted to describe the same local unit. Its ID starts with R and the first record number. This is a bookkeeping choice. Agreement on total thickness, position, component order, unit name and explicit cross-references supports grouping. Coordinate coincidence alone is insufficient. In particular, R04 joins two station IDs, dates and somewhat different locality descriptions because the upper and lower samples explicitly refer to each other and give the same 48, 25 and 23 cm dimensions. R09 joins two identifiers reporting A and C of the same distinctive 59 cm composite fall at the same locality on the same day. Neither pair supplies independent replicates.

In the measurement ledger, `repeats_depth` points to the first `record.mention` for a shared depth within a package. No assumption is made that clasts in separate samples are identical. After grouping, 27 packages give one numerical value, nine give a range, R60 gives **at least 15 cm**, and R58 says **up to 10–15 cm** with slope wash. R58's two numbers describe a variable maximum, so no point or interval is encoded in its lower and upper fields. Eleven other packages give no bed dimension. An absent dimension is not evidence of absence.

## Which parts add up?

`partition_check` compares nominal totals with the sums of distinct reported portions only when the description suggests coverage of an entire bed. This is an arithmetic diagnostic assuming non-overlapping portions. Grading, rounded values and measurements at different positions can all violate that assumption. The comparison of interval endpoints ignores covariance between portions. The reported parent is retained in every case.

* R04, R15, R17 and R49 match. R16, R38 and R44 overlap only. For example, R38 has a stated 8–15 cm total with two 4–7 cm parts.
* R26 gives 53 cm with portions of 34, 15 and 3 cm, a nominal shortfall of 1 cm. R31 gives 37 cm with portions of 4, 20, 5 and 15 cm, an excess of 7 cm. Five selected fractions repeat R31. They supply one disputed parent.
* Six incomplete descriptions are deliberately unsummed. R07 has two coarse zones in a 23 cm sequence. R09 reports 29 and 24 cm within 59 cm. No unnamed bed thickness follows from the difference.
* R44 includes 5–10 cm reworked at the surface over 20–25 cm with good fall fabric. R48 may be loess carrying older clasts. Neither is secure evidence of the original thickness. R56 gives 15 cm with a 1 cm phrase and ash partings up to 8 mm. The relation of those dimensions remains unclear.

## Correlation leads

| Package | Station | Bed, cm | Field interpretation |
| --- | --- | --- | --- |
| R15 | 04KWV-19 | 4–5 | CFE #2, lighter above dense black |
| R17 | 04KWV-27 | 6 | CFE #2, brown over dense black |
| R26 | 04KWV-46 | 53 | CFE #2, nominal 1 cm mismatch |
| R38 | 10KWV019 | 8–15 | CFE #2, variable portions |
| R16 | 04KWV-26 | 16 | Upper CFE #2 wording, partial sample |
| R07 | 04KWV-Aa | 23 | Queried CFE #2 sequence |
| R12 | 04KWV-17 | 8 | Queried CFE #2, Unit A |

The labels are hypotheses. R18 and R20 overlie CFE #2 material. R30 lies below a CFE #2 flow. Position relative to a flow does not establish that a fall was part of the same event. The 2020 report mentions two Holocene caldera-forming eruptions, but field descriptions also use #0, #1 and #2, with complex contacts at R25. Do not collapse those names or suppose an absolute age from their numbering. Verify R12 against the nearby 2010 Rapid Creek bluff section R30–31 before treating them as independent profiles. R14 at the R12 station describes a separate Unit C. Unit letters alone cannot be linked between sites.

## A second archive exposes labeling problems

The search began during a separate Cook Inlet glass comparison. The [cross-release register](cross-release.csv) checks all four Veniaminof records in [Lubbers et al. (2024)](https://doi.org/10.14509/31091) against the 2020 sample and laboratory keys. The [analytical linkage table](analytical-links.csv) checks the separate EPMA and Laser tables against each register. `n_rows` counts released analytical rows. The descriptive medians use all reported EPMA spot SiO₂ concentrations within each label and key. No total threshold, weighting by grain or compositional classification is applied. Whole-rock XRF and glass EPMA measure different materials.

* The later Samples register calls `AT-3874` Young dacite. EPMA and Laser call it `1ka`. The exact key, sample and station join R51, Unit C, 6 cm. At that same station `AT-3872` of R50, Unit A, 85–100 cm, has an EPMA label of young dacite despite being absent from the later Samples register. Its median glass silica is 58.94 wt% versus 65.08 for `AT-3874`. The corresponding whole-rock values are 57.80 and 63.76 wt%. `AT-3873` also carries the analytical young dacite label, with no exact match to a field record in either register. Do not interpolate an identity from sequential identifiers. R52 is another unit with a reworking note and an approximate 1,200 yr BP mention. It cannot date R50 or R51.
* At another station R49 calls 15 cm young dacite, but the analyzed dark fraction has 57.48 wt% whole-rock silica. The four early samples referred to as young dacite by Wallace et al. give 63.14–63.87 wt%. Clast selection, real heterogeneity or inconsistent naming could explain the contrast. Neither the agreement nor the discrepancy establishes a correlation.
* `AT-420` has 27 V2 EPMA rows and matches R16 by laboratory key. It is absent from the later Samples register. The registered V2 sample `AT-407` has a default location. At the R16 station the V1 field ID `04KWV-26-4` differs from R16's `04KWV-26-1`. No thickness is transferred. V1 `AT-422` also has 47 laser rows despite a negative laser flag. V0 EPMA and Laser use suffixed `AT-2198-1` and `AT-2198-2` keys where the register describes `AT-2198` from a flow.

The [AVO station](https://avo.alaska.edu/geochem/station/5967411) pages for [16KWV012-1](https://avo.alaska.edu/geochem/sample/160451), [-3](https://avo.alaska.edu/geochem/sample/160471) and [-5](https://avo.alaska.edu/geochem/sample/160491) repeat the 2020 descriptions and show no final eruption assignment on inspection. The [-2 page](https://avo.alaska.edu/geochem/sample/160461) gives no AT key. These pages are supplementary, dynamic and not independent observations. See the [inspection record](avo-check.csv).

The most useful next evidence would be measured sections with upper and lower contacts, matched glass from each component, and independently dated material bracketing both early and late units. Check CFE numbering against those logs and confirm laboratory parentage before selecting sites for any fit.

## Replay

The [source guide](../../sources/veniaminof-holocene/README.md) describes the original editions, permissions and archive-level replay. From the repository root the retained tables verify offline.

```sh
python -S -m benchmarks.veniaminof_2020_inventory
python -m pytest -q tests/test_veniaminof_2020_inventory.py
```
