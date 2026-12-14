# Partitions and exposure links

[Protocol](PROTOCOL.md) · [Source code](../../../benchmarks/pacific_fraction_data.py) · [Source tests](../../../tests/test_pacific_fraction_data.py) · [Roster](design/pairs.csv) · [Nominal eligibility](design/summary.csv) · [Alternatives](design/alternate.csv) · [Checksums](design/receipt.json)

The observed quantity is **local preserved thickness**. We retain paired, positive component readings from two eruptions. The analogous whole-sheet experiment uses the reported total and its basal layer from the same mapped locality. All three panels are conditional on the readings being available. They cannot establish that a layer is missing or recover material removed by erosion. Numbers below refer to rows before holdout.

| Panel | What is observed in the source | Primary pairs | Primary groups | Extra challenges |
|---|---|---:|---:|---|
| Pollena | Main sequence and late ash | 37 | 30 | 17 erosion flags |
| Opening | 1707 Hōei A and B | 34 | 31 | 3 GSJ logs and the distinct Tarōbō check |
| Whole | 1707 Hōei basal bed and preserved whole | 30 | 30 | 3 contested marks, 5 GSJ logs, Tarōbō and 2 published columns |

**Thirteen** connected groups touch both primary Fuji panels, containing 16 opening and 13 whole records. There are 48 distinct Fuji groups across the two panels. The panels test different definitions of the observed total at partly overlapping sites. A prediction hides all other records from the test group. No model borrows reported depths from another panel, and scores from those panels cannot be combined as independent replications. The groups are conservative guards against reuse. Some contain separated exposures.

## Pollena

[Di Vito et al. (2024)](https://doi.org/10.5194/se-15-405-2024) tabulate the AD 472 components in columns E and F. Independently match the locality ID, original UTM easting and northing, primary cells and erosion flag in column M against [every archived row](../../../data/audits/vesuvius-pollena-472/workbook-rows.csv). Retain the [existing field audit](../../../data/audits/vesuvius-pollena-472/README.md), in particular the rejection of 146 and 288. Multiply the reported metres by 100. The binary representations of decimal numbers include values such as 0.28999999999999998. Require agreement within $10^{-12}$ cm of an integer before rounding and check the sum against the existing ledger.

The [123 accepted sites](../../../data/audits/vesuvius-pollena-472/localities.csv) yield 54 positive pairs. The primary 37 include 36 explicit negative erosion flags and one unavailable assessment at ID 101. Omit 101 in the stricter test. The 17 eroded pairs are separate challenge targets. The flag may refer to erosion in the lahar. Their preserved components are known even when original total thickness is uncertain. They never contribute training pairs. The other 69 accepted locations contribute only to the geographic exclusion graph. A blank cell or a zero alongside a measured part supplies no positive paired fraction.

## Hōei opening

Use the [original KML matrix](../../../data/audits/fuji-1707/layer-table.csv) and [revised A judgments](../../../data/audits/fuji-hoei-revision/opening-candidate/README.md). The [independent rendering of the measured axes](../../../data/audits/fuji-hoei-revision/magill-review/README.md) supports cm here despite the suffix in the KML. The plots reuse field data and cannot supply independent repeats. Of 96 KML records, 36 have a positive B label. Two lack a defensible positive A. At 84 the zero cannot establish an exact absent bed. At 40 the [later Makuiwa field interpretation](../../../data/audits/fuji-hoei-revision/baba-2022/README.md) challenges the former A assignment. All 34 retained pairs have a positive A, including the [Nihon University Table 2](../../../data/audits/fuji-hoei-revision/nihon-review/README.md) values 17 and 18 cm at Dainichido and 3.5 and 1 cm at Fuji Speedway. Test Speedway’s coarser 4 cm A label separately. At UBN03, 46, the KML gives 2 cm of B without a corresponding Magill B abscissa. Retain the source value. The strict sensitivity omits both 28 and 46. None of the three broader GSJ assignments in the candidate is used for a paired thickness.

**These composite totals are arithmetic sums of the measured A and B values.** The numerical test passes that sum alone. Knowing a third quantity that recovers the hidden part by subtraction would defeat the test. A sum of the first two resolved beds may mean something different from an unresolved heading Ho-I.

Three [GSJ logs](../../../data/audits/fuji-hoei-revision/gsj-review/README.md) give an explicit basal white pumice below dark andesitic pumice. Read OFR 732 book 3 at 031029-2 (10 and 15 cm), 031029-3 (8 and 13) and 031030-4 (12 and 17). The previous edition of 031030-4 was 031029-4. At 031029-2 the cumulative column implies a **25 cm** second component and **190 cm** whole. The direct layer entry reads 15 and D5 sums the whole to 180. Test the cumulative alternative in both panels, preserving [the conflicting cells](../../../data/audits/fuji-hoei-revision/gsj-review/kamitakatsuka-check.csv). At Tarōbō, 011130-1 reports 16 and 56 cm and 252 cm whole. Score this valley challenge separately. Nearby fresh cuts, impact-fractured bombs and a large disagreement with TRB02 complicate the [station identity](../../../data/audits/fuji-hoei-revision/southern-trenches/README.md).

## Hōei basal layer within the whole

The 1984 maps give 75 basal and 44 whole-section measurements. The [station crosswalk](../../../data/sources/fuji-hoei-revision/miyaji-1984/links.csv) establishes 34 corresponding marks across Figures 4B and 4A. Use the observed numbers as printed in that survey even where a later edition gives a different number. The residual is defined by subtracting the basal value from the preserved whole. It can include many later phases. This is a check on the reported quantities. It does not independently confirm angularly resolved deposition, the conservation of a complete eruption column or the amount of a single later phase.

* [B060 and A036](../../../data/audits/fuji-hoei-revision/miyaji-visual/B.md#b060) give a former 60 cm assignment and **greater than 450 cm** whole. Both the bound and the challenged phase identity preclude an exact sum here.
* B062, B070 and B105 are three separate geographic challenges. The published positive basal readings conflict with nearby later A zeros. Their paired whole values agree closely with the later HS axis. Retain the old assignments only in the challenge. The later plotted HS series can itself represent an [incomplete sequence](../../../data/audits/fuji-hoei-revision/magill-review/README.md).
* Of 30 nominal pairs, omit the contested station links at B009, B028 and B071 plus the alternate reading set B026, B054 and B075 in the strict sensitivity. In the separate alternate transcript, test the apparent 1988 whole of **265** in place of **245** at B026, and the plausible alternative readings **2** in place of 8 and 1 at B054 and B075 respectively. [See the original-mark guide](../../../data/audits/fuji-hoei-revision/miyaji-visual/README.md).
* The whole-section challenges use the six GSJ logs with separated basal white pumice, treating Tarōbō separately. At 031101-1 and 200330-3 the next bed is dark scoria. They have no secure B-only thickness. The two station tables give local totals of 502 and 118 cm at Dainichido and Speedway respectively. A total formed by summing the same thickness intervals cannot provide an independent measurement of the error in A.

No use is made of the actual unresolved 4 and 2 cm Ho-I beds, the 78 cm whole at 200329-2, the 7.7–8.1 cm graphic Yubune Castle bed or Midono’s approximately 13 cm interval as scoring observations. Those are the [applications motivating the question](../../../data/audits/fuji-hoei-revision/opening-study/PROTOCOL.md). A contained bed known to be present is different from a recognized quantitative split.

## Guard against leakage

The [400-node roster](design/locations.csv) uses reported positions, including the [graticule solution](../../../data/audits/fuji-hoei-revision/miyaji-review/README.md) on the original Tokyo datum transformed to WGS84 for the 1984 marks. The graticule uses no thickness. The [later adjustment](../../../data/audits/fuji-hoei-revision/station-registration/README.md) used candidate matches identified in part by their values. It can only add protective edges in this experiment. It cannot change a radial predictor. Distances in kilometres refer to the registered Pollena vent at 14.426° E, 40.821° N and the [proposed opening star](../../../data/audits/fuji-hoei-revision/baba-2022/README.md) at 138.7488155° E, 35.3406425° N. Digits enable exact replay.

1. Connect all 123 Pollena accepted locations at UTM zone 33N separation ≤100 m, widening to 350 m as a stress. The primary graph has a group with eight complete pairs. Holding any one excludes all eight. Holding the nearby eroded 150 excludes them too. Holding eroded 147 excludes 111. Keep the same geographic guard used in the [fraction analysis in the opposite direction](../enco-pollena-fractions/design.md).
2. Connect all 96 2011 KML, 75 basal, 44 whole and 62 GSJ positions at WGS84 separation ≤350 m, widening to 500 m. Accept this edge in **either** original or adjusted map coordinates. The [full link inventory](design/links.csv) shows both distances. Preserve links between panels, all proposed repeats, unresolved clusters, conflicts and alternative identities at B010, B025, B032, B074 and B103. Link both Dainichido locations even at 603 m. Join the disputed [Makuiwa marks](../../../data/audits/fuji-hoei-revision/makuiwa-assignment/README.md) to all four KML forest candidates.
3. Form connected components over the full graphs **before** selecting training pairs. The transitive closure can include sites on opposite sides of an intervening exposure. Use the lexicographically first member as the group label. A training pair contributes a reciprocal of the number of its group members in that panel’s training set. Every held record is kept out of training, including when its other appearance is in a challenge survey.

[All 437 scoring rows](design/targets.csv) state the exact training keys for nominal, wider, strict and alternative cases. Each row also lists every excluded pair in its panel, any fellow training members removed by the guard and all protected locations across the full graph. The extra correlated-noise, independent-noise, reporting-edge and intercept-only tests reuse the nominal primary lists. Before those perturbations the roster has 82, 92 and 86 distinct weighted training arrays in the Pollena, opening and whole panels respectively. A digest uses each sorted ID, its within-training group size, the fixed radius and the two depths. Reusing an array does not create another independent trial.

## Source replay

From the repository root, with project dependencies active, run

```sh
python -m benchmarks.pacific_fraction_data --verify
python -m pytest -q tests/test_pacific_fraction_data.py
```

Omitting `--verify` writes a new inventory. Use `--out results/fraction-roster` to inspect it separately. Every file in the [receipt](design/receipt.json) regenerates from the pinned public transcriptions and ledgers. No private papers or fitted models are needed.
