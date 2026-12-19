# Mazama readings and disagreements

17 December 2026 UTC · [Study](README.md) · [Contacts and sources](CONTACTS.md) · [Calculations](PLAN.md)

The director had seen the prior audit. Each specialist had a separate context, neutral question and one private scratch directory. No general intake, network searches, publication or comparison with others before returning a saved answer. Each checked the designated inputs and recorded exposure. All used the [reader guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md) from the starting edition `febf6efc49972f56b71230302cf3ca97a7669d7f` or its unchanged text in a study commit. One thread each. Stop on input mismatch, answer or budget. The numbers in parentheses below are time and scratch ceilings. The following condensation, source locators and tests preserve the checks without circulating the private copies. The notes themselves may expire.

## First readings

* **Contacts in photographs** (10 minutes, 60 MiB). Only Young PDF pages 84, 92, 95, 100, 102–104 and 106, images and captions first. Two adjacent text fragments and author labels visible. Require distinct measured, intact airborne intervals at one exposure. The reader separated Cleetwood, intra-Plinian currents, divider, interbedded currents and erosion. No fall thickness follows from field of view. The director checked Figs. 2.18, 2.20, 2.24–26 and 2.29. The last shows why a sharp internal change need not mark a new eruption.
* **Event correlations** (10 minutes, 50 MiB). Only the 2024 paper. Compare one wind shift with successive eruptions, stratigraphic order, measurement support and contrary labels. The reader saw the paper’s interpretation and accepted 64 cm across the two pumices and divider from Fig. 1Di. At Upper Kirk the reader flagged NLPU versus ELPU and read 38.4 cm U from the heights. **The director rejects the 64 cm span as a usable pumice measurement** after checking the earlier labelled arrows and both supplements. The Upper Kirk figure does not reproduce Young 047’s 30 cm U.
* **Distal chemistry** (12 minutes, 48 MiB). Only Young PDF pp. 140–145 and Appendix 4, pp. 330–331, found by heading. Author interpretation visible. Require separated controls and known counts for a statistical split. With these absent the reader switched to conditional mixture arithmetic before calculating. Three high marks among ten visible in the first panel give 10.8–60.3% by a 95% Wilson calculation only if marks are independent grains. Overlap and weighting are unknown. The director checked the figure, prose and Appendix and inverted the unequal-yield model. No calibrated bulk fraction follows.
* **Lake chronology** (9 minutes, 36 MiB). Only Baig, chapter II and shared supplement pp. 127–129. Labels and brief heading-search fragments visible. Require identified horizons and a time estimate independent of the candidate event tie. The reader distinguished 65 counted varves from 75 years including interpolation, and 74 coarse cm from the 78 cm composite. The director confirmed Table 2.1, pp. 39 and 51 and Table S.2, including the lost drive interval. No calendar assignment to either lower lobe.
* **Appendix totals** (5 minutes, 2 MiB). [Plan](PLAN.md) at `7f66f2703a4615ef1a45696afda29992724d1245`, transcription, marker register and reported CSV from [inputs.sha256](inputs.sha256). Headers, example rows, expected section count and earlier decisions visible. Independently regroup by ID, require exact decimals and check realizability of threshold bounds. The director compared all 138 keys, field tokens and separate subtotals. Agreement includes 087 at exactly 25% and 092 at 20/80+ where equality is possible only at the minimum.
* **Mount Bachelor recheck** (6 minutes, 15 MiB). Additional unexposed reader after the discrepancy, restricted to Buckland 2020 Fig. 3a then 2024 Fig. 1D, those papers and their first supplements. Check printed values exactly, no pixel scaling. This reader also found the same pit and favoured 51.6 cm conditionally. The reader identified how the <1 cm divider might share the old endpoint. The director checked the labels, added the missing S9 sample link problem and tested the nominal candidate, omission and twofold thickening. [Decision](CONTACTS.md#mount-bachelor).

## Challenge to the geographic result

An informed critic (6 minutes, 4 MiB) saw the study, its code, tests and public CSV/JSON inputs at `d1cdfdc87ec46ba255c325fbbad9b73759ac9725`. Recompute geodesics independently and challenge distance, denominator and reuse at table precision. The Vincenty calculation and Appendix arithmetic agreed. The reader found the second reversal and the weak common support in U. For example, at 061 versus 036, 28/17 beats 32/100 despite **4 cm less L**. The distinction is strongest for a relative increase.

The director verified the critic’s certificate in [the matching test](../../../tests/test_mazama_window.py). All 20 interior ESE sections can have different NNE partners within 10% of radius. Each of the 56 permissible pairs with ESE minus NNE below 688/9 percentage points touches at least one of nine IDs (045, 056, 059, 060, 063, 064, 065, 067, 088). Thus at most nine pairs in any such full matching can fall below 76.44 points. Both central order statistics exceed or equal that bound. This answers a reuse objection for the fixed sample. It cannot establish representativeness.

## Model calculations

A final informed reader (5 minutes, 3 MiB) saw the designs, public tables, code and tests at `a64dff87fb138ce3f77b8cb9d87ad0860903ab82`. Independently reconstruct the six input digests, geometry and changes within printed precision. All six hashes and the site joins matched. A positional join against the alphabetized results would mismatch all 304 IDs. The critic proposed comparing common unaffected sites and moving the cutoff. The director independently checked [both comparisons](README.md#how-far-does-changing-the-inputs-reach), the signed posterior replay and the diagnostics. The reviewer did not refit. Neither comparison supplies independent field validation.

## Local first-answer fingerprints

SHA-256 of each frozen answer, in the order above. [Source editions](CONTACTS.md#sources-and-remaining-gaps) and [public hashes](inputs.sha256) identify what was read.

~~~text
plates      827aeceaf1427e2517abcf5ecbbee5c7874e6947bce2152b966ff9815125abdc
correlation e4c12c23cda45c7277c1618ff26d8a819a705a868c63a437f23712e64daebd21
distal      af2050feb8e06adc4e52c606f1e7d7f556a5d4fb6c260266bbf2ccac1fd476cd
chronology  e5b5fca3f958caa1c6329973bf619f12de1942234063178ef5d9ebfbc21f25a0
totals      aee4c1451199f48e2d03a87131090354ae23f82a0731128623aa3a6e754fdcaf
pit         aca3d547e7681d6d93de39b5b6bef21fcf1122f2f0e630f67180d4ce65e0d968
geography   ed069cd31aab5d4edf7ed30d70732e0665f25f887d6f4bc16c042b33a35f9dcb
models      864db8c6822407a4945728dfd094110426314b7e938c6c3bb3ccaabc56a4afd3
~~~
