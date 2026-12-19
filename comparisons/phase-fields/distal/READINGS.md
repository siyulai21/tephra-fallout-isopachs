# Separate checks on the distal experiment

17 December 2026 UTC. [Study](README.md) · [Design](PLAN.md) · [Follow-up](FOLLOWUP.md) · [Executable controls](../../../tests/test_distal_study.py)

## Assignments and exposure

Five separate contexts saw their assignment, general workspace instructions and the [reading guide](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/REVIEW.md), SHA-256 `632f559bdd1ef2742766bd417ffda3ee5fd9bdcdb225969c4129370bea712a0c`. Only the named editions were permitted. No general intake, other answers, network, repository edits or outcome comparison. Each had one CPU and its own private scratch directory. Stop at completion, input mismatch or budget. The analytic reader also stopped at a failed check. Readers saved their first accounts there before the director compared them. The notes and scripts depend on local retention. This record preserves the questions, answers and disagreements needed for replay. The director knew the earlier wind results.

The first three used `00378c35d7d2c0b69adfe089232716071106f309`, before the spatial protocol. Only the physical reader had additional source files. The panel used `33f0fb21d651c20618a7261e0ab6076839cc4101`. The static critique used `9728dd0c1649612a56f0e2d43ea5e68c3e7ec826`. Both verified the design, SHA-256 `2a8cba543b502e8978015a08248ab8f78b3b3dfab8ac8a704418ff3181d1d5d1`.

| Reading | Limit in minutes and MiB | First account SHA-256 |
|---|---|---|
| Design | 4, 2 | `951aa98887b88fd50f13b825eb15dd32c297d8e744af2c127e2dcad5111c5355` |
| Decision | 5, 2 | `4bd54bb366b069ed4ef911b16afe2f88970761fb4a1cada4a9031c343a732c80` |
| Physical | 5, 3 | `599e12c3a897a9082a15cf6aceaa160ff02c2e6522c747528f1ed7ca132e58de` |
| Panel | 7, 12 | `4301e24c7f4494f05bea99ed6630407e9225c035052009fbfd3e781616f957de` |
| Critique | 6, 6 | `55badc599780841e519ed6eb3a3e013b7b5dfd47c8de33fcbaf2401b3f7bb19d` |

## What would distinguish two equal-cost surveys?

**Design.** Specify a fair comparison, prevent selection by hidden truth and seek cases in which either action wins. The reader proposed a paired log score for predicting both components of whole withheld sections. In a noiseless proportional copy of equiprobable (1,3) and (3,1) cm, the sum transmits zero information and a correct name transmits ln 2 nats. For two independent uniform choices of 1 or 2 cm, the sum has probabilities ¼, ½, ¼ and transmits 1.5 ln 2, versus ln 2 for a component. The director verified both entropies. We adopted common sites, retained nondetections and a decision made before the new reading. The primary target is the final total, so we chose a score for that quantity with separate fraction diagnostics. The present design leaves shared preservation errors and unequal field costs open.

**Decision.** Construct an exact example for CRPS of a held total in cm and try to reverse the choice by varying label reliability. The question disclosed the possibility of reversal. At the candidate let contributions be 1+U and 1+V for independent fair bits. At the target let total be 4+2K, where K follows U with probability q and V otherwise. A reported A follows U with probability r and V otherwise, independently of the target choice. The sum identifies K on half the cases. No visit costs ½ cm in expected CRPS, measuring the sum costs ¼ cm.

The reader's first exact enumeration **failed**. The attempted correlation (2q−1)(2r−1) misses chance agreement of independent bits. The reader stopped and supplied a revised calculation by inspection. The probability of using the same bit is a = qr+(1−q)(1−r). Given a named bit equal to one, P(K=1) = (1+a)/2. Given zero it is (1−a)/2. The expected score is (1−a²)/2 cm. A phase wins above a = 1/√2. At q = 0.9 the score is 0.1302 at r = 0.95 and 0.375 at r = 0.5. The director independently summed the 16 worlds using rational probabilities at q = 0.9 and 0.5 and r = 0, 0.5, 0.9, 0.95 and 1. The corrected expression passed all ten checks. This example has a fixed requested name and a different scale from the spatial experiment.

## Can a marine bed be assigned to an eruptive phase?

The physical reader was asked to check station identities, contacts, units, closure and preservation, with a caution about derived totals. First read the chapter, then both local tables, compare in native units and distinguish blanks, limits and zeroes. No fitted values, other interpretations or 2004 article text were supplied. All three byte identities were checked twice.

| Input under [Pinatubo sources](../../../data/sources/pinatubo-1991/) | SHA-256 |
|---|---|
| `wiesner.html.gz` | `b313349e9124ad2e32279370f7517994da4fe522d602b57fb87a33c41192e633` |
| `wiesner-wang-table-1.csv` | `8cf8ed820d66535ce98ca463f7c5fe3e2bd2912949723d18002e1b15fcd3f5d4` |
| `wiesner-2004-table-1.csv` | `fb0a16b6a165f451adfcd51330137b893f5314eec122f58607a74329d339dbe0` |

**First reading.** In [Wiesner and Wang (1996)](https://pubs.usgs.gov/pinatubo/wiesner/index.html), Table 1 and Fig. 2B, core 17920-1 gives 5+1 = 6 cm of ash. The surrounding sediment is separate. Grading weakens offshore and burrowing threatens thin deposits. Core 17954-1 has <0.1 cm, a different report from the 0.1 cm readings. SCS-C is a trap equivalent of about 8.10 mm from 9 kg/m² divided by 2,340 kg/m³ and solid fraction 0.475. It cannot serve as an extra box core.

In the later [table transcription](../../../data/sources/pinatubo-1991/wiesner-2004-table-1.csv), lines 2–6 all close to the printed millimetre. Unit I shares vary from 14/41 to 72/88. The other six rows give positive bulk ash with both component columns empty. After inspecting the records the reader chose a 40 mm check. All five bulk beds reach it versus two lower units. Excluding SO-132-37 with its ambiguous distance qualifier leaves four versus two. The reader could support a paired sensitivity on five sections, leaving eruption-phase identity and the more distant splits unresolved. The director checked the arithmetic, the chapter passages and all 121 cross-table position pairs. No station ID or position matches exactly. The smallest maximum absolute coordinate difference is 0.14834° after converting decimal minutes. Do not assign casts by proximity or count total and parts as three independent observations.

**Director's source check.** Searching by authors, units, South China Sea and the erratum on 17 December led to the [author copy](https://www.researchgate.net/publication/291792982_Grain_size_areal_thickness_distribution_and_controls_on_sedimentation_of_the_1991_Mount_Pinatubo_tephra_layer_in_the_South_China_Sea) of [Wiesner et al. (2004)](https://doi.org/10.1007/s00445-003-0306-x) and [corrected figures (2005)](https://doi.org/10.1007/s00445-005-0421-y). The separate publisher table endpoint did not open. I checked Table 1, the discussion of station 132-13 and Figs. 3–6, the conclusions and the corrected Fig. 6 caption on p. 494. The Table 1 footnote d for SO-132-05 denotes a projection onto the lobe axis. The qualification at 134 km remains unclear.

Two additions matter. The authors correlate the basal unit with onshore C and suggest two climactic pulses while identifying no clear land equivalent for the upper unit. A distal correlation based on appearance and grain size remains an interpretation. At **SO-132-13**, Table 1 reports 31 mm of bulk ash. Both the original and corrected Fig. 6 captions report **1 mm of unit I**, too thin for separate grain-size analysis. The discussion describes a gradational boundary in this area. Thus a blank unit column can coexist with a described component. A 30 mm remainder would depend on exact additivity and contact placement. It is not a second reading. Keep the [one bulk reading](../../../data/audits/Pinatubo-1991/reaudit/localities.csv) at this station for the climactic target. Seek the measured section, sample intervals and independent pulse markers before fitting a split. This narrowly scoped contrast does not revise the [marine audit](../../../data/audits/Pinatubo-1991/reaudit/source-notes.md) or estimate an error law.

## Did the two implementations agree?

The panel reader saw only the design and guide. Compute main Transfer, rotation 0, repeat 0, from the equations, tolerating 10⁻⁸ natural log units. The reader used half the posterior mean pairwise absolute distance for risk, subtracting that risk from mean absolute distance to truth for CRPS. A second CDF integration agreed to 1.22 × 10⁻¹⁵. The director independently matched all six pairs below with the production calculation.

| Measurement, true / assumed name error | Predicted | Against truth |
|---|---:|---:|
| No visit | 0.237080 | 0.131063 |
| Total | 0.213270 | 0.122734 |
| Phase 0 / 0 | 0.224939 | 0.542295 |
| Phase 0.2 / 0.2 | 0.226658 | 0.225664 |
| Phase 0.5 / 0.5 | 0.226679 | 0.225334 |
| Phase 0.2 / 0 | 0.224939 | 0.562798 |

Actual A and B depths are 2.163 and 6.232 cm. Averaging the two names, the fit predicts a 0.502 chance of a reading below 0.5 cm. The actual chance is 2.62 × 10⁻⁷. An unexpected, correctly named reading can force the wrong physical explanation.

**Static critique.** Inspect `benchmarks/distal_survey.py`, `distal_scores.py` and the two imported wind helpers for leakage, scoring, geometry, visibility and errors exceeding the design tolerance. The reviewer saw the design and code only. No within-survey leak was found. The reviewer identified the 20 distinct noise keys, the changed bearing support and the need for a fixed-baseline intervention. The director verified these, added the nested grid and tested held-value perturbations and tie handling downstream. The crossed intervention was already planned. Very small tails can round to zero in binary64, e.g. the most upwind 6 km component can put the highest bin beyond 41 standard deviations. Every report kept positive predictive support. The reviewer also proposed swapping (0.125, 8) cm between two equiprobable states with held log totals 0 and 1. With random names, trusting them nearly doubles expected loss from 0.25 to 0.50 while predicted risk falls below 2.13 × 10⁻¹². The executable check confirms this limiting case. These calculations share assumptions and provide no independent eruption evidence.
