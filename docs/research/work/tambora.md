# Which 1815 Tambora depths represent fallout at identifiable sites?

Reviewed 2026-12-14 UTC at `0410624460a645d9ec723548c8d86e5e3dfd5b5b`.

> The original sampling paper gives five land groups outside the supplied crosswalk. One apparent 20 cm value matches a single phase. Resolve phase coverage and location at the other four before changing the survey.

## Evidence

[Released survey](../../../eruptions/tambora/README.md) · [Page readings](../../../data/sources/tambora-1815/historical.csv) · [Source identities](../../../data/sources/tambora-1815/source-register.csv) · [Crosswalk](../../../data/audits/tambora-1815/supplied-crosswalk.csv) · [Decisions](../../../data/audits/tambora-1815/decisions.csv) · [Station evidence](../../../data/audits/tambora-1815/snellius.csv) · [Effects](../../../data/audits/tambora-1815/legacy/README.md)

The 26 original point values remain provisional. A secondary compilation explains the row order, with discrepancies in two coordinates and one non-detection. An independent station reading supports latitude 7°49.5′ S at Snellius 167. The four marine equivalents change the median-map integral by 12.62 km³ in one fixed comparison, 69% of it beyond sampling range. None of the 25 scenarios is an adopted correction. In [16 historical comparisons](../../../data/audits/tambora-1815/accounts/README.md) omitting the foot of Tambora and Batavia always lowered the integral, together by at most 1.51%. Omitting the foot alone lowered the vent median by 27–33%. The later Bima report raised the integral by about 8% compared with the compiled 10 cm. No model choice identifies the correct account.

On 17 December 2026 UTC the [marine comparison](../../../data/audits/tambora-1815/marine/README.md) starting at `d58405d997cc4577d3ee34569b709ee93193eb9b` recovered **T84-27 at 117.8° E** in the 2013 paper despite T83-27 in the 2014 prose and 118.8° E in the supplied input. Neither ship form has coordinates. Timing favours the west if both cores shared a location. Depth is inconclusive. T84-42 identifies three operations. Two have matching depths at T84-37. At G6.5 a sharp contact belongs to the box and possible redistribution remains unresolved. Snellius 174 has a bed with a plausible assignment but no independent date. Keep the mixed equivalents at 175 and 179 distinct.

The same [station audit](../../../data/audits/tambora-1815/marine/EVIDENCE.md#tandjung-sarokaja) traced TB-144/145 to Tandjung Sarokaja. The two F-5 units total 20 cm. This is a candidate minimum for preserved April fallout. We have yet to reconcile the earlier layers, the full set of land groups or the historical accounts. No input or fit changed.

## Next test

Which of TB141/142, TB-080, TB-093 and TB-108 can supply distinct local constraints on April fallout?

Start with [Table 1](https://link.springer.com/article/10.1007/s00445-013-0708-3/tables/1) and [Sigurdsson and Carey (1989)](https://doi.org/10.1007/BF01073515). Seek the keyed field sections and sample catalogue, including the original work at Rhode Island and Indonesian geological archives. Check what the distance origin was. TB-080 is listed at 44 km and lies about 37 km from the working vent. Resolve F-4 and F-5 separately. Test prior ash, water transport and flow deposits. Check overlaps with named historic localities and between paired samples. If records fail, trace Moressa and Bima in the April–May 1815 *Java Government Gazette* nos. 166 and 169 against the related ship narrative.

## Decision

Require a site-specific total or a justified bound based on local primary fall. Never add a phase twice. Revisit the marine assignment with a new deployment or sample ledger, the 12 November 1984 ship track, a core log or bed-specific evidence of origin and retention. The [design](../../../data/audits/tambora-1815/marine/PLAN.md) and [depth extension](../../../data/audits/tambora-1815/marine/DEPTH.md) are complete.

## Recovery

Run `python -m benchmarks.verify_sources --case tambora` including the [marine replay](../../../benchmarks/tambora_marine.py). The [edition record](../../../data/audits/tambora-1815/marine/REVIEW.md) identifies the scans needed for independent source checks.

Run `python -S -m benchmarks.wrapped_angular.tambora_effects` from a clean checkout for the 25 stored profiles and their inputs. Use `python -S -m benchmarks.wrapped_angular.tambora_account_review` to check 14 additional profiles, two reused fits and all matched contrasts. No fit is needed. [Recovery details](../../../data/audits/tambora-1815/legacy/README.md#model-and-replay) and [reading instructions](../../../data/sources/tambora-1815/README.md) distinguish the public evidence from separately licensed scans. Keep a future survey revision separate from the original input, historical trials and provisional comparisons.
