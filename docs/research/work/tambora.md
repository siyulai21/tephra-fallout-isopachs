# Which 1815 Tambora depths represent fallout at identifiable sites?

Reviewed 2026-12-14 UTC at `0410624460a645d9ec723548c8d86e5e3dfd5b5b`.

> The five land groups cannot share a distance origin under ordinary rounding. Seek a station register for TB-080 and TB141/142. Compare two separate northwest trench records before using either to constrain April fallout.

## Evidence

[Released survey](../../../eruptions/tambora/README.md) · [Page readings](../../../data/sources/tambora-1815/historical.csv) · [Source identities](../../../data/sources/tambora-1815/source-register.csv) · [Crosswalk](../../../data/audits/tambora-1815/supplied-crosswalk.csv) · [Decisions](../../../data/audits/tambora-1815/decisions.csv) · [Station evidence](../../../data/audits/tambora-1815/snellius.csv) · [Effects](../../../data/audits/tambora-1815/legacy/README.md)

The 26 original point values remain provisional. A secondary compilation explains the row order, with discrepancies in two coordinates and one non-detection. An independent station reading supports latitude 7°49.5′ S at Snellius 167. The four marine equivalents change the median-map integral by 12.62 km³ in one fixed comparison, 69% of it beyond sampling range. None of the 25 scenarios is an adopted correction. In [16 historical comparisons](../../../data/audits/tambora-1815/accounts/README.md) omitting the foot of Tambora and Batavia always lowered the integral, together by at most 1.51%. Omitting the foot alone lowered the vent median by 27–33%. The later Bima report raised the integral by about 8% compared with the compiled 10 cm. No model choice identifies the correct account.

On 17 December 2026 UTC the [marine comparison](../../../data/audits/tambora-1815/marine/README.md) starting at `d58405d997cc4577d3ee34569b709ee93193eb9b` recovered **T84-27 at 117.8° E** in the 2013 paper despite T83-27 in the 2014 prose and 118.8° E in the supplied input. Neither ship form has coordinates. Timing favours the west if both cores shared a location. Depth is inconclusive. T84-42 identifies three operations. Two have matching depths at T84-37. At G6.5 a sharp contact belongs to the box and possible redistribution remains unresolved. Snellius 174 has a bed with a plausible assignment but no independent date. Keep the mixed equivalents at 175 and 179 distinct.

The same [station audit](../../../data/audits/tambora-1815/marine/EVIDENCE.md#tandjung-sarokaja) traced TB-144/145 to Tandjung Sarokaja. The two F-5 units total 20 cm. This is a candidate minimum for preserved April fallout. We have yet to reconcile the earlier layers or the historical accounts. No input or fit changed.

On 17 December 2026 UTC the [five-group audit](../../../data/audits/tambora-1815/land/README.md) at `3394afdd9f14391a1218ef4d323dbb68e6ddbf32` found **no additional complete land total**. With WGS84 and ordinary rounding the best possible worst distance discrepancy is 2.635–2.647 km, even with the origin anywhere. Only omitting TB-080 permits the remaining four to agree. Both satellite editions show water across the TB141/142 rounding square and some land at TB-108. [Modern geography](../../../data/audits/tambora-1815/land/GEOGRAPHY.md) cannot reconstruct earlier shores. This result leaves the supplied survey, the historical accounts and their sensitivity studies unchanged.

## Next test

Which contacts and sites, if any, are shared by Museum Gully line 1 and T7S1 at Situs Tambora?

The [two trench records](../../../data/audits/tambora-1815/land/README.md#two-measured-sections-worth-following) give a 44 cm vertical interval attributed to F1–F4 and 24 cm of named beds. Seek survey ties, profiles and correlation of basal ash and upper pumice beneath the first current. Keep timing, reworking and missing phases open. A common elevation proves little.

Reopen the four unresolved groups with new evidence such as the NGS 3390-86 field register, an accession list, the 1992 dispersal chapter or original coordinates and distance conventions. Check distinct points against named historic localities. Without new field material, trace Moressa and Bima in the April–May 1815 *Java Government Gazette* nos. 166 and 169 against the related ship narrative.

## Decision

Require a site-specific total or a justified bound based on local primary fall. Never add a phase twice. Revisit the marine assignment with a new deployment or sample ledger, the 12 November 1984 ship track, a core log or bed-specific evidence of origin and retention. The [design](../../../data/audits/tambora-1815/marine/PLAN.md) and [depth extension](../../../data/audits/tambora-1815/marine/DEPTH.md) are complete.

## Recovery

Run `python -m benchmarks.verify_sources --case tambora` for the [marine](../../../benchmarks/tambora_marine.py) and [land](../../../benchmarks/tambora_land.py) replays with the existing evidence and sensitivity checks. The [marine](../../../data/audits/tambora-1815/marine/REVIEW.md) and [land](../../../data/audits/tambora-1815/land/REVIEW.md) records identify the sources for independent checks.

Run `python -S -m benchmarks.wrapped_angular.tambora_effects` from a clean checkout for the 25 stored profiles and their inputs. Use `python -S -m benchmarks.wrapped_angular.tambora_account_review` to check 14 additional profiles, two reused fits and all matched contrasts. No fit is needed. [Recovery details](../../../data/audits/tambora-1815/legacy/README.md#model-and-replay) and [reading instructions](../../../data/sources/tambora-1815/README.md) distinguish the public evidence from separately licensed scans. Keep a future survey revision separate from the original input, historical trials and provisional comparisons.
