# Where can a new survey challenge the current evidence base?

Reviewed 2026-12-14 UTC at `2b49083febed30c7c5a6fc5328c50e403ad292ab`.

## Evidence

[Catalogue](../../../eruptions/README.md) · [Survey extent](../../../comparisons/survey-extent.md) · [Source workflow](../../NEW_ERUPTION.md) · [Existing source index](../../../data/inputs/README.md)

Look for localities with independent phase and thickness evidence, especially outside the most sampled directions. Use gaps as search priorities. Sparse coverage alone says little about bias. Before collecting a new survey, check synonyms, phases, existing leads and active work.

Two Alaskan archives illustrate how searching for measurements can overstate survey size. At [Veniaminof](../../../data/audits/veniaminof-holocene/README.md) 157 dimensional expressions yield only 38 bed or sequence reports at 28 coordinate pairs. Four reports explicitly name the same event without a qualifier. Seek original sections and independently dated contacts at Rapid Creek before correlating them. In the [Unalaska archive](../../../data/sources/unalaska-holocene/README.md) four chemical analyses point to two different beds depending on the identifier. The [spot audit](../../../data/audits/unalaska-holocene/identities/README.md) finds three repeated blocks. Verify mount and spot logs for 2016_2 and 2024_2 before using the disputed rows to assess a chemical match.

## Next test

Locate the original West Java Orange Tuff station table and test whether it contains site thicknesses.

[Harpel et al. (2018)](https://doi.org/10.5066/F7SJ1JJF) describe site thicknesses and maximum lithic sizes separately from contour areas in the [release metadata](https://api.datacite.org/dois/10.5066/F7SJ1JJF). Station identifiers, coordinates, units and qualifications remain unverified. A request for [ScienceBase item 59cadabee4b017cf3140959e](https://www.sciencebase.gov/catalog/item/59cadabee4b017cf3140959e) was blocked in December 2026. Check current USGS catalogue file listings and permitted mirrors. Search Indonesian locality names and cited field records. A second lead is [Biass and Bonadonna (2011)](https://doi.org/10.1007/s00445-010-0404-5) on Cotopaxi layers 3 and 5. Table 9 reports maximum lithics. It cannot substitute for thickness. Seek original logs before Fig. 2.

## Decision

Admit a candidate survey to field audit when the event, location, measurement type and source identity are reconstructible. Document a useful negative search and the condition to reopen it. If only contours survive, keep a publication-level comparison separate from site observations. Switch to another lead such as the Pink and Brown units at Half Cone in [DGGS PR 126](https://doi.org/10.14509/30839).

## Recovery

Run `python -m benchmarks.verify_sources --list` and check the [site evidence worksheet](../../../templates/SITE_EVIDENCE.md). A tractable result is a complete inventory of an archive's spreadsheet columns, coordinate system, survey overlap, source rights, number of candidate observations and the missing decision-critical field. Preserve public locators even when extraction is blocked.
