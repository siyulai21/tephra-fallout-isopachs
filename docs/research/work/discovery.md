# Where can a new survey challenge the current evidence base?

Reviewed 2026-12-14 UTC at `1f556dd8a558bb99d3c3dc19f8ed3ac86a24fc33`.

> The Cotopaxi appendix labels largest lithics. It cannot assign thicknesses by table order. If the field key is missing, look for an independent Alaska log or recheck sample identities with the relevant controls.

## Evidence

[Catalogue](../../../eruptions/README.md) · [Survey extent](../../../comparisons/survey-extent.md) · [Source workflow](../../NEW_ERUPTION.md) · [Existing source index](../../../data/inputs/README.md)

Look for localities with independent phase and thickness evidence, especially outside the most sampled directions. Use gaps as search priorities. Sparse coverage alone says little about bias. Before collecting a new survey, check synonyms, phases, existing leads and active work.

Two Alaskan archives illustrate how searching for measurements can overstate survey size. At [Veniaminof](../../../data/audits/veniaminof-holocene/README.md) 157 dimensional expressions yield only 38 bed or sequence reports at 28 coordinate pairs. Four reports explicitly name the same event without a qualifier. Seek original sections and independently dated contacts at Rapid Creek before correlating them. In the [Unalaska archive](../../../data/sources/unalaska-holocene/README.md) four chemical analyses point to two different beds depending on the identifier. The [spot audit](../../../data/audits/unalaska-holocene/identities/README.md) finds three repeated blocks. Verify mount and spot logs for 2016_2 and 2024_2 before using the disputed rows to assess a chemical match.

In the [southern Andes screen](../../../data/audits/andes-boom/README.md), 16,767 laboratory records yield just 174 distinct coordinate pairs within named event keys after qualification and proxy checks. Some retain serious location problems. Follow [Reclus R1](reclus.md) for a case with incompatible map areas, dates tied to different horizons and different core identifiers.

West Java now has a [separate Salak investigation](salak.md) and [map ledger](../../../data/audits/salak-orange-tuff/README.md). The [release metadata](https://api.datacite.org/dois/10.5066/F7SJ1JJF) describe original tables. Access to [ScienceBase item 59cadabee4b017cf3140959e](https://www.sciencebase.gov/catalog/item/59cadabee4b017cf3140959e) was blocked in December 2026. Reopen that search on a new catalogue listing, mirror, field citation or change of access.

## Next test

Check whether the original Cotopaxi field sheets connect the thickness readings for Layers 3 and 5 to named outcrops.

[Biass and Bonadonna (2011)](https://doi.org/10.1007/s00445-010-0404-5), pp. 74–75 and Appendix 2, give two leads on the same surveys. Table 9 lists **largest lithics** under 19 and 25 outcrop IDs, with 15 IDs in common. For example CP001 occurs in both, CP009 only in the first and CP002 only in the second. Check the full CP series against earlier publications, theses and field supplements. Figure 2 gives separate maps of thickness in cm. Inventory the annotated dots, contour labels and ambiguous associations on each panel independently. Do the identities, sampling directions and coordinate control support a crosswalk? A shared ID across layers can identify one section at different times. It cannot transfer a thickness between beds. Table order or equal counts cannot establish the map links.

## Decision

Admit a candidate survey to field audit when the event, location, measurement type and source identity are reconstructible. Document a useful negative search and the condition to reopen it. If only contours survive, keep a publication-level comparison separate from site observations. A fallback is to verify a disputed Alaskan sample against its source logs. For the Pink and Brown units at Half Cone in [DGGS PR 126](https://doi.org/10.14509/30839), check the [Alaska handover](alaska.md) and the three Anchor Point controls before beginning. Read the [original analysis](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3f162bee48d3b2b1f24b300d109f7b0a339529e/data/audits/half-cone-400-bp/anchor-point/PROTOCOL.md), [external sample check](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3f162bee48d3b2b1f24b300d109f7b0a339529e/data/audits/half-cone-400-bp/anchor-point/EXTERNAL.md) and [analytical standards](https://github.com/siyulai21/tephra-fallout-isopachs/blob/e3f162bee48d3b2b1f24b300d109f7b0a339529e/data/audits/half-cone-400-bp/anchor-point/STANDARDS.md) in order.

## Recovery

Run `python -m benchmarks.verify_sources --list` and check the [site evidence worksheet](../../../templates/SITE_EVIDENCE.md). A tractable result is a complete inventory of an archive's spreadsheet columns, coordinate system, survey overlap, source rights, number of candidate observations and the missing decision-critical field. Preserve public locators even when extraction is blocked.
