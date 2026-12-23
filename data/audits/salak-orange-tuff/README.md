# Orange Tuff of West Java

**Published map, section and dating evidence.** Harpel and co-authors report 170 sites. Their published [Figure 5](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-data-sources-archive) supports 102 provisional thickness readings in the current interpretation. A printed marker is not a verified independent exposure. No thickness table from the original [USGS release](https://doi.org/10.5066/F7SJ1JJF) has been reconciled with this chart here. Completeness, site names, reworking, thickness limits and the vent location of a possible reconstruction remain open.

| Question | Evidence and result |
|---|---|
| Which marks might constrain thickness? | Two passes over the [published plate](../../sources/salak-orange-tuff/README.md) give [108 candidate entries](marks/README.md) in panel a. The working set has 69 point readings, 29 minima and four upper limits. Preserve the bounds. An isolated zero has no reported detection limit. |
| Can a second reader audit the decisions? | The [visual index](visual/README.md) links an unmarked plate, a numbered overlay and 156 details covering both panels. Keep the 48 lithic inscriptions separate from thickness. |
| Where are the sites? | [Registration tests](registration/README.md) favour the relief matches. Among 46 placed lithic marks, 32 have distinct partners in the set of 105 positioned panel-a markers within 75 m horizontally. Screened graticules give zero. Map symbols span hundreds of metres. A close pair does not establish site identity. |
| Do other sections supply new thicknesses? | [Five geothermal and engineering accounts](awibengkok/README.md) place the earlier pumice proposal near Cibeureum. The reported 13 m maximum is a soil design value. None of the three drill logs establishes an intact primary thickness. |
| When did this fall occur? | [Eight radiocarbon determinations](dates/README.md) restrict the age only under assumptions about stratigraphic order and the age of the dated material at burial. Treat the younger end of the often-quoted bracket as tentative. |

## Decisions before fitting

1. Start with [the ledgers](marks/localities.csv) and [visual records](visual/index.md). Recover the original tabular release if possible. Check USGS key `59cadabee4b017cf3140959e` and its data children, amendments and units. Compare rows by identity and source comments before using coordinates. Report unmatched table rows and plotted inscriptions in both directions. Site and table counts need not match.
2. Keep the unresolved A045/A046 centre and paired A061/A062 marks visible in any proposed edition. Check distinct exposures against common-site and omission alternatives. Never equate a maximum clast size with deposit thickness. Use field evidence independent of the calculated volume to assess a vent or alternative source.
3. Preserve conventional and calibrated ages separately. Assuming the conventional ± values are one standard deviation recovers the eight published endpoint pairs better than taking the printed 2σ literally. For the younger limit, an old piece of wood can predate the avalanche burying it. A fall older than the avalanche therefore need not predate the wood. Do not turn the two wood dates into a uniform age distribution.
4. Keep engineering units and descriptions of altered, transported or composite tuff separate until a logged interval can be assigned to a single primary fallout layer. A map of a thick layer can guide a search without supplying a measurement.

## Reproduce

From a clean checkout with the project dependencies, check the public observations, maps and calculations without downloading terrain or running a field model.

```sh
python -m benchmarks.pacific_salak_registration --verify
python -m benchmarks.pacific_salak_marks --verify
python -m benchmarks.pacific_salak_visual --verify
python -m benchmarks.pacific_salak_dates --verify
python -m benchmarks.pacific_salak_awibengkok --verify
python -m pytest -q tests/test_pacific_salak_*.py
```

For the independent elevation model and source PDF follow the [registration instructions](registration/README.md#reproduce). The [chronology](dates/README.md) gives full recalibration instructions with hashes for the four curve versions. Preserve original pixels and depth relations when checking additional sources.
