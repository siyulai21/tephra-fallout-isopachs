# Research plan for tephra fallout reconstruction

Adopted 17 December 2026 UTC. Revised 20 December under the [founder’s charter](CHARTER.md). Check the [mandatory startup override](../../AGENTS.md) before acting. The [agenda](README.md#choose-a-question) links current evidence and the [session brief](SESSION.md) records pending work.

A reader should be able to choose an eruption, identify the phases represented, trace its isopachs and bulk volume to individual observations, and tell where the result depends on preservation, missing beds or unsampled directions. Aim for primary fallout across all phases. Publish a narrower, clearly named target when necessary.

## Current orders

[PR #261](https://github.com/siyulai21/tephra-fallout-isopachs/pull/261) completed the cleanup. [#259](https://github.com/siyulai21/tephra-fallout-isopachs/issues/259) covers two delivered contributions.

1. **PR A implements [dispersed transport](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive).** Publish as an option. The frozen suite shows lower distal bias, higher pooled coverage and smaller extreme tails on the three named surveys. Both models missed all six extended synthetic totals. Keep the default pending independent evidence on broad deposits.
2. **PR B adds [Somma–Vesuvius 1631](../../eruptions/vesuvius-1631/README.md).** The 73 primary sites include 51 minima. Removing the lake bed shifts mapped volume by a third. Both transports undershoot all eight measured distal targets. Check the original logs and test the tail on independent data before adopting a different estimator.

The [distal baseline](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/comparisons/distal-tails/README.md) has 1,123 held records and 848 measured beds. Of the 823 measurements in the 33 surveys with paired curves, the direct map undershot 568 with mean signed log error −0.774. The last exponential slope increased underprediction to 601 and −2.052. Hunga and Sakurajima Satsuma lacked eligible training curves. Retain their direct forecasts in the full suite. Distinguish pointwise map error from predictive-interval coverage. The later Ecuador, Italy and St Vincent surveys are outside this frozen comparison.

## Expand worldwide coverage

The [catalogue](../../eruptions/README.md) grew from 31 to 38 fitted targets. Aniakchak 1931 T1 added a named unit in Alaska. Veiðivötn 1477 combines as many as 32 proximal layers. Hunga 2022 added Tonga, Novarupta 1912 covers three episodes and El Reventador 2002 added Ecuador. Vesuvius 1631 adds a second historical survey in Italy. [La Soufrière, St Vincent](../../eruptions/soufriere-st-vincent-2021/README.md) adds a Caribbean sequence with both cumulative and partial depths. [Cotopaxi](../../data/audits/cotopaxi/README.md) still needs a usable register or plate rights and position checks.

Seek primary observations in underrepresented regions through local-language archives, field logs and supplementary tables. Check aliases, age and scope before counting a new eruption. [Recover the observations](../NEW_ERUPTION.md), reconstruct independently, and publish the case in the catalogue and atlas. Track additional phases separately from geographic gains.

## Establish what the field observations measure

Reconcile stations, original units, contacts, detection limits, losses and survey timing. Separate components from intact totals and ambiguous packages. Show which defensible readings would change the conclusion. Look for planned routes, unsuccessful visits and reporting thresholds to distinguish prospective sampling from selection after seeing a map.

## Estimate whole deposits and their uncertainty

Test forecasts of cumulative sections withheld as geographic groups. Compare joint phase fields against totals alone and simpler layer trends. Use known deposits to challenge identifiability, wind shifts and unobserved broad tails. Preserve independent field tests for generalization. Test volume and footprint separately. Explain the physical basis of any constraint and quantify its effect on coverage and uncertainty.

## Carry evidence into published reconstructions

Trace consequential findings through source records, accepted inputs, methods, maps, validation, volume, catalogue and atlas. The [Fuji Speedway correction](../../data/audits/fuji-1707/speedway/README.md) completed the first publication milestone on 18 December. [Calbuco](https://github.com/siyulai21/tephra-fallout-isopachs/releases/tag/v0-legacy-docs-archive) separated restored limits from non-primary exclusions. Verify the next release from a reader’s perspective, including whether a disputed reading can be [challenged](../../CONTRIBUTING.md) without a model run.

## Decisions at review

At [strategy reviews](SESSION.md#session-cadence), weigh new regional coverage, model quality, uncertainty, cost and completed releases. Identify the conclusion changed, the remaining obstacle and the next test that can change a decision. Combine related work and close exhausted questions with explicit reopening conditions. Record progress with the affected evidence.
