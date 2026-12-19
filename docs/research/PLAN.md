# Research plan for tephra fallout reconstruction

Adopted 17 December 2026 UTC. Revised 19 December under the [founder’s charter](CHARTER.md). Check the [mandatory startup override](../../AGENTS.md) before acting. The [agenda](README.md#choose-a-question) links current evidence and the [session brief](SESSION.md) records pending work.

A reader should be able to choose an eruption, identify the phases represented, trace its isopachs and bulk volume to individual observations, and tell where the result depends on preservation, missing beds or unsampled directions. Aim for primary fallout across all phases. Publish a narrower, clearly named target when necessary.

## Current orders

Finish the single repository cleanup PR for [#258](https://github.com/siyulai21/tephra-fallout-isopachs/issues/258) before new research. Include `Closes #258` in its body. After it merges, execute [#259](https://github.com/siyulai21/tephra-fallout-isopachs/issues/259) in order, with no diagnostic-only PRs.

1. **PR A must improve the model in `src/`.** Benchmark the change on the frozen 35-eruption holdout suite. Demonstrate a measurable reduction in distal underprediction bias, elimination of unphysical upper-tail explosion and no loss of 95% coverage. Keep matched splits and report failures, per-survey results and pooled denominators. Test physically broad deposits as well as extreme tails.
2. **PR B must add one major explosive eruption** outside North America, Japan and Iceland with at least 50 primary thickness observations. Verify the event, site identities and primary attribution. Publish the reconstruction, validation and qualifications. After PR A merges, include `Closes #259` in PR B.

The [distal baseline](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/comparisons/distal-tails/README.md) has 1,123 held records and 848 measured beds. Of the 823 measurements in the 33 surveys with paired curves, the direct map undershot 568 with mean signed log error −0.774. The last exponential slope increased underprediction to 601 and −2.052. Hunga and Sakurajima Satsuma lacked eligible training curves. Retain their direct forecasts in the full suite. Distinguish pointwise map error from predictive-interval coverage. The later Ecuador survey is outside this frozen comparison.

## Expand worldwide coverage

The [catalogue](../../eruptions/README.md) grew from 31 to 36 fitted targets. Aniakchak 1931 T1 added a named unit in Alaska. Veiðivötn 1477 combines as many as 32 proximal layers. Hunga 2022 added Tonga, Novarupta 1912 covers three episodes and El Reventador 2002 added Ecuador. [Cotopaxi](../../data/audits/cotopaxi/README.md) still needs a usable register or plate rights and position checks.

Seek primary observations in underrepresented regions through local-language archives, field logs and supplementary tables. Check aliases, age and scope before counting a new eruption. [Recover the observations](../NEW_ERUPTION.md), reconstruct independently, and publish the case in the catalogue and atlas. Track additional phases separately from geographic gains.

## Establish what the field observations measure

Reconcile stations, original units, contacts, detection limits, losses and survey timing. Separate components from intact totals and ambiguous packages. Show which defensible readings would change the conclusion. Look for planned routes, unsuccessful visits and reporting thresholds to distinguish prospective sampling from selection after seeing a map.

## Estimate whole deposits and their uncertainty

Test forecasts of cumulative sections withheld as geographic groups. Compare joint phase fields against totals alone and simpler layer trends. Use known deposits to challenge identifiability, wind shifts and unobserved broad tails. Preserve independent field tests for generalization. Test volume and footprint separately. Explain the physical basis of any constraint and quantify its effect on coverage and uncertainty.

## Carry evidence into published reconstructions

Trace consequential findings through source records, accepted inputs, methods, maps, validation, volume, catalogue and atlas. The [Fuji Speedway correction](../../data/audits/fuji-1707/speedway/README.md) completed the first publication milestone on 18 December. [Calbuco](work/andes.md#decision) separated restored limits from non-primary exclusions. Verify the next release from a reader’s perspective, including whether a disputed reading can be [challenged](../../CONTRIBUTING.md) without a model run.

## Decisions at review

At [strategy reviews](SESSION.md#session-cadence), weigh new regional coverage, model quality, uncertainty, cost and completed releases. Identify the conclusion changed, the remaining obstacle and the next test that can change a decision. Combine related work and close exhausted questions with explicit reopening conditions. Record progress with the affected evidence.
