# Research priorities and recovery

The catalogue estimates the bulk volume and distribution of particular fallout units. A stable integral can still depend on the wrong phase, a misidentified site or an implausible prediction in an unsampled sector. Start with the question most likely to change the scientific interpretation.

## Recover the current state

For work in progress, start with the [handover and run checks](CONTINUITY.md). They distinguish a finished calculation from a verified result and describe how to rejoin a long experiment after a session ends.

Check the branch and uncommitted work with `git status --short --branch`. Read [the project instructions](../../AGENTS.md), open reviews and the latest case audit before taking over a task. From a clean checkout on CPython 3.12, the reference environment and initial checks are

```sh
python -m pip install -c requirements-tested.txt '.[test]'
python -m benchmarks.research_status
python -m benchmarks.verify_sources --list
```

The [status command](../../benchmarks/research_status.py) connects the registry to field and map receipts. Use `--json` for exact engine and input digests and `--verify` to hash the listed artifacts. An inconsistent packet is a repair task. An intact packet may still have scientific warnings. Preserve these in the case and report them even if the reproducibility checks pass. The status command does not recompute the model or certify the evidence. Run the [full checks](../../benchmarks/README.md) before release.

For a case, run `python -m benchmarks.verify_sources --case SLUG` and `python -m benchmarks.wrapped_angular.verify --case SLUG`. In a fresh experiment directory, `tephra-isopachs fit SLUG --output results/STUDY/SLUG --resume` can reuse a complete compatible packet. An interruption during one fit may require repeating that fit. Keep other studies and earlier editions in separate locations. A checkout on a different machine needs the recorded inputs, code and run settings. Treat a local scratch directory as expendable.

## Investigations to resolve

These questions arose from the [29-case edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). Update this list when a result changes the next experiment. Put detailed evidence and results with the case or comparison.

| Priority | Why it matters | Next discriminating test |
|---|---|---|
| [Enco volume uncertainty](../../eruptions/mocho-enco/README.md) | Both proposed changes reduce the chance of exceeding 10,000 km³. Even the [full marginal tails](../../comparisons/wrapped-angular-covariance/enco-rearrangement/README.md) leave both bounds across the 2.5% criterion at 100 km³. | Tighten the spatial bounds and use dependence between locations. Check both constructions on manufactured fields with a known volume distribution before applying them to unobserved sectors. |
| [Physical support of the model](../../comparisons/wrapped-angular-covariance/enco-radial-prior/README.md) | Before fitting, one group of transport shapes alone gives an Earth-volume exceedance probability of at least 1/192. [Enco and Pirehueico](../../comparisons/wrapped-angular-covariance/enco-tilt/README.md) and [Pollena](../../comparisons/wrapped-angular-covariance/enco-pollena/README.md) agree on the order of three model expectations after fitting. | Verify whether a common change to the prior can separate volume from dispersal direction. Compare [both registered revisions](../../comparisons/wrapped-angular-covariance/transport-normalization/design.md) on all fixed surveys and [known targets](../../comparisons/wrapped-angular-covariance/calibration/representation/PLAN.md) before considering a replacement. |
| [Tambora 1815](../../eruptions/tambora/README.md) | The supplied points lack a registered field audit. The source compilation includes historical accounts and sediment cores with different measurement conventions. | Crosswalk every location to [Kandlbauer and Sparks, Table 1](https://doi.org/10.1016/j.jvolgeores.2014.08.020), original accounts, cruise positions and stratigraphy. Separate qualitative ash reports, measurements, equivalent depths and minimum recoveries. |
| [Mount St. Helens 1980](../../eruptions/mount-st-helens-1980/README.md) | [PP 1250 reinspection](../../data/audits/mount-st-helens-1980/reinspection/VOLUME-CHECK.md) eliminates a large unsupported peak but misses the axial beds, distal holdouts and Ritzville transect. Omitting the two western records now changes the integral by about 1%. | Test [partial bed reporting](../../comparisons/wrapped-angular-covariance/partial-exposure/PLAN.md) and [which spatial variation belongs to fallout](../../comparisons/wrapped-angular-covariance/field-identity/design.md). Trace remaining [unresolved stations](../../data/audits/mount-st-helens-1980/reinspection/SEARCH.md). |
| [Forecast calibration](../../comparisons/wrapped-angular-covariance/calibration/DESIGN.md) | [Beyond training radii](../../comparisons/wrapped-angular-covariance/calibration/extrapolation/README.md), many measured distal beds exceed their upper predictions. The [paired field tests](../../comparisons/wrapped-angular-covariance/calibration/field/README.md) also depend on grouping. | Keep the prospective challenge fixed. Evaluate known truths separately by design and shape. Recheck consequential small contour differences using [the independent integration study](../../comparisons/wrapped-angular-covariance/calibration/resolution/README.md). |
| [Numerical selection](../../comparisons/wrapped-angular-covariance/calibration/screen/README.md) | [Joint event probabilities](../../comparisons/wrapped-angular-covariance/calibration/screen/field/README.md) put first-stage losses above 20 ppm on three historical surveys. The [206-site Mount St. Helens check](../../comparisons/wrapped-angular-covariance/field-identity/helens/README.md) finds a detectable difference in final weights. | Trace the separate contributions of the first screen, bounded-event integration and sampling. Check [analytical brackets](../../comparisons/wrapped-angular-covariance/calibration/screen/BRACKETS.md) and assess [solver changes](../../comparisons/wrapped-angular-covariance/enco-quantiles/integration.md) independently of physical assumptions. |
| Independent surveys | Repeated publications of one field network do little to test transfer. | Reconcile the station networks for Calbuco 2015 and La Palma 2021, then pursue individual Fuji units in Japanese field records. Check units, coordinates and overlap before counting new sites. |
| [Crater Peak 1992](../../data/audits/spurr-1992/README.md) | All three episodes have gaps exceeding 300° in surveyed directions. Even at zero buffer they lack support for nested four-by-three validation. | Compare [the fixed model on eligible outer complements](../../data/audits/spurr-1992/FORECAST-PLAN.md) with the June single-location test. Distinguish along-track forecasts from uncertainty off the survey. |

Use [survey extent](../../comparisons/survey-extent.md) to choose directions for additional searches. A high fraction beyond the hull motivates a field question. It cannot identify a bad estimate by itself. In the reference edition, the difference between material outside the hull and beyond the last site is particularly large at Hudson and Mount St. Helens. Search flanks and neighbouring basins as well as the dispersal axis.

## Leave a testable record

- **Field research** owns the source ledger and coverage review. Preserve citations, native units, page or cell locators, stable site identifiers, duplicates, conversions, explicit exclusions, search dates and the unresolved observation that would change a decision. [Field checklist](../NEW_ERUPTION.md)
- **Inference** owns model assumptions, numerical tests and alternative fits. Record the immutable development edition, proposed changes and intended comparisons before fitting. Document any later change to that plan.
- **Validation** independently checks disputed readings, survey overlap, fitted versus reported event types, held-out sites and physical plausibility. Save counterexamples and null results. An analyst who knows a benchmark's outcomes should label it as development evidence.
- **Publication** reconciles these records and owns shared files. Review the figures and package, run the [publication checks](../maintenance/README.md), preserve the previous revision and link the decision to its evidence. Record the next scientific question and any incomplete runs before changing scope.

When access to a source fails, preserve its public catalogue entry, what is missing and why it could change the result. Continue independent work. Record recoverable evidence in version control. Do not depend on a chat transcript, a particular computer, credentials or an unattended process for the next review.
