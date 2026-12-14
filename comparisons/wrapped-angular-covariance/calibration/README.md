# How much can we infer from a fallout survey?

**Good predictions at sampled positions can coexist with large errors in total volume.** Two synthetic deposits with identical measurements also have identical 0.5 and 2 cm footprints. Their bulk volumes are 33.57 and 72.84 km³. No estimator using just those measurements can be within a factor of 1.47 of both totals. The [construction and proof](historical/README.md#a-limit-that-no-estimator-can-overcome-from-the-same-sites) illustrate why this collection checks site predictions, footprints and volumes separately.

## Choose the relevant test

| Question | Evidence | Main limitation |
|---|---|---|
| Which code underlies the archived predictions? | [Historical source and direction ledger](lineage/) | Five of 29 reports match a reconstructed file set. No generating commit was recovered for that set. |
| Are held-out measurements separated from training? | [245 archived splits](field/) and [shared survey locations](overlap/) | Separation by distance cannot establish independent field histories. |
| What happens outside the training survey? | [Geographic predictions by position](extrapolation/), [distal misses by source and report](distal/), [Campanian source audit](campanian/), [Borshchevo wall](borshchevo/) and [paired outer holdouts](field/README.md#the-same-696-measured-beds) | Measured preserved beds form a selected subset of the deposit. |
| Do reported Calbuco limits matter to reconstruction? | [Six controlled fits](calbuco-2015/qualifiers/). Restoring eight signs shifted the median-map integral by −1.16%. | Smooth regional quartiles still conflict with seven signs. |
| Which Calbuco reports lost their inequality signs? | [Table S3 compared to 163 feed rows](calbuco-2015/) | The original reports alone cannot resolve disturbance, dates or preservation. |
| Could an omitted component explain the distal misses? | [One fraction shared by 25 Campanian records](component-fraction/) | A conditional sensitivity of one known fold. The physical fractions could differ by site. |
| Could averaging many sections explain one distal miss? | [Kostenki 14](kostenki/), [section locations](kostenki/spacing/) and [the full model](kostenki/unscreened/) | Assumes an arithmetic mean with fixed weights. The original excavation statistic needs confirmation. |
| How accurately can a map recover a known volume? | [Historical deposits](historical/) and [252 reconstructions of four analytic test deposits](synthetic/RESULTS.md) | The shapes are deliberate stress cases. Several share exactly the same sites and observations. |
| Could one coherent regional field match a known deposit? | [Angular, radial and prior constraints](representation/) | A minimum on a complete noiseless grid cannot establish recoverability from a survey or constrain its volume error. |
| Can a thin distal component be distinguished from a different one? | [Two-point limits on accuracy and coverage](identifiability/) | The bound depends on the specified alternative, scatter and reporting process. |
| How much can a survey design guarantee? | [Complete rings](identifiability/mixtures/minimax/), [individual sites](identifiability/mixtures/bearings/) and [a change in the thinning assumption](identifiability/mixtures/slopes/) | Guarantees need independent support for the reporting law and the physical restrictions. |
| Do candidate components survive the preliminary numerical screen? | [Joint event calculations](screen/), [distinct-site surveys](screen/tilt/) and [all 29 reference surveys](screen/field/) | The screen precedes likelihood approximation, posterior sampling and integration. |
| Which components have positive weight in the saved fit? | [Archived component lists](screen/occupancy/) and [geometry sensitivity](screen/geometry/) | Missing labels need not produce a substantial change in any chosen prediction. |
| What changes in local probabilities? | [Stored family weights](screen/variation/) and [latent thickness at five locations](screen/marginals/) | A large change in family weights can coexist with small differences at the chosen probes. |
| How precise are reported volume quantiles? | [Simulation uncertainty](monte-carlo/) and [fresh conditional simulation](monte-carlo/conditional/) | The calculation conditions on a particular fitted mixture and grid. |
| What happens when a synthetic instrument reaches its ceiling? | [Twelve paired comparisons](instrument/README.md), [simulation precision](instrument/UNCERTAINTY.md) and [replay](instrument/RECOVERY.md) | Correctly treating a known limit improves all twelve volume estimates here. Inner excess and distal loss can still cancel. |
| How precise are footprint comparisons? | [Contour integration checks](resolution/) | Errors measured on analytic footprints need not transfer to a fitted map. |

## Interpret the numbers

* **Preserved bed thickness.** In the [29-case reference edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4), 267 of 2,622 geographically held-out measurements lie beyond all their training radii. At these sites the observed bed exceeded the upper 95% predictive endpoint 55 times and fell below the lower endpoint four times. Three surveys account for 40 of those 55 high-side misses. This concentration and the omission of nondetections from measured-bed scores limit any general correction.
* **Bulk fallout volume.** The integral of pointwise median thickness and the median of coherent whole-field integrals are different estimates. The first is the primary point target here. Quantile intervals come from the second distribution. Baseline production intervals include ten of fourteen historical totals across twelve distinct networks. A candidate appeared to include eleven. [Independent fresh draws](monte-carlo/conditional/) place that extra target below its 2.5th percentile.
* **Numerical error.** A product of individual event probabilities can misstate how much joint probability is omitted at the first selection. Even a reliable bound on probability loss cannot control the mean of an unbounded functional. See the separate [Enco tail study](../enco-tail/) and [Pirehueico decomposition](../enco-tilt/pirehueico.md). Later simulation checks have different targets. In ten of 29 reference fits the sampling range for a reported upper endpoint extends by more than a factor of 1.2 on at least one side.

These comparisons neither replace eruption-specific source audits nor estimate the frequency of any failure in nature. Observation policy, geometry, missingness, model assumptions and numerical precision can all affect a reported volume.

## Reproduce and extend

The [run guide](RUNS.md) gives the source revisions, portable inputs, recovery commands and archive checks. Each study links its own protocol, calculations and machine-readable results. Use the [tested environment](../../../requirements-tested.txt). Keep benchmarks tied to their named catalogue edition when the current catalogue changes.

The [score reconstruction](SCORECHECK.md) reproduced 17,696 score entries across [the full release](synthetic/REPLAY.md). [Simulation uncertainty](monte-carlo/prospective/) leaves 33 of 252 inclusion decisions unresolved despite passing the stopping checks. The [protocol for future independent volume tests](BLIND.md) describes a separate challenge that needs new inputs and registration. The [pilot comparison](../volume-prior/README.md) is development evidence.

The historical deposits served in model development. The [analytic fields and scores](DESIGN.md) were fixed before their three-way comparison. Keep all numerical failures visible and compute contrasts on matching surveys. Treat a challenge used to choose or tune a model as development evidence in future comparisons.
