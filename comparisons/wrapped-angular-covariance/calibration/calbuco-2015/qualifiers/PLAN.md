# How much does restoring the original Calbuco inequality signs change the reconstructed fallout?

14 December 2026 UTC. Register before refitting. This is a retrospective observation study. We know the principal fit, [earlier sensitivities](../../../../../data/audits/calbuco-2015/SENSITIVITY.md), including the large change on taking two disputed 1 cm readings literally, and have inspected the original spreadsheets and some conflicts. No corrected survey has been fitted in this study. **Contains data supplied by UKRI.**

## Freeze the first question

Use the 205-site [combined two-pulse input](../../../../../data/inputs/calbuco-2015-two-pulses-observations.csv), SHA-256 `2ff3db38a8990ee30e47d4ffaf07261c30d164395f04deae9857fc4d2f75217b` at [479240bc](https://github.com/siyulai21/tephra-fallout-isopachs/tree/479240bc6a9e87ee67720184470edac6363d5cc6). [British Geological Survey accession 114389](../sources/) has an external source receipt at [0ef74165](https://github.com/siyulai21/tephra-fallout-isopachs/tree/0ef741655d4c8aaa22c4eac8b5e1ed29d64ee564/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources). Check original station identity, centimetres, scope, source values and local matches independently. Change only signed ones with a single numeric threshold. All input coordinates, order, error rules, vent and remaining observations stay fixed. No sign is inferred from a model residual.

The first design (SHA-256 `613ef3dd37c2de5728c5e1a407106d65695e00597f6a751b775e859d43c3d740`) was fixed before any new fits. This edition changes its source pointer and adds this disclosure before those fits. Keep the original workbooks outside the repository. All rows, experiments and decisions below are unchanged.

| Source rows in Table S3 | Station labels | Reported relation in cm |
|---|---|---|
| 19, 21, 22, 32 | Cz.17, Cz.19, Cz.n.a.1, CAL022 | <1, <0.01, <0.01, <0.05 |
| 11, 23, 48, 53 | Cz.9, Cz.n.a.2, CAL039, CAL044 | >3, >1, >1.5, >1 |
| 20, 27 | Cz.18, CAL002 | <1, <1, both outside the principal fit |

For a continuous reading, a strict and a non-strict bound have the same likelihood. A report below a level does not necessarily mean absence of ash. A dimensional lower bound might reflect preservation or sampling rather than instrumental clipping. Treat each as a bound **on the noisy log reading** for this experiment. These are explicitly conditional likelihoods, without a model of selective reporting or disturbance. Do not replace missing evidence with an inequality.

| Case | Change from the 205-site fit | Exact | Upper | Lower | Interval |
|---|---|---:|---:|---:|---:|
| inherited | Original numerical input | 145 | 0 | 0 | 60 |
| upper | Restore only the four accepted < signs | 141 | 4 | 0 | 60 |
| lower | Restore only the four accepted > signs | 141 | 0 | 4 | 60 |
| signed | Restore all eight | 137 | 4 | 4 | 60 |
| extra | As signed, plus two excluded <1 reports | 137 | 6 | 4 | 60 |
| extra-public | As extra, with four > readings evaluated at their thresholds | 141 | 6 | 0 | 60 |

The public rule fits reported minima at their stated values. Therefore **upper** is also the numerical result of fitting all eight under that rule. Prove equality of the geometry and numerical likelihood arrays before reusing a result. Verify **extra-public** likewise. Do not import a legacy score label as an event type. Work with the true masks and actual lower and upper endpoints throughout. Use the original 207-point variant taking both disputed measurements as 1 cm only as a historical comparison.

Leave CAL028–030, CAL052, the factor-of-ten ambiguity at CAL093, preserved versus original depths and the provenance of possibly disturbed beds untouched here. Their effects require a separate source-driven design. Keep the two archives and every disagreement visible. This experiment cannot choose a principal edition.

## Analysis and decision

Use the fixed installed-source equivalent of the original Git revision above, wrapped covariance, WGS84, default survey continuation, power 12, one arithmetic thread and the accelerated backend. Verify the resolved continuation for all cases, stopping on a mismatch with the historical `crosswind-polar` setting. Use the regional model without a local addition. Hold its hyperparameters and screening rules fixed across variants. Supply lower-only events directly to the joint model for this experimental branch. The catalogue, public solver and provenance policy remain unchanged.

* **Primary** report the percent change of the global integral of the pointwise median field, signed versus inherited. Also report both main effects and the interaction $\log V_{signed}-\log V_{upper}-\log V_{lower}+\log V_{inherited}$. Use upper versus signed and extra-public versus extra to isolate the current threshold convention on fixed observations. Compare extra versus signed for adding the two excluded sites. A difference of at least 10% in either direction triggers a priority review of that contrast, a descriptive threshold only. Preserve smaller effects and any changes of sign.
* **Spatial** retain the pointwise quartile-map integrals, median volumes by annulus and the [existing 11 site and three ray checks](../../../../../benchmarks/andes_calbuco_sensitivity.py), together with predictions at all ten signed sites. As before use the farthest sampled exceedance from 0 to 1,500 km every 5 km along each bearing. Mark an absent crossing or a boundary hit. These diagnostics are about an extrapolated surface. They are neither a posterior interval for total volume nor a validation set.
* **Verification** compare the inherited run to all three archived map integrals, requiring relative agreement to $10^{-5}$, and check the original site medians and ray endpoints. Require finite positive ordered outputs, regional and integration gates, and save the actual statistics. For all retained data completions check exact readings and both endpoints of every bounded entry to $10^{-10}$ in log cm. Test manufactured upper, lower, interval and mixed cases independently against Gaussian probabilities. For any contrast meeting the priority threshold, repeat its endpoints at power 13 before giving it a stable direction. Flag a sign change or a change above one percentage point. These checks do not bound the effects of model screening.
* Keep versioned per-fit inputs, settings, hashes and results so that another authorized session can resume at a completed case. Expose any failures with their scope. A case failing a guard stays unresolved. Independently recompute the contrast arithmetic and verify the source roster before releasing. State the role of the known 239° gap when interpreting any result.
