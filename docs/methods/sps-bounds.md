# Censored thickness and complete sections in SPS

This research option fits the **final segmented fields** for either an accepted survey or a disjoint phase model. It supersedes the [earlier geometry experiment](https://github.com/siyulai21/tephra-fallout-isopachs/blob/34cdec9b3b91e015a6ecc6bc4e76ab6ef2532585/docs/methods/named-reach.md). Publication defaults remain unchanged. Test this procedure against independently sampled distal sections before considering promotion.

## What a thickness can constrain

A reported minimum L contributes the negative log probability of observing thickness at least L. With predicted log thickness μ and log scatter σ, this is −log Φ((μ − log L)/σ). We use the existing SPS scatter, the quadrature sum of log 2 and any documented input log SD. The score still encourages slightly more thickness at the threshold and vanishes far above it. An upper limit uses the opposite tail and a range uses the probability between both endpoints. A point uses robust log loss. These are composite scores with a shared weight per location. They do not identify how much material was eroded.

The **single field** retains the survey's accepted target and qualifiers. A finite observation constrains that target. In the **joint model**, [section reduction](../../src/empirical_isopach/core/sections.py) first adds disjoint local endpoints in centimetres. A partial log has no upper endpoint for the stack. A complete log containing a lower-only bed may also lack a finite upper endpoint. Certain packages, possible assignments, structural inequalities and shared visits retain the [joint operators](joint-sps.md). An unresolved total can only cap a subtotal if no residual field is supported. A fully represented partial package already supplies its own constraint.

For a finite ceiling U, form a budget B from the sum of all positive components, including any unassigned field. For each disjoint, directly resolved package replace its contribution to B by the larger of its prediction and its measured lower endpoint. Thus if 8 cm of A accompanies 2 cm of unidentified ash, predicting only 5 cm of A cannot free another 3 cm for other phases. Reserve a pooled package once. An unidentified bed supplies no invented label. Only the ordinary sum is mapped.

Add half the squared positive part of (log B − log U)/σ − 1. This supplements the ordinary score beyond one scatter unit. Check the **entire** positive overrun, starting at U, on the rebuilt maps. Its weighted sum of squares in standardized log units cannot increase per fit. If necessary, solve for the smallest common downward shift of log thickness within one doubling. This preserves phase fractions. It is an aggregate constraint. Individual sites can still run high or get worse. No point clipping, zeros for missing phases or observation-specific map corrections are used.

## Geometry and failure handling

- Start with the existing SPS empirical templates, including the threshold start for minima and any conditional positive-excess seeds. This is conditional inference. The starting shapes, seed eligibility and original volume reference still depend on the initializer. Only the update uses the censored model. It cannot create a missing component.
- Estimate one log amount and five reach terms per field jointly on each training set. Use constant, sine and cosine through order two, with the existing reach scales. Multiply by 2r/(r + median positive training radius of that field). Near-vent deformation therefore diminishes continuously. Shift log radius odds on the finite Earth with smooth saturation at log 4. A unit Gaussian penalty regularizes coefficients, including a 0.25 log-unit amount scale. The local volume derivative approximates isotropic dilation at the median. Recompute actual volumes and scores for acceptance.
- Try a full, half and quarter step, then full and half amount-only changes. A changed geometry needs a new supported anchor. A minimum cannot certify the thin side of any new rank. When all observations are minima, retain the conditional starting geometry and curve. Only a regularized scale can change. Those volumes are especially prior dependent.
- Reject nonmonotone radial coordinates, loss of the entire displayed contour family, any component volume outside 0.5–2 times its starting value, or no net gain including penalties. Separately retain the original soft joint volume prior. Reject new topology or bend failures at each component's displayed levels and 0.1, 0.25 and 0.5 cm probes. Inspect the sums separately. Retain the baseline when no trial qualifies.

## Development check

At catalogue revision [9098b1f](https://github.com/siyulai21/tephra-fallout-isopachs/tree/9098b1f11e5002f12ca412d27b7cadce8c0d9801), 71 accepted surveys had 7,126 rows including 2,640 minima. All 44 published joint interpretations were included. These comparisons use the original segmented SPS controls on common grids. They are exploratory. The first penalty and reach designs were revised after inspecting development errors and unstable volumes. An unconstrained trial produced more than tenfold single-field volume increases at Fuji and El Chichón.

Mean absolute natural-log distance to the held-out observation or interval is shown below. Training-only fits used 161 radii and 240 bearings. The four spatial blocks and outer radial quarter overlap across designs. Eligibility includes failed fits and unrepresented packages. Scores use available pairs.

| Target | Spatial blocks, paired / eligible | Original → trial | Distal, paired / eligible | Original → trial |
|---|---:|---:|---:|---:|
| Measured survey | 3,537 / 3,566 | 0.9226 → 0.9142 | 1,000 / 1,029 | 1.3511 → 1.3220 |
| Measured section | 1,936 / 2,071 | 1.0054 → 0.9577 | 673 / 673 | 1.8119 → 1.8132 |
| Measured package | 4,376 / 5,118 | 0.8559 → 0.8278 | 761 / 828 | 0.7183 → 0.7043 |
| Survey minimum | 2,637 / 2,640 | 0.5227 → 0.4240 | 422 / 422 | 0.9375 → 0.7522 |

Removing Ilopango still improved measured block scores by 0.0087, 0.0251 and 0.0198 respectively. However, distal section error then increased by 0.0084. Held-out survey upper-limit error rose from 0.1741 to 0.1977 in blocks and 0.1290 to 0.1471 distally. Do not interpret a gain on lower bounds as better calibration of both tails.

Full fits used 289 radii and 480 bearings with the published reference for the joint prior. Of 2,534 finite complete sections, predictions above five times the ceiling fell from 80 to 68. At Ilopango, SM1-P116 and SM1-P118 still give 1.48 and 3.62 cm against 0.2–0.3 and 0.35 cm. These are unresolved conflicts. The 71 single and 155 component fields had 1,696 reviewed contours enclosing the vent. Two sharp 2% outward turns persisted at Askja D (16 cm) and Millennium unassigned (4 cm). The largest relative discrepancy between independent quadrature and component volume was below 0.000004.

## Use

With the repository on the Python path, load the accepted or reported observations and the phase table independently. For holdouts subset the table **before** preparing any model. Use the same [scenario](../../src/empirical_isopach/joint_sps/surveys.py) for both joint arms.

```python
from empirical_isopach.joint_sps import bounds, fit, templates

survey, decision = bounds.fit_survey(observations, latitude)
joint, decision = bounds.fit_joint(table, **scenario)
# To compare a previously prepared joint baseline with the same fixed prior
prepared = templates.prepare(table, resolution=(289, 480), **scenario)
baseline = fit.assemble(table, *prepared, published_km3=full_data_reference)[1]
trial, decision = bounds.refine(baseline, table, prepared[0])
```

The convenience functions can return no map if support is insufficient. Use the returned model's log_total, grids and volumes so that calibration offsets are included. The comparison kit attached to the research session provides per-case scores, screen results and the replay driver.
