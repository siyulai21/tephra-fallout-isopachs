# Aniakchak 1931 T1 · signed pre-fit study

14 December 2026 UTC. Field interpretation and numerical comparison fixed before any T1 model run. The two readers had already examined the mapped depths. The existing isopachs, estimated volumes, historical accounts, and the explicit statements about where the bed disappeared are known. This is a development study. No comparison here is blind validation against a true volume.

**Question.** How much of the reconstructed opening fall's volume and northward concentration depends on the vent, the six incomplete beds, incomplete correlations and station repairs? An apparent near-source peak might depend on a few positions relative to the adopted vent. Conversely, an event-specific vent may matter little if the broad signal is carried by many complete sections. A generic caldera location tests a much larger displacement than the competing estimates of Main Crater.

[Input signatures](sensitivity.csv) · [Numerical plan](plan.csv) · [Fixed validation masks](validation-masks.csv) · [Evidence receipt](provenance.json) · [Implementation](../../../benchmarks/aniakchak_1931_study.py) · [SHA-256 manifest](prefit.sha256)

## Fixed target and choices

Estimate the bulk thickness field of T1 identified in Nicholson (2003), Fig. 10 and Appendix A. Keep T2, undivided historical ash, reworked tephra and unquantified non-detections outside the likelihood. Keep 24 single readings, seven positive intervals, and six author-identified incomplete readings. Preserve interval likelihoods. The current fitting policy puts numerical point observations at the six mapped minima and records their status. Those points can understate the unit. At site 62 the local log spans 0–2 cm. The mapped 1 cm is a representative statistic underlined as an incomplete unit. It cannot bound every local section. Evaluate the registered exclusion even if the baseline appears satisfactory.

* Principal reported SHA-256 `782780f98ecfab66a33efd7dd0309d2a711219622252a3ad1310837832ce1444`
* Principal fitting SHA-256 `69bab496f43c9160735d64292ce56d1470679de5419417c392bc6d983209f73a`
* Numerical baseline at revision `0f20414ae0278eb5edabbf73bef25822268ccfd5` with wrapped engine `e2399f0abcd2bcd45245d4300982388064181bbe76b684daf71116da03cc3916`. Use its all-bearing wrapped likelihood, priors, mode rule and inference budget unchanged. Use the reference backend for direct replay. Carry any accelerated arithmetic as a separate named run with the same backend across its contrasts. A new engine identity needs documentation of changes and its own results. Keep outputs separate from the baseline.

The manifest covers the field transcription, evidence, design and study code. Preserve the version-control revision that first registers this document and manifest before executing the experiment. Any corrections after viewing results require a separate change record.

## Matched contrasts

There are 17 distinct inputs including the baseline and one common-mode control. Change only the listed choice in each experiment. Report every attempted comparison, including incomplete jobs and failures. Complete the first tier before prioritizing any second-tier run on its scientific merits. Do not use the results to select a preferred station list or a better-fitting coordinate.

| Run | Changed assumption |
| --- | --- |
| `principal` | All 37 rows at the coordinate-wise median of the four inversions in [vent.json](vent.json). |
| `principal-polar` | Same coordinates and data, forcibly disable the local slope by requesting the polar continuation. |
| `omit-62` | Omit the underlined statistic with zero in its local range. |
| `complete` | Omit all six underlined readings, keeping 31 complete beds including intervals. |
| `omit-45` | Omit the 164 cm ice-associated section. |
| `omit-ash` | Omit the five ash-only correlations at 66 and AC-02 through AC-05. |
| `omit-repairs` | Omit 47, 52 and 66, the three fitted positions requiring coordinate corrections. |
| `gvp` | Generic Smithsonian caldera location 3,813 m away. |
| `avo` | Alaska Volcano Observatory location 174 m away. |
| `rim` | Fig. 11 Main Crater outline bounds midpoint 205 m away. |
| Second tier | `short-ray` uses site 16 alone. `basin` uses the centroid of the four-neighbour enclosed area below 550 m. `omit-64` checks the elevation anomaly. `omit-contacts` removes 39 and 44. `admit-15` interprets bed A as 10–12 cm of T1. `ticks` repairs 52 and 66 from map ticks. `map-labels` uses the single Fig. 10 values for the seven ranges. `all-nad27` transforms all fitted positions and the vent together. |

The default `local-direction` model finds directional support 0.31457 at the event-specific vent. With the generic coordinate support is zero. That run alone defaults to `crosswind-polar`. Always compare `gvp` to `principal` for the overall effect and to `principal-polar` for the change in origin at common continuation. Compare `principal-polar` to `principal` for the continuation effect at fixed geography. Other geometric consequences of the displacement, including local distances and the unsampled central disk, remain part of the origin contrast.

## Estimands and criteria

1. Integrate the pointwise median thickness over the physical Earth with the repository [positive quadrature](../../../src/empirical_isopach/models/wrapped_angular/integrate.py). Report cubic kilometres of bulk deposit and each run's ratio to the principal integral. Also give integrals of the lower and upper pointwise quartiles. These are three map integrals. An interval for the volume of a coherent random field requires a separate calculation.
2. In a **fixed** WGS84 Lambert azimuthal equal-area chart centred on the principal vent, integrate the median map in the 0–1 km disk, 1.5–10 km annulus and its 3–10 km outer subset. The central disk sits within the nearest positive principal reading. It tests unobserved extrapolation near site 38, where T1 was not found on the Main Crater wall. The wider annulus omits that disk and a transition zone. The outer subset tests whether a directional summary persists when progressively less of the inner flank is included. Repeat about each model's own origin. Keep these overlapping regions separate.
3. Let `s` be the LAEA axis scale. In each chart define `θ = atan2(x/s, y·s)`, clockwise from north. The radius is `hypot(x/s, y·s)`. With weight `w = area in km² × median cm × 10⁻⁵`, compute `Zₖ = Σ w exp(ikθ) / Σ w` and `Rₖ = |Zₖ|` for k = 1 and 2 within each annulus. Report both strengths. Report the direction of `Z₁` only when `R₁ ≥ 0.15` and `R₁ > R₂`. Suppression marks a weak or predominantly axial result. Treat this as a descriptive rule. A mean bearing describes deposition, with no wind reconstruction. Changes wrap to [−180°, 180°). The fixed 1.5–10 km result is primary, the other charts and radii are diagnostics.
4. Retain the median and both quartiles in cm at all 102 primary positions with coordinates, including the 65 archive records. Inspect especially 38 and 50 for conflicts, and sites excluded in each run. The archives include samples without any search for T1. No absence likelihood or detection threshold follows from a blank symbol. Never use these probes to tune the model.
5. Check the standard regional fit and whole-Earth integration tests. For the local integrals use log-radius Gauss quadrature and evenly spaced azimuths at successive (order, count, phase) of (8, 48, 0.5), (12, 96, 0.25), (18, 144, 0.5), (24, 192, 0.25). Stop when the largest change in any of the three masses relative to the finer estimate is ≤1% and the largest absolute change of any normalized sine or cosine component of either annular moment is ≤0.002. Mark a failure at the cap. Refinement agreement is a check, without a guaranteed error bound.
6. Flag sensitivity for review if the bulk median-map ratio falls outside [0.8, 1.25], the principal fixed-frame bearing shifts by at least 15°, or one of the two directions becomes suppressed. These thresholds distinguish small perturbations from interpretively material changes for this comparison. Report continuous results even below them. A failed numerical check on either side makes that comparison provisional. Retain and investigate it before drawing geological conclusions. If only the generic vent changes the interpretation, report that separately from variation among plausible Main Crater positions. If removal of incomplete or ash-only beds changes the interpretation, identify the change in sampled radius and bearing gap from [plan.csv](plan.csv) before attributing it to bed physics.

## Prediction design

Apply the historical nested-support rule without relaxation to the primary register. Its chosen buffer is 0.9041797 km. Use all four spatial and four quadrant masks and the single distal mask. Verify exact held, training and excluded IDs against [validation-masks.csv](validation-masks.csv). The four spatial folds hold out 5–7 single measured beds apiece. The distal mask holds out ten sites including just four single measurements, one interval and five incomplete readings. Keep errors on single measured beds distinct from interval probabilities and agreement with a minimum. The latter cannot identify error against a full thickness. Report ordinary repository scores alongside class-specific counts. This validation belongs to the primary fit, distinct from the 18 all-site field comparisons.

## Replay from a source checkout

Regenerate inputs before fitting. Separate the output directory from any production packet. A direct run needs only the registered files and the scientific environment. Each completed scenario leaves a content-addressed checkpoint. Rerunning the same command reuses matching checkpoints. `--only` selects named runs for checkpoints alone. `--tier all` completes and exports both tiers. `--verify` checks the checkpoints and CSV bytes, without launching fits. If reusing a complete primary fit, supply the same `--principal-packet DIRECTORY` during replay and verification. The engine, backend, protocol, input, posterior and Earth-integral checks must agree.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_THREAD_LIMIT=1
d=results/aniakchak-1931
sha256sum -c data/audits/aniakchak-1931/prefit.sha256
python -m benchmarks.aniakchak_1931 --verify --sensitivity-dir "$d/variants" --registry-out "$d/registry.json"
python -m benchmarks.aniakchak_1931_study --inputs "$d/variants" --output "$d/study" --tier first
python -m benchmarks.aniakchak_1931_study --inputs "$d/variants" --output "$d/study" --tier first --verify
```

The first-tier exports are `first-volumes.csv` with numerical checks and both coordinate frames, `first-changes.csv` with paired ratios and shifts, and `first-positions.csv` with fixed-location probes. Report unresolved problems with the input or engine identity and use the registered revision for comparison. Do not overwrite failed results with an exploratory replacement.
