# Is a distal phase worth more than another total?

**A well identified layer can make the whole-deposit forecast worse if the model links it to the wrong ash plume.** Letting either phase carry the broad ash reduced that error in two synthetic deposits. It also cost accuracy elsewhere. Retain the alternative as a sensitivity test. Neither measurement earns a general preference.

[Paired results](contrasts.csv) · [Means and uncertainty](summary.csv) · [First readings and Pinatubo evidence](READINGS.md) · [Original design](PLAN.md) · [Follow-up](FOLLOWUP.md) · [Replay](#replay)

![Whole-deposit forecast scores with a total, one correctly named phase or no visit. In Transfer the phase gives the worst score. New repeats show a large improvement there and in Drift when the fit can assign the broad ash to either phase.](choice.svg)

## What was bought?

At a new site 44 km from the vent, buy **one** reading. Choose either the cumulative bed or a named component, with equal cost, precision and reporting limits. The offered name is equally likely to be A or B. Each baseline already contains six readings of individual proximal layers and two distal totals. We fit unknown bearings and thinning lengths, then predict the **sum** of the two latent thickness fields on nine withheld sites spanning a quadrant. The whole-plane volume and contour checks are separate.

This is a controlled experiment on known synthetic deposits. A natural contact can fade even when ash is measurable. In the [corrected Pinatubo caption](READINGS.md#can-a-marine-bed-be-assigned-to-an-eruptive-phase), one lower unit was reported at 1 mm despite an empty unit column in the bulk table. A field protocol would need to record *both* bed visibility and the basis for naming the layer. Here the detection threshold applies to a noisy thickness. A wrong name selects the opposite layer. Jointly unresolvable beds, erosion, incomplete accumulation and a different cost for separating layers remain open.

## The answer depends on the deposit

Mean continuous ranked probability score (CRPS) of natural log total thickness in cm. **Lower is better.** Zero would put the entire forecast distribution on the truth. Each entry averages four rotations, six repeats per rotation, nine targets and the actual probabilities of all possible new reports. The last column applies the [fixed decision rule](PLAN.md#decision) to phase versus total at the two name error rates, in that order.

| Synthetic deposit | No visit | Total | Phase, correct | Phase, 20% error modelled | Decision at 0% / 20% |
|---|---:|---:|---:|---:|---|
| Parallel winds | 0.537 | 0.199 | 0.367 | 0.408 | Open / total |
| Turn by 135° | 0.373 | 0.482 | 0.382 | 0.386 | Phase / phase |
| Oblique, between grid points | 0.359 | 0.344 | 0.323 | 0.376 | Open / open |
| Tail on B | 0.299 | 0.204 | 0.207 | 0.218 | Open / open |
| Transfer of tail to A | 0.330 | 0.213 | 0.577 | 0.438 | Total / total |

* **Turn.** The named measurement beat the total, yet both lost to no visit on these repeats. The model expected a total to cut risk from 0.407 to 0.243. Instead, mean loss on rotation 2 rose from 0.400 to 0.739. On rotation 1 it fell from 0.213 to 0.119. In the [new repeats](summary.csv) with the original fit the phase did beat no visit (0.259 versus 0.286). A forecast under the assumed prior does not guarantee a gain for a particular field.
* **Parallel.** Omitting rotation 2 reverses the mean comparison at correct naming. This one rotation accounts for a fall in score from 1.530 without a visit to 0.169 with a total. An average alone would hide that dependence.
* **Visibility and names.** In Turn, 61.1% of attempted phase readings and 22.7% of totals fall below 0.5 cm. Lowering the floor to 0.125 cm shrinks the 20% comparison from 25.6% to 1.1% of the original-grid no-visit loss. Even random names can convey information through the two possible depths. In Tail, accounting for a 50% error gives 0.222. Trusting that name gives 0.379. The [two-state control](READINGS.md#did-the-two-implementations-agree) shows why ignoring error can nearly double expected loss.
* **Choosing from model forecasts.** Before the name or bin arrives, choose the lower predicted risk. With correct names this selected a phase 11 times in 120, only once in Turn. In each world this rule changed realized mean loss by less than 0.5% of the no-visit score against always buying a total. At 20% modelled error it chose nine phases. There is little support here for letting this particular rule allocate field effort.

Each comparison holds out all observations on the test rays. The 32 training observations across rotations use 20 distinct noise keys per repeat. They share sites, masks and errors across comparisons. Candidate bearings are cardinal, always beside the withheld wedge. The tests address geographic extrapolation under this sampling geometry. The rotations are sensitivity checks, with no claim of independent replicates or an eruption population average.

## What went wrong with the broad ash?

Tail and Transfer have exactly the same 1.980 km³ cumulative deposit and identical isopachs. The broad component supplies only 4.2% of vent depth but **27.2% of total volume**. The fit attaches it to B. In Transfer it belongs to A. Assigning it to A changes A's vent share from 65% to 69.2%. The whole-field change also affects the proximal readings.

To isolate the new reading we [crossed the two assignments](crossed.csv) **after seeing the original scores**. Keep the baseline, conditional forecasts, total truth and candidate site fixed in each row. Change only the phase depths producing the new bin. The off-diagonal cases are diagnostic interventions. They do not describe coherent new deposits.

| Source of earlier measurements | New phase from Tail | New phase from Transfer | New total, either source |
|---|---:|---:|---:|
| Tail | 0.207 | 0.602 | 0.204 |
| Transfer | 0.215 | 0.577 | 0.213 |

A single correctly named reading suffices to create the loss. In one [separately calculated case](READINGS.md#did-the-two-implementations-agree) the model puts half its probability below the instrument floor, yet both actual layers exceed 2 cm. The fit can explain the surprising component only by shifting weight among the supplied fields.

**Does a more flexible fit help?** In the [follow-up](FOLLOWUP.md) we gave each state an equally likely alternative with the broad component assigned to A. This keeps the prior over cumulative deposits unchanged. The broad wind is still linked to B. With new repeats, a correct phase reading in Transfer scored **0.309 versus 0.613** with B fixed. Savings ranged from 53% to 76% of the fixed fit's no-visit loss after deleting each rotation in turn. With flexible assignment a total still did better (0.227) and no visit did worse (0.372). In Drift, which also turns the broad wind by 90°, the phase score improved from 0.602 to 0.349. Conversely, Parallel and Tail worsened by 11.3% and 9.9% of the corresponding no-visit losses. The model extension addresses a specific failure and gives up accuracy when the fixed association works.

## What happened to uncertainty and contours?

In Transfer a correct phase reading narrowed the 90% interval for log total from 2.31 to 1.66 on average. Its coverage fell from 95% to 61%. Mean signed log error changed little (−0.52 to −0.51). This combination warns against comparing only interval width or average bias.

| Transfer, original grid | Fraction CRPS | Fraction coverage | Log volume CRPS | Volume coverage | 1 cm error, km² | 10 cm error, km² |
|---|---:|---:|---:|---:|---:|---:|
| No visit | 0.283 | 24% | 0.120 | 96% | 6,054 | 940 |
| Total | 0.252 | 13% | 0.098 | 97% | 3,953 | 617 |
| Phase, correct name | 0.207 | 25% | 0.202 | 59% | 8,534 | 1,169 |

The phase reading improved the estimated A fraction but harmed the total, volume and both isopachs. The total measurement still left poor fraction coverage. In the follow-up with flexible assignment, phase-fraction coverage in Transfer rose from 27% to 97% at correct naming but reached only 56% in Drift. Coverage here is the share of fixed truths in discrete equal-tail intervals, averaged over actual report probabilities. It cannot establish calibration on real surveys.

## Calculation and limits

The [survey](../../../benchmarks/distal_survey.py) uses independent hashed draws by absolute ray for proximal names. Only the named readings enter the fit. At the new site integrate Gaussian probabilities between log bin edges, including the low and high tails. Mix the two possible depths at the assumed name error **inside the likelihood**. Update the entire finite library separately for each possible report. Weight the two requested names equally, each with its own possible reports. No sampled candidate outcome selects the design.

For posterior CDF F, [integrate](../../../benchmarks/distal_scores.py) F² below the true value and (1−F)² above it to obtain CRPS. For prospective risk integrate F(1−F) and average using predicted report probabilities. The difference from no visit is the integrated variance across conditional CDFs, so predicted savings must be nonnegative. For realized expected score use the fixed truth and its actual report probabilities. No assumption that these probabilities agree is needed.

Analytic volume uses the entire summed draw. All simulated lobes thin monotonically along a ray. The area integral of the squared error in exceedance probability is π times the angular mean CRPS for squared contour radius, since the polar area element is d(r²) dθ / 2. This probability score in km² scores location as well as extent. Going from 48 to 96 bearings changed mean scores by at most 0.085% of the corresponding no-visit loss. The comparison checks numerical stability without bounding the error.

The 30° library drops the 45° and 135° directions. An additional 15° library nests both grids. Of the 25 phase comparisons, only Tail with perfect naming changed sign on the nested grid, from −0.85% to +3.09% of the respective no-visit scores. The original verdict stays open. The study uses smooth positive planar fields and a finite prior. Real deposits may have separated lobes, local maxima or genuinely absent layers. None of these design checks changes a released reconstruction.

## Replay

From the repository root with the [tested versions](../../../requirements-tested.txt) on CPython 3.12, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -q tests/test_distal_study.py
python -m benchmarks.distal_study --verify
```

* [Trials](trials.csv) has seven fixed policies per survey. Original repeats 0–5 cover main, floor, angles and the added nested grid. Repeats 6–11 use fixed and either for the follow-up. This gives (4 × 5 + 2 × 6) × 24 × 7 = 5,376 scores. The [96 crossed rows](crossed.csv) use the original repeats. No omitted trials.
* In [summary](summary.csv), `phase20` allows 20% name error and `ignore20` fits the same reports as correctly named. The `choose_` rows compare that policy to total on predicted risk, breaking ties toward total. `phase_visits` counts phase choices out of 24. `below` uses true report probabilities. `risk` is model-expected log-total CRPS. `logT`, `share` and `logV` are scores for log total cm, A fraction and log volume in km³. Suffixes give posterior mean minus truth, 90% width and inclusive coverage on those scales. `coarse` uses 48 bearings. Blank cells denote inapplicable or unscheduled checks.
* [Contrasts](contrasts.csv) divides the mean paired score difference by the applicable mean no-visit score. Positive favours phase in the original comparison and flexible assignment in the follow-up. The minimum and maximum each omit one rotation and use the remaining baseline. The original decision checks 5% on the primary grid and the sign on deletions and both planned sensitivities. The nested check and signed errors were added after review.
* The [driver](../../../benchmarks/distal_study.py) checks identities, exclusions, probabilities and controls, then compares all four tables and the [figure](../../../benchmarks/distal_plot.py) byte for byte. Use `--write` only to replace the archive deliberately. A full replay took about a minute on one CPU. The separate calculation and the fixed-baseline check were more diagnostic than expanding the grid again.

**Next evidence.** Seek measured distal sections with independent phase markers, explicit contact uncertainty, a complete exposure window and a documented sum. Preserve the physical differences between bed identification, depositional source and eruption time. Use intact geographically withheld sections and competing total-only and fraction models before borrowing this association in a field reconstruction.
