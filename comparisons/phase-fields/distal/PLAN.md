# One more measurement on a distal transect

Prospective development comparison, 17 December 2026 UTC. Start at `00378c35d7d2c0b69adfe089232716071106f309`. The director has read the [wind experiment](../winds/README.md), three specialist notes on design, an analytic example and Pinatubo, and evidence of indistinct marine contacts. Fix this design before producing any new spatial outcomes. No field observations enter the simulator or fit. No independent validation or change to releases.

## Decision

At the same unvisited site, with equal cost and instrument, buy one preassigned named component or one final total. Can identifying a dispersal direction improve the **whole** deposit forecast enough to outweigh missing the other component? Alternatively, a component could constrain the split alone or mislead us about transport. Measure the effect of a wrong name separately from that of a wrong physical association.

The primary loss is the continuous ranked probability score (CRPS) for natural log total cm at withheld sites. Lower is better. Compare the phase policy to always buying a total, and both to no visit. Also test choosing between them in advance using each survey's posterior expected primary loss. Break ties in favour of the total. Choose before learning which phase will be offered. Average the two possible named requests equally as mutually exclusive visits.

Use equal weights within each world over sites, rotations and repeats. Call an advantage material here at 5% of the corresponding mean no-visit loss. Require the same sign on leaving out each rotation and under the two instrument and direction sensitivities below. For a general preference require this in **every** world at both 0 and 20% name error. Otherwise report conditional effects and adverse cases. A gain in phase fraction alone cannot win. Compare magnitude and sign elsewhere without selecting a favourable endpoint. These are design tolerances for fixed cases, with no population tests or ranking of real field costs.

## Spatial models and fixed alternatives

Use the positive [planar lobe](../../../benchmarks/phase_winds.py) with height h cm, length L km, clockwise bearing d from north and tilt b. At radius r km and angle θ in degrees it gives h exp(−r(1−b cos(θ−d))/L). A and B sum in cm. Each has tilt 0.65 on its main lobe. H is vent total, f is A's vent share. Put fraction t of B's height into an additional broad lobe of length 36 km, bearing dB+40° and tilt 0.45. The rest stays on B's main lobe.

Fit a uniform product of H ∈ {64,112}, f ∈ {0.35,0.65}, LA ∈ {6,10}, LB ∈ {9,15}, t ∈ {0,0.12} and two independent unknown bearings from 0° by 45° (2,048 states). Sensitivity uses 30° instead (4,608 states). Retain every state. Simulate five fixed deposits.

| World | H | f | LA | LB | dA | dB | t |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parallel | 112 | .35 | 10 | 9 | 45 | 45 | 0 |
| Turn | 64 | .65 | 6 | 15 | 0 | 135 | 0 |
| Tail | 112 | .65 | 10 | 9 | 270 | 90 | .12 |
| Oblique | 88 | .55 | 8 | 13 | 19 | 131 | .08 |
| Transfer | 112 | .65 | 10 | 9 | 270 | 90 | .12 |

In Transfer move the entire broad contribution from B to A at every site, leaving the total, both main lobes, volume and contours identical to Tail. Neither grid includes this attribution rule. This changes the training phase depths as well as the prospective ones. Keep the same sampling and errors.

## Paired trials

Use 12 rays numbered 0 through 11 at 30° spacing. For rotation j = 0…3 add 3j to each following ray index modulo 12. Withhold rays 0,1,2 entirely and score final total and A/total at 8,28,55 km on each. On rays 4,5,6,8,9,10 observe just one named layer at 7 km. Add totals on ray 5 at 26 km and ray 9 at 38 km. The only candidate is on ray 3 at 44 km. No derived totals, repeated sites or observations from held rays. Whole-plane scores include the training sector.

For repeats i = 0…5 use the first four bytes of SHA-256 of ASCII `distal/i/r/k` as a big-endian integer n, replacing i and the **absolute ray index** r by decimal integers and k by the literal `name` (A if u < 0.5) or the decimal radius for noise. Set u=(n+0.5)/2³². These separate draws remove the fixed pattern of the earlier survey. Baseline log readings have independent Gaussian errors 0.30 Φ⁻¹(u), correct names and no censoring. Give the predictor just the reports, proposed geometry and assumed instrument and name error. No sampling key, world, hidden assignment or true depths.

The new log reading has independent Gaussian error of standard deviation 0.30. Return the bin with cm cuts 0.5,1,2,4,8,16,32 and unbounded ends, retaining nondetections. For an intended layer, the other one is sampled with probability p. Integrate both the true and fitted bin distributions over this error. Run p=0,0.2,0.5 with matching likelihood and at 0.2 and 0.5 also fit as if correct. A total is unaffected. A separate sensitivity lowers the floor by adding cuts 0.125 and 0.25 to **both** choices on the original bearing grid. Run both sensitivities on all surveys for the primary score. No field error rates are implied.

## Evaluation and checks

Condition the finite prior on the eight baseline readings. For each possible report update using its bin likelihood. Average losses against the fixed truth over its actual report probabilities. Separately compute the prospective risk by weighting the posterior expectation of CRPS by each model-predicted report probability. Integrate over the two nominal names with equal probabilities. A policy that trusts wrong labels also uses its assumed law in making the choice. Keep predicted risks, choices, realized expected losses, nondetection rates and paired outcomes by world, rotation and repeat.

On the original design also score A/total and natural log whole-plane bulk km³ by CRPS. Report equal-tail 90% interval widths and inclusive coverage for these and log total. Integrate each state's volume analytically, summing 2π × 10⁻⁵ h L²/(1−b²)^(3/2). For 1 and 10 cm total isopachs integrate squared probability error for exceeding the level over the plane in km². This is π times the bearing average CRPS of squared crossing radius. Use 96 evenly spaced bearings starting north and compare with nested 48, flag changes above 1% of mean no-visit loss by world and policy. Use [bracketed radial bisection](../../../benchmarks/phase_wind_maps.py). No map of posterior medians substitutes for a volume draw.

Check CDF integration with direct distances and known examples including a reversal, expected risk against no visit, posterior normalization, split integrity, and equal totals after transfer. Independently recompute a panel before comparison. Stop and investigate unbracketed contours, missing rows, nonfinite scores, probability discrepancies above 10⁻¹⁰ or predicted risk increases above 10⁻¹⁰. Preserve any failure, correction and departure from this design. No replacement surveys.
