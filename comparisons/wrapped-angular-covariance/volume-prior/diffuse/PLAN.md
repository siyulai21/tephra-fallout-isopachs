# Can a prior on volume penalize a real but poorly sampled distal lobe?

**Development test, fixed before the odds calculation.** We know the [two-field comparison](../../calibration/identifiability/README.md), its distinguishability bounds and reporting examples. We know the [independent-volume pilot](../README.md), [replication](../replication/README.md) and [shift comparison](../ORDER.md). The two fields and the choice of 100 km³ are public. The experiment is motivated by Enco but uses no real eruption measurements. It is a reduced model for understanding one mechanism. It cannot validate the full estimator or establish a preferred prior.

## Two possible shapes, equal prior odds

Use the public diffuse pair, with broad scales 1,250 and **2,500 km**, changing the scale at constant central amplitude on the finite equal-area disk. Call the fields 0 and 1, log thicknesses $m_s$ in cm and integrals $V_s$ in km³. They give 50 and about 121.31 km³. Prespecified controls compare 0 separately with the 625 and 1,875 km alternatives in [the same table](../../calibration/identifiability/alternatives.csv). Never combine all the alternatives as components of one classifier. Let candidate $s$ have log thickness $m_s+a$, so $t=\log V_s+a$ is log volume. The translation from $a$ to $t$ has Jacobian one.

Use the three public layouts 72437, 191411 and 333667. Primary comparison uses the inner six rings (72 positions) and all eight (96). Repeat on the 72-site random and sector omissions. Restrict to positions, noiseless fields and geometric masks. **Do not use the realized survey errors or any fitted packet, forecast or protected score.** Regenerating the public layout advances the fixed generator through 96 Gaussian values before forming the random mask. Discard these values and the permutation immediately. Use only the resulting coordinates, orientation and masks. Draw no additional random numbers and do not call the survey or case builders. Independent log reading errors have standard deviation $\sigma=0.40$. Examine both generating shapes at true $a=0$.

Preserve [the starting revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/fcc281e795551854c748d1504c627363461928f5). The relevant file SHA-256 values are

| Input | SHA-256 |
|---|---|
| [Layout and field](../../../../benchmarks/wrapped_angular/calibration_design.py) | `e405cfba3d026ebbaddd79eb966370fc1b37ac112e11d3eacdbd8bfb3aa9f9d1` |
| [Public pair](../../../../benchmarks/wrapped_angular/calibration_identifiability.py) | `e19db899f1487fd131ee7070330705bb546ee4dd5947930b4b236325e5083c3d` |
| [Prior centres and shifts](../../../../benchmarks/wrapped_angular/volume_proposal.py) | `fc85495192aad64bfe26f14ef61102ed2b1382cd00b65058bd463e4d019728e3` |

## Comparators

1. Fix $a=0$ under both shapes. This is an oracle for the physical scale. The conditional reading model and prior shape weights stay the same throughout.
2. Let $g$ be the equal mixture of 24 Gaussian densities in log volume from the pilot, each of variance 16. In the shared amplitude model give $a$ density $g(a+\log V_0)$ under either shape. This anchors both at the original field. It is a matched control, not the production amplitude law.
3. In the independent volume model give $a$ density $g(a+\log V_s)$ under shape $s$. This leaves the prior under 0 unchanged. Repeat both variable-amplitude comparisons with all volume centres divided or multiplied by 100, as in the pilot. Report all three shifts. As an anchor check repeat the shared law at the geometric mean of the two volumes for the unshifted comparison.

## Repeated uncensored surveys

Report the expected log posterior odds for 1 against 0, the probability of favouring 1 (positive log odds) under each truth, wrong-shape probability, and the probability that the paired shared and independent choices disagree on the **same** observations. Split disagreement by direction. Ties count one half in each direction for choosing a shape. When both rules tie, they agree. When exactly one rule ties, assign half a disagreement in the corresponding direction. If $D=0$, handle the point mass explicitly. For constant $d=c_1-c_0$ the two integrated hypotheses coincide even with limits. When reversing labels, preserve each physical prior and anchor. Compare the two conditional errors with the oracle, including the equal-truth average error and the larger conditional error. Preserve per-layout results. Do not interpret layouts as independent replications of one deposit.

Use $x=y-m_0$, $d=m_1-m_0$, $D=\|d-\bar d\|/\sigma$ and $h$ the convolution of the shifted $g$ with the sample mean error of variance $\sigma^2/n$. For prior locations $c_s$ (log reference volumes in the argument of $g$), variable-amplitude log odds equal

$$
\frac{(d-\bar d)^\top(x-d/2)}{\sigma^2}
+\log h(\bar x-\bar d+c_1)-\log h(\bar x+c_0).
$$

At either truth, the first term is normal with variance $D^2$ and mean $-D^2/2$ or $D^2/2$. It is independent of $\bar x$. Integrate the remaining one-dimensional Gaussian by two orders of quadrature. Use the shared residual variable to compare the paired decisions. Where the signed difference changes sign, split the integral for directional probabilities at the crossing or verify it by a separate adaptive method. For the oracle use $d^\top(x-d/2)/\sigma^2$ directly. This is repeated sampling at fixed true field, without drawing an unobserved amplitude from either prior.

The primary contrast is independent minus shared probability of choosing the **wrong shape when the 121.31 km³ field is true**, unshifted, in each six-ring and full layout. Show the trade-off under the smaller truth. Call a penalty consistent across the layouts only if it has the same positive sign in all three, beyond numerical tolerances. Report size in percentage points even for small changes. Examine whether the change is smaller on extending the survey in each pair. A different sign under an alternative prior would make it unsafe to claim a generic independent-volume penalty.

## Fixed profiles and reporting limits

Use the mean log readings under each truth as a reproducible diagnostic, without adding noise. Compare exact readings to the same profiles reported as upper limits below 0.2 cm. As an additional check, also report readings above 100 cm as lower limits with the same 0.2 cm floor. An exact equality is recorded. Use the corresponding Gaussian density, lower tail or upper tail under each candidate. Keep station identities. For each profile report the number of each type, both log evidences, posterior probability of field 1 and posterior probability of **total volume above 100 km³**, allowing $a$ to vary as specified. Use this event for all controls, even when both generating volumes are below it. Distinguish recovering the broader shape from recognizing a large integral. These conditional log densities refer to log cm for the exact observations. Compare evidences only within the same reports. A lower report contributes the upper Gaussian tail. This differs from fitting a minimum at its stated value. Split the probability calculation at $a=\log(100)-\log V_s$ for each shape. The fixed profiles do not estimate repeated-sampling performance under censoring.

Use the exact uncensored marginal for the observed points and condition a univariate Gaussian mixture on those points. Then integrate the product of the reported limit probabilities against that mixture. Split the integral at the volume threshold for survival. Report probabilities and finite log tails separately when necessary.

## Checks and recovery

- Reproduce the known volumes and uncensored oracle error using the equal-covariance normal distance. Check invariance of the independent-volume calculation after adding a constant to a shape and its log integral, with the observed data unchanged. Use different offsets on the two shapes. With relabelling, reverse only the two shape names. With reparameterization, keep the physical truth fixed. Verify that neither average nor worst conditional error beats the fixed-scale oracle $\Phi(-\|d\|/(2\sigma))$.
- Compare independent one-dimensional integrations for the sign of the primary effect and for representative fixed profiles under every reporting rule, including a direct integration of the likelihood times the prior. Check the log probabilities on both sides of the threshold for the first layout, both truths, all field pairs and masks at the unshifted shared and independent priors, with a tolerance of $10^{-6}$ in natural log units. Include a no-exact-reading case and a remote threshold as synthetic controls. Check event complements, factorization by all exact points, and the presence of both conditional truths. Include synthetic identical and constant-offset shapes and a limit with the direction reversed.
- Require agreement within $10^{-8}$ absolute in probabilities or log evidence and $10^{-7}$ in expected log odds. Retain failed checks and diagnose them before interpretation. Treat absolute paired changes of $10^{-7}$ or less in probability as unresolved numerically. These tolerances are checks of implementational consistency, not rigorous enclosures of every floating-point error.
- Retain 3 contrasts × 3 layouts × 4 masks × 2 truths, each with eight rules (one oracle, three shared, three independent, one alternate anchor) for 576 repeated-survey records and 1,728 fixed profiles. Store signed contrasts, numerical comparisons, script and input references and the commands for a fresh destination. A layout and one pair form a recovery unit. Check the full roster before comparing ranges. Any change to the design after seeing outcomes must be dated and explained separately.
