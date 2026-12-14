# How much can rebuilding a stored continuation change the answer?

For 23 of 29 archived surveys, the stored and recomputed angular geometry agreed exactly except possibly for the sixteen opposing variances. In thirteen of these cases every input agreed. Among the other ten, the largest bound on a change in the probability of exceeding a fixed bulk-volume or latent thickness threshold was **131 parts per million** for Pinatubo layer C, rounded upward. The limit for Satsuma, which motivated this [sensitivity analysis](../CONTINUATION.md), was 0.014 ppm. These are upper bounds for two **complete** conditional models. They do not measure an observed discrepancy or compare either law with real deposits.

## Where the limits come from

Each direction has a number $U$ governing both a log-thickness term and the prior weight given to two additional dilution branches. A tiny absolute change in $U$ can give a much larger relative change on a branch that was already extremely rare. In Pinatubo the largest relative change comes from $U$ moving from approximately $5.09426$ to $5.09459$ times $10^{-12}$. The largest absolute change in the 23 comparisons occurred at Ilopango, with little effect on the relative weights.

The table includes every matched case with any variance difference. The prior column gives the total variation distance calculated directly from the two priors. The state and cumulative distribution function (CDF) columns give **limits** in ppm of probability, rounded for display. The [full table](sensitivities.csv) includes all 29 cases and every unrounded input to the bounds.

| Survey | Max. absolute change in $U$ | Prior distance | State limit (ppm) | CDF limit (ppm) |
|---|---:|---:|---:|---:|
| Pinatubo layer C | 3.26e−14 | 3.44e−15 | 130.77 | 130.77 |
| B-Tm | 7.88e−15 | 2.29e−15 | 112.51 | 112.51 |
| Mazama | 1.07e−13 | 3.99e−14 | 7.102 | 7.102 |
| Laacher See | 2.00e−14 | 3.31e−15 | 0.7330 | 0.7330 |
| Campanian Ignimbrite | 4.00e−15 | 7.40e−16 | 0.4683 | 0.4683 |
| Bunmei | 4.43e−14 | 9.46e−15 | 0.4556 | 0.4556 |
| Youngest Toba Tuff | 8.65e−14 | 3.54e−15 | 0.2197 | 0.2197 |
| Ilopango TBJ | 3.97e−13 | 1.95e−14 | 0.08833 | 0.08868 |
| Satsuma | 1.97e−13 | 1.61e−14 | 0.01314 | 0.01324 |
| Tambora | 4.11e−14 | 3.19e−15 | 0.00148 | 0.00149 |

No label changed between zero and positive prior probability in these 23 cases. Checking against the prior arrays directly gave discrepancies at most $4.46\times10^{-15}$ in the largest log-ratio magnitude and $3.50\times10^{-17}$ in prior distance. The closeness of the priors alone cannot bound a change in posterior weights, since the data may favor rare labels. State limits include that uncertainty. Even the largest change in the field at a **fixed** state was bounded by $1.46\times10^{-11}$ natural log units.

The remaining six surveys failed the [registered](../CONTINUATION.md#checks) exact-match requirement. Aira-Osumi, Askja, Aso-4, Hudson, Shikotsu-1 and Toya differed in inner radius by up to $2.78\times10^{-13}$ km. Askja also differed in directional support by $9.77\times10^{-15}$, and Shikotsu-1 in the dimensionless equal-area axis scale by $2.23\times10^{-16}$ or less. All modes agreed. The six blank bounds preserve the failed precondition even for these very small discrepancies.

## Why the state, field and CDF distinctions matter

Each law uses the **complete 225,792-component mixture before selection**, with some weights possibly zero. The state includes the component, regional coefficients, shared bed effects and completed bounded readings. The two observation models differ only through the opposing variances. Both use the same physical coordinates and orientation. The comparison uses a normal moment generating function and an evidence lower bound obtained from one isotropic component. The total variation limit on the state bounds the absolute change in the probability of **any** set of labels. Conditioning on a rare set of labels can amplify a difference.

A field is a function of the coefficients and the continuation. Even with exactly the same coefficients, a changed opposing variance can change the field function. The total variation bound for the common state does not apply to the resulting laws of exact functions. For a single CDF, the independent intercept gives a density ceiling that controls the effect of the additional change in log thickness. The same argument applies to the log integral of a coherent field. The [derivation](../CONTINUATION.md) gives each step.

These limits are deterministic inequalities for the mathematical model, evaluated in floating point. The calculation adds no random draws or confidence statements. It isolates the effect of changing the opposing variance input. It cannot settle whether a probability shift comes from screening, sampling, model error or angular reconstruction outside this controlled comparison. The limits cannot be read as accuracy estimates for real eruptions.

## A supporting observation about exact field identities

The [field separation proof](../FIELD-LAW.md) adopts a common exact continuation. The separation of different transport and power labels also survives **different opposing variances** in the two laws under a common axis, source, support and inner radius. Here are the two additions needed for that statement.

* The conjugate roots of the dilution polynomial still identify $h$ and $A$, hence the source scale and the whole cubic factor. Defer identification of $H$ because $U_a$ can differ. Cancelling the common factor identifies $B$. The linear case, common bearing argument and constant case are unchanged. Thus both polynomials are equal, even though $H$ may still be unknown. Apply the radial-log and remaining dipole arguments from sections 2 and 3 to **all** cases after the dilution cancels. They identify $\alpha$ and the vector with length $\alpha e$, giving the eccentricity and then $H$, reach and dilution branch. The isotropic aliases remain combined.
* For an identifiable label $\ell=(\tau,p)$ start with its affine field set in the complete law and remove the affine sets of every **other** label in both laws. The transport result removes different $\tau$. An intersection with the same transport and the other power still has probability zero under the complete law. The eighth harmonic is unchanged by opposing variance, and the two equally dimensional harmonic spaces are distinct as in the original argument. Thus the remaining event has the full complete-law label probability and packet probability at most the packet weight on that label. Taking unions over positive differences proves the label lower bound on entire-field total variation.

This observation does not turn a small perturbation of the continuation into a small perturbation in total variation on exact functions. It explains why posterior weights and finite CDFs can be stable even when a distinction in function space persists.

## Inspect and reproduce

[All 29 sensitivities](sensitivities.csv) · [Geometry and box values](continuations.json) · [Checksums](receipt.json) · [Equations](../CONTINUATION.md) · [Implementation](../../../../../benchmarks/wrapped_angular/calibration_continuation.py) · [Replay](../../../../../benchmarks/wrapped_angular/calibration_continuation_report.py) · [Tests](../../../../../tests/test_calibration_continuation.py)

The JSON contains both opposing variance vectors, the axes, support, radius and mode, and the diagonal, maximum endpoint residual and width used in the evidence calculation. The CSV gives the comparison values, including changes to labels with zero prior mass and any withheld bounds. The replay checks these calculations without opening the large historical packets. To rebuild the geometric inputs, use the data and model locations in the [screen replay](../README.md#reproduce) and add the 29 original posterior packets to that extracted edition.

~~~sh
python -m benchmarks.wrapped_angular.calibration_continuation_report \
  --output "$pub/continuation" --verify
git archive 61df518fd05b28c0ea04cea0beaa04af0586c3d4 -- \
  'eruptions/*/results/wrapped-angular-covariance/posterior.npz' | tar -xf - -C "$ref"
work="$root/results/calibration/continuation-replay"
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  python -m benchmarks.wrapped_angular.calibration_continuation_report \
    --root "$ref" --output "$work"
)
python -m benchmarks.wrapped_angular.calibration_continuation_report \
  --output "$work" --verify
~~~
