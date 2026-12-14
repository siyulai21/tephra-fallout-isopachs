# What an oracle can recover from the complete deposit

**The limiting part of the model depends on the shape.** An order-eight angular correction on independent rings fits the secondary peak to about 0.00045 log RMS on the fine grid. Requiring the actual radial basis raises the best baseline error to 0.0249. Restricting its coefficients to a ball containing 99.9% of prior draws raises it again to 0.144–0.146. A change in the transport mean has little effect on those limits. The diffuse tail shows a separate vulnerability to radial resolution.

[Design and checks](PLAN.md) · [Fitted minima](floors.csv) · [Refinement](refinement.csv) · [All angular groups](angular.csv) · [All coupled groups](coupled.csv) · [Numerical diagnostics](grids.csv)

An oracle knows the **true log thickness at every grid node**. The [four analytic deposits](../DESIGN.md) each have three orientations and surveyed layouts. The 96 training coordinates set the same geometry as in the survey experiment. No measured or simulated thickness readings enter this optimization. The oracle chooses a single **coherent regional log field** that minimizes error against that target. It cannot combine values from different components at different points. Fitted maps of pointwise marginal medians have no such restriction.

Each error is a root mean square of natural log thickness differences, weighted by the true fallout volume. The weight gives little influence to traces of a deposit. The fine grid uses 48 quantiles of radial mass with 96 bearings each. Doubling the dimensions from the coarse grid also changes every sampling node. Neither finite-grid value is a guaranteed bound for the continuous deposit.

![Fine-grid error for three approximation spaces and the change in each when doubling grid resolution. The difference exceeds 0.02 only for the coupled diffuse-tail fits.](oracle.png)

## Where the limits enter

Each entry below spans the three fine-grid layouts. The first two columns allow a different Fourier correction at each radius. Both keep a single transported mean shape and scale. The coupled columns use the actual wrapped correction basis, with the last one restricting the Gaussian coefficients to a ball of radius 13.446. The coupled results here use local-direction.

| Analytic shape | Rings through order 3 | Rings through order 8 | Coupled, unrestricted | Coupled, prior ball |
|---|---:|---:|---:|---:|
| Single pulse | 0 | 0 | 0.00102–0.00103 | 0.00243–0.00244 |
| Forked fan | 0.0772–0.0870 | 0.00841–0.00908 | 0.0118–0.0127 | 0.0546–0.0570 |
| Secondary peak | 0.00671–0.00673 | 0.000449 | 0.0249 | 0.144–0.146 |
| Diffuse tail | 0.00717–0.00719 | 0.000141 | 0.0714–0.0717 | 0.0895–0.0896 |

The single pulse has only a constant and first angular harmonic in log thickness, so an isotropic mean plus the independent ring correction is exact. The computed angular residuals are below $1.2\times10^{-15}$. For the forked fan, increasing the order from three to eight gives nearly an order of magnitude improvement. For the secondary peak and diffuse tail, imposing radial coupling within the order-eight family produces a much larger minimum than the independent-ring projection.

The unrestricted calculation exposes how differently a basis can behave inside and outside a high-probability prior set. Across all 72 grid and continuation combinations, even the smallest norm of the selected unrestricted coefficient vectors exceeded 230,000. The largest was $2.63\times10^{18}$ on the coarse secondary-peak grid. Small or nearly redundant basis columns can require extreme coefficients. The prior ball is a sensitivity analysis. Its 99.9% refers to each component's standard Gaussian **prior** over 126 coefficients, including null columns. Every selected constrained vector reached its boundary to numerical precision. The posterior probability in the ball is unknown.

### Changes of transport and resolution

The order-eight independent-ring error bounds the coupled errors from below on each grid. The order-three ring and coupled spaces have no general nesting. Normalized transport adds a spatial constant, which the unrestricted intercept absorbs. Tapered advection changes a dipole whose radial dependence may not belong to the coupled basis. Both changes lie in the independent-ring space. Across the two grids the largest absolute movement of a minimum from local-direction was as follows.

| Continuation | Coupled, unrestricted | Coupled, prior ball |
|---|---:|---:|
| Normalized transport | $2.11\times10^{-14}$ or less | 0.00001962 |
| Tapered advection | 0.00152544 | 0.00034616 |

The spread across the two radial grids is much larger on the diffuse tail. For all nine combinations of layout and continuation, the unrestricted minimum rises from about 0.030 to 0.071 and the constrained minimum rises from about 0.046 to 0.090. These 9 of 36 comparisons account for all changes above the registered threshold of 0.02 log RMS. No independent-ring minimum crossed that threshold. This exercise does not establish convergence of the other minima. Effects of a changed mean on actual posterior weights and on behavior outside the sampled radii can be considerably larger.

## Numerical checks

Every one of 72 minima passed the primary checks. Each grid evaluated 882 transported shapes at four scales, two angular powers and three continuations in the coupled calculation. The [component archive](components.zip) and [signed inventory](receipt.json) preserve the values for independent reranking. All 576 combinations of grid, scale, power and continuation were reranked from the archive. The largest relative discrepancy between the discrete angular integral and the analytic ring integral was below $3.7\times10^{-15}$. Inverse radial CDF errors were below $5.4\times10^{-15}$.

After rescaling nonzero columns to unit length, the largest condition number was $3.60\times10^{10}$. This is below the $10^{11}$ guard but close enough to warrant a [second basis calculation](RADIAL.md). Among all 576 group winners, the largest unrestricted RMS discrepancy on the pivoted least-squares check was $1.87\times10^{-11}$ or less. Among all individual constrained components the largest primal minus dual gap was below $4.55\times10^{-12}$ log RMS. The checks compare numerical solutions of the same problems in floating point. They supply no directed-rounding guarantee.

The [independent witness calculation](DUAL.md) reconstructs the true field with gamma densities, the angular density and the model's actual basis. It uses a supporting residual to bound the constrained error from below without a singular value decomposition. The tested coefficient vector, brought back inside the ball if necessary, gives an upper bound. All [576 group winners](witnesses.csv) pass. The largest difference between these two checks was below $4.04\times10^{-15}$ log RMS and every normalized optimality residual was below $3.84\times10^{-15}$. The witness applies to each chosen mean. The global constrained lower limit still requires comparing the original dual values across all means.

The [radial sensitivity calculation](RADIAL-RESULTS.md) retained all 72 minimizing shapes after orthogonalizing radial columns at high precision. All nine diffuse-tail resolution flags persisted. The [continuous angular calculation](CONTINUUM-RESULTS.md) gives a lower bound above 0.00789 log RMS for all three forked-fan orientations, with smaller positive bounds for the secondary and diffuse fields. These limits concern one coherent field.

The [continuous calculation with one coefficient vector](COUPLED-RESULTS.md) gives a lower limit above 0.136 log RMS for the secondary peak under the prior-ball constraint. A [separate centre mismatch](CUSP.md) prevents exact equality for all four synthetic deposits even with unrestricted coefficients. That argument alone supplies no practical error scale.

### A discrete volume identity and its limit

The loss uses true volume weights. Let $w_i$ denote the finite-grid weights, $S=\sum_i w_i$, $t_i$ the true log centimetres, $V$ the true km³ and $g_i$ one coherent candidate. Assign each node the artificial area

$$
A_i=10^5 V\, w_i\exp(-t_i)/S
$$

in km². This convention integrates the true thickness to $V$ by construction. For that **same discrete area rule** the ratio of predicted to true total obeys

$$
\frac{10^{-5}\sum_i A_i \exp(g_i)}{V}
=\sum_i(w_i/S)\exp(g_i-t_i)
\ \ge\ \exp\!\left(\sum_i(w_i/S)(g_i-t_i)\right).
$$

For $g=\mu+B\beta$ let $e_0$ be the intercept entry of $B^\mathsf{T}\operatorname{diag}(w)(t-g)-\lambda\beta$. The intercept column is four. The exponent on the right is therefore $-(\lambda\beta_0+e_0)/(4S)$. This includes the residual in the intercept equation of a numerical solution. One can use $|e_0|$ in place of $e_0$ for a conservative lower bound when only its magnitude is known.

At the exact unrestricted log-error optimum both $\lambda$ and $e_0$ vanish. Jensen's inequality then forces a ratio of at least one, with equality only for an exact match on all positive-weight nodes. Active coefficient constraints can change the sign of the exponent. Moreover, the areas depend on the entire unknown truth and place no mass outside the grid. The result gives no bound for a physical continuum integral or for a map from a survey fit. Posterior pointwise medians need not have a common coefficient vector.

## What the archive contains

The components archive contains 24 compressed NumPy files, one per layout, analytic shape and grid size. The receipt stores individual SHA-256 digests and array orderings. Each file stores the radii, angular conditions and transport checks, all 882 angular scores per source scale and order, unrestricted errors and both primal and dual constrained scores for each source scale, angular power and continuation, and coefficient vectors for the winning unrestricted and constrained means within each such group. The metadata is UTF-8 JSON stored as unsigned bytes. No Python object deserialization is needed.

Within a scale, index $294l+49q+i$ denotes dilution block $l$, reach entry $q$ and eccentricity and bearing entry $i$. The blocks in order are the common polar law, then this law with finite additional dilution and with long additional dilution. The reach list in kilometres is 30, 100, 300, 1,000, 3,000 and 10,000. Each group starts with the isotropic case. Eccentricities 0.6, 0.9 and 0.98 follow with sixteen bearings each, starting at north and proceeding clockwise in steps of 22.5°. The original enumeration breaks exact ties. A different optimizing index need not imply an appreciably different error.

## Reproduction

Use the tested Python environment, source trees, paths and single-threaded settings in the [model snapshot instructions](../RUNS.md#model-snapshots). Place regenerated outputs in a separate folder. The original calculation reads only inspected coordinates from the synthetic input and evaluates the analytic targets independently of any posterior fits.

    folder="$work/representation"
    (
      cd "$model" || exit 1
      export PYTHONPATH="$model:$root"
      python -m benchmarks.wrapped_angular.calibration_representation --output "$work/oracle" \
        --inputs "$study/synthetic/inputs.npz"
    )
    python -m benchmarks.wrapped_angular.calibration_oracle_report \
      --output "$folder" --bundle "$work/oracle"
    python -m benchmarks.wrapped_angular.calibration_oracle_report \
      --output "$folder" --verify
    (
      cd "$model" || exit 1
      export PYTHONPATH="$model:$root"
      python -m benchmarks.wrapped_angular.calibration_oracle_dual --folder "$folder"
      python -m benchmarks.wrapped_angular.calibration_oracle_dual --folder "$folder" --verify
    )
    python -m benchmarks.wrapped_angular.calibration_oracle_plot --folder "$folder" "$work/oracle.png"

To verify the saved component rankings, set the folder to the published representation directory and run only the verification commands. The first rebuilds tables from every archived component. The witness check repeats the calculation for each group winner from gamma densities, model geometry and saved coefficients.
