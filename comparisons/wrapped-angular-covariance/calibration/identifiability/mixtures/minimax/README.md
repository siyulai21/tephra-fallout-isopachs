# How much do distant measurements improve a volume guarantee?

**Adding two distant circles can help more than greatly improving the precision of the inner survey.** At 5% relative tolerance and allowing thinning lengths up to 10,000 km, six complete circles reaching 128 km leave a worst-case volume error factor of **33.58**. Reducing the tolerance to 0.5% still leaves a factor of 28.69. Keeping the 5% tolerance and adding complete circles at 1,024 and 8,192 km brings the factor to **1.40**. Under a much shorter 300 km limit, the better pair to add is at 256 and 512 km.

These are rounded estimates of the **best attainable worst-case factor**, conditional on the [fixed design](../MINIMAX.md). A factor $c$ means an estimate lies between $V/c$ and $cV$ for the true bulk volume $V$. The upper bound comes from a rule valid on *all* admissible reports. The lower bound comes from two fields with the same reports for which every estimate must sometimes make an error at least that large.

## The observation and the assumption

The observer gets one angular **mean thickness over each entire circle** at a known equal-area radius. A reported mean $y$ in cm can differ from the true mean by up to $\epsilon y+a$. All errors can have the same sign. There is no assumed error distribution or spatial averaging benefit. The tolerances apply to the final means, including any measurement and aggregation errors.

The true means are arbitrary nonnegative mixtures of radial exponentials with lengths from 3 km to the stated maximum. The region is the full equal-area disk. A maximum of infinity allows a constant component as a limiting stress test. The experiment requires an independently known minimum volume of 25 km³. With $a>0$, zero reports could otherwise accommodate arbitrarily small positive volumes, destroying a finite multiplicative guarantee.

These assumptions are strong. The [earlier analytical experiment](../README.md) shows how even precisely measured circles can agree with a thinning class that excludes the actual volume. The present worst cases are possibilities under a class of functions. They say nothing about the frequency of such deposits in nature. A reading at a point or an average over accessible land need not estimate the specified complete-circle mean.

## One pair of indistinguishable deposits

Here the six reports are about 155.65, 127.39, 91.57, 55.02, 27.75 and 12.88 cm at radii 4, 8, 16, 32, 64 and 128 km. All six are compatible with both curves at 5% relative tolerance. In the larger field an exponential with initial amplitude about 12.32 cm thins over 10,000 km. It contributes almost all of the **28,183 km³**. The other field contains about **25 km³**. No independent upper limit on volume was imposed. Physical information about feasible eruption size or the outer deposit could exclude this example.

![The curves are close at six shared reported means. Beyond 128 km they diverge, and their cumulative volumes approach 25 and 28,183 cubic kilometres.](example.png)

For this condition the checked worst error factor lies between **33.57549 and 33.57557**. The [archived pair](certificates.zip) is in the record named `inner-L10000-e0.05-a0.json`. The exact shared reports and all positive components, including small adjustments for numerical feasibility, are present there. The printed values and plot use rounded numbers.

## Eight circles at different radii

The three sets of eight circles give all [48 pairwise contrasts](eight.csv) at the same reporting tolerance and maximum length. The numerical brackets separate in all 48. The following conclusions apply to the five specified layouts, without any optimization over placements.

* Adding the pair at 1,024 and 8,192 km to the six inner circles beats adding the pair at 256 and 512 km in all twelve comparisons allowing lengths of 3,000 km or more. The nearby pair wins the four comparisons capped at 300 km.
* A wider progression of eight radii from 2 to 4,374 km, each three times its predecessor, beats the nearby additions in all 16 comparisons and the distant additions in 14. It also changes the innermost radius. The two exceptions permit a uniform component and have only relative error. For example at 5%, the distant pair yields a factor of 1.405 against 1.630 for wider spacing.
* Equal counts do not imply equal cost or practical accessibility. These designs presume complete coverage, including thousands of kilometres from the vent.

![Eighty survey conditions grouped by relative tolerance, absolute error floor, design and maximum thinning length. Long allowed lengths and short surveys raise possible errors by more than an order of magnitude. Two cells are unresolved.](designs.png)

## Where the reporting error matters

The twelve-ring design doubles the radius successively from 4 to 8,192 km. At a fixed 5% tolerance its error factor stays between 1.052 and 1.093 across the four length assumptions **if relative precision holds even for extraordinarily small means**. The 300 km example pair shares a final report about $3.4\times10^{-15}$ cm. Such precision at the outer edge cannot be presumed in a field survey.

Adding 0.005 cm absolute tolerance changes the twelve-ring factor from 1.0715 to 1.7657 for a maximum length of 10,000 km. With a uniform component allowed, the factor becomes 1.8279. In that last case even observations at every radius with the same reporting law face a lower bound of about **1.8036**. The [reporting floor](../MINIMAX.md#analytic-controls-and-what-extra-rings-can-change) follows by comparing uniform thicknesses over the finite disk. Adding field sites and lowering an absolute reporting error address different limitations.

## Applying a checked rule

For each condition with a verified upper bound, [the estimator file](estimators.csv) lists exact rational multipliers $b_i$, one common intercept $c$ and the bound $R$ on the volume ratio. Use all rows for the condition in order of radius, and add the repeated intercept just once. In km³,

$$
U=c+\sum_i b_i y_i,\qquad
V\in[\max(25,U/R),U],\qquad
\widehat V=\max(25,U/\sqrt R).
$$

This applies only to a compatible report under the stated assumptions. An empty interval is evidence of incompatibility. A nonempty interval need not prove compatibility. Some multipliers are negative in 53 of the 78 checked rules. Clipping those multipliers would forfeit the proof of the error factor.

A direct consequence of the [derivation](../MINIMAX.md#a-sharp-worst-case-ratio) can sharpen the lower limit for a particular report. Before using $V\ge25$, the rule obeys $U\le tV+(1+\rho)aS$, with $t,\rho,S$ as in the proof. The archived estimator records $t,x,z$, from which $S=\sum_i(x_i+z_i)$. Thus one can also require $V\ge [U-(1+\rho)aS]/t$. This extra inequality changes none of the comparisons above.

## Arithmetic evidence and incomplete searches

* **78 of 80** cases passed both sides of the prescribed precision test. The largest upper-to-lower ratio between the two numerical bounds on the worst volume ratio was below 1.00000425, against a target of 1.0001. This concerns the precision of a numerical bound, independent of whether the underlying guarantee is useful.
* The two cases using only the inner six circles with 0.5% tolerance and no finite length limit stopped before the first search step was logged. Both report a nonpositive rescaling proposal. Neither record has first-round coefficients. The [original ledger](conditions.csv) preserves the gaps. They establish neither infeasibility nor a bound. The other records contain 272 logged linear-program solutions. The 80 searches and initial checks took about 60.4 CPU seconds in total. The [registered numerical follow-up](refined/) subsequently recovered both using new first-round records. The initial failures remain here.
* For each completed case, [the solver-free verifier](../../../../../../benchmarks/wrapped_angular/calibration_minimax.py) checks the two positive mixtures, every reported value and both estimator inequalities on the whole interval of allowed rates. It uses [integer and rational enclosures](../TANGENTS.md) independent of the numerical search. It checked 42,500 rate segments in total across 156 inequalities, with at most 1,011 tested segments for any one inequality and maximum depth 20. These checks remain subject to software errors.
* Of [820 nesting comparisons](nested.csv), 765 were strictly separated, six had overlapping numerical brackets and 49 depended on the two missing results. None contradicted nesting. All six overlaps involve the distant additions with an absolute tolerance of 0.005 cm and maximum lengths of 3,000 km or more. Overlap gives no exact equality claim.

## Reproduce

[Registration](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a22e1d590feeca06b95e121b51d87a820d67a665) · [Solver](../../../../../../benchmarks/wrapped_angular/calibration_minimax_solver.py) · [Archive reader](../../../../../../benchmarks/wrapped_angular/calibration_minimax_report.py) · [Source, environment and result digests](receipt.json)

From the repository root, the first command checks the complete calculation with only Python's standard library. The second checks the displayed adverse pair. To repeat the search and plotting, use the [tested environment](../../../../../../requirements-tested.txt), one numerical thread and a scratch directory. The search can resume completed conditions in the same environment. A different solver version can change the proposed witnesses.

~~~sh
python -S -m benchmarks.wrapped_angular.calibration_minimax_report --verify
python -S -m benchmarks.wrapped_angular.calibration_minimax_report --case inner-L10000-e0.05-a0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run="$PWD/results/calibration/minimax-replay"
python -m benchmarks.wrapped_angular.calibration_minimax_solver --work "$run/records"
python -S -m benchmarks.wrapped_angular.calibration_minimax_report \
  --output "$run/release" --bundle "$run/records"
python -S -m benchmarks.wrapped_angular.calibration_minimax_report --output "$run/release" --verify
python -m benchmarks.wrapped_angular.calibration_minimax_plot --output "$run/release"
python -m benchmarks.wrapped_angular.calibration_minimax_example --output "$run/release"
~~~
