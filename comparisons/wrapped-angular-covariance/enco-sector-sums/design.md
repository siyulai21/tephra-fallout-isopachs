# Can disjoint sectors distinguish the large-volume tails at Enco?

[Earlier sector bounds](../enco-moments/design.md) · [Historical input](../enco-tail/reproduce.md#restore-the-frozen-evidence)

## Why change the approach?

This is an **exploratory follow-up**. The earlier 32 sectors overlap. The registered rule kept the best single-sector probability floor within each label. Adding those probabilities would count the same field repeatedly, even for sectors that are geographically disjoint. Keep that result and all its decisions in the record.

The subsequent interpolation calculation narrowed the gap at 100 km³. The original model's floor of 0.043827677 still falls short of the tapered model's ceiling of about 0.04487859. At 10,000 km³ the normalized floor of about 0.00067029 remains below the tapered ceiling of about 0.00073984. Refining the scalar normal grid alone in the interpolation calculation cannot close the former gap. One possible next step would preserve a second direction of Gaussian dependence in the positive-part upper bound. Before undertaking that larger calculation, try a different lower bound that combines **volumes from disjoint regions of one coherent draw**. The thresholds and comparison questions were chosen with these earlier results known. No physical upper limit is implied.

## The lower bound

Fix the data and one shape and covariance label. Let $\beta=b+LZ$ be the Gaussian coefficient vector after conditioning on all historical Enco readings, with $Z$ standard normal and $LL^\top=C\preceq I$. Enco's archived fit treats one reported minimum as a point. There are no remaining interval events.

For disjoint cells indexed by $i$, let $D_i$ be the cell's equal-area measure in km² times $10^{-5}$ to convert centimetres to kilometres. Write $w_i$ for its area-average basis row, $M_i$ for its area-average deterministic log transport, and $u_i=w_iL$. Jensen's inequality within each cell implies

$$
V\ \ge\ \sum_i \exp\{m_i+u_iZ\},
\qquad m_i\le\log D_i+M_i+w_i b.
$$

Unused area contributes nonnegative volume. For any fixed nonnegative weights $\lambda_i$ summing to one, a second application of Jensen gives

$$
\log V\ge A(\lambda)+U(\lambda)Z,\qquad
A=\sum_i\lambda_i(m_i-\log\lambda_i),\qquad
U=\sum_i\lambda_i u_i.
$$

Omit zero-weight terms. The weights may depend on a label, data and a threshold, but cannot depend on $Z$. This is the weighted arithmetic-geometric mean inequality applied to each cell's volume divided by its weight. Dependence and cancellation both enter through the vector $U$. Only one such affine lower bound is required on a given draw. Taking the largest of several **probability floors** therefore remains valid without requiring a joint Gaussian CDF or an independence assumption.

Suppose $M_i\ge M_i^-$ and $w_i\in c_i\pm d_i$ componentwise. Set

$$
m_i=\log D_i+M_i^-+c_i b-d_i |b|,\quad
a=\sum_i\lambda_i c_i,\quad d=\sum_i\lambda_i d_i .
$$

The standard deviation $\|U\|$ lies between $s_-=(\sqrt{aCa^\top}-\|d\|)_+$ and $s_+=\sqrt{aCa^\top}+\|d\|$, using $\|L\|_{\rm op}\le1$. With $B=A-\log T$, use $\Phi(B/s_-)$ for $B\le0$ and $\Phi(B/s_+)$ for $B>0$. At zero chosen deviation use the indicator $1\{B>0\}$. This includes a deterministic tie at the threshold. Use the same sign convention in rechecking the 32-sector control.

## How to choose weights

Let $z\ge0$ and $h$ be a fixed vector of norm at most one in standard Gaussian coordinates. For a lower projection $\alpha_i\le u_i h$ use the softmax weights proportional to $\exp(m_i+z\alpha_i)$. Then

$$
\log\sum_i \exp(m_i+z\alpha_i)
=A+z\sum_i\lambda_i\alpha_i\le A+z\|U\|.
$$

If the left side strictly exceeds $\log T$, the exceedance probability is at least $\Phi(-z)$. This conclusion also holds when the weighted lower projection is nonpositive, since then $A>\log T$ even if $U=0$. For a probability of at least $\Phi(z)$, use upper deviations $s_i\ge\|u_i\|$ instead and weights proportional to $\exp(m_i-zs_i)$. The sufficient condition is $\log\sum_i\exp(m_i-zs_i)>\log T$, since $\sum_i\lambda_i s_i\ge\|U\|$.

Use $s_i=\|c_iL\|+\|d_i\|$ and $\alpha_i=c_iLh-\|d_i\|$. Both follow by the same norm contraction. A less conservative probability can be obtained by evaluating the combined row with $s_-,s_+$ above. **Always use the combined row for the reported probability.** A score search proposes weights only. It need not attain an optimum. Evaluate every proposed weight vector at both thresholds and take the maximum probability floor at each. This also preserves ordering in the threshold.

* Start with $\lambda$ proportional to $\exp m_i$. For $\log\sum_i\exp m_i>\log T$ also search $m_i-zs_i$.
* Otherwise search $m_i+z\alpha_i$ separately along the normalized row $aL$ of the starting weights and the normalized row $c_iL$ of the cell with greatest individual lower probability at that threshold. Use the first tie in increasing radius then angle. Use the zero vector for zero norm. For each of these two searches use its proposed weights for one further update of the direction to the normalized combined row, then repeat the search once.
* For a decreasing score keep the largest passing $z$. For a projection score starting below the threshold keep the smallest passing $z$. The latter score is convex in $z$ so the nonpassing set is an interval containing zero, even for mixed projection signs. Use 16 bisections on $[0,16]$. If no transition is present propose the written endpoint 16. Include the maximum individual cell floor as a control as well as the original 32-sector floor.

All results are in ordinary floating point. Compute sums and weights after subtracting the maximum log term. Renormalize and drop any underflowed weight. Such dropping proposes another simplex vector and the combined-row check must use its actual entropy. Work in log probabilities when combining labels. Check the projection certificate whenever its inequality has at least $10^{-8}$ log slack. Treat differences up to $10^{-8}$ in log probability as numerically unresolved. This tolerance is a sensitivity assumption, without certified arithmetic.

## Area averages and transport alternatives

Use the same equal-area, determinant-one axis convention and spherical taper as the earlier sector study. Relative to each transport bearing, use the 16 adjacent angular bands with edges in degrees

    −90 −55 −32 −20 −12 −7 −4 −2 0 2 4 7 12 20 32 55 90

and the 15 radial bands with edges in km

    12 18 26 38 55 80 115 165 235 335 475 670 950 1340 1900 2700

The resulting 240 cells have disjoint interiors. Retain east and west offsets separately. Require the smallest radius to exceed or equal the inner continuation radius and the largest to lie below the spherical rim. Use 1,024 equal radial subdivisions per band, with exact area weights from differences of squared radii. Apply the [sector radial bounds](../../../benchmarks/wrapped_angular/sector_probability.py) to every harmonic. For midpoint angle $\theta$ measured in radians relative to bearing $a$ and half-width $h$, the angular factor for harmonic $j$ is the cosine or sine of $j(a+\theta)$ times $\sin(jh)/(jh)$, with the continuous value one for the constant. Scale the radius of each coefficient enclosure by the absolute value of its angular factor.

Use the same lower bound for the area average of log transport as in the earlier sector calculation. Replace the symmetric angular average of $\cos$ by $\cos\theta\,\sin(h)/h$ and its minimum by $\cos(|\theta|+h)$. Both are nonnegative on this partition. Thus the existing lower bounds on the along-bearing term remain valid. For the cubic dilution use the minimum cosine and opposing variance at most one. For the finite and long dilution terms use the average cosine and concavity of the logarithm. Retain the earlier $10^{-12}$ basis and $10^{-10}$ transport allowances.

Use three independent calculations with the original crosswind-polar field, planar normalization and tapered advection. Planar normalization subtracts $\alpha s(1-\sqrt{1-e^2})$ from the log transport, with core scale $s$, eccentricity $e$ and $\alpha=1/(\mathrm{reach}\,(1-e))$. Tapering instead multiplies the advective term by $1-s/\sqrt{r^2+s^2}$. All three use the same basis conditional on geometry, while the fitted coefficients, label weights and chosen sectors must be recomputed for each law. The normalized case retains the effects of the spherical taper, the dilution mixture and the Gaussian field. The analytic planar shift alone does not prescribe its integrated volume.

## Bounded pilot and comparisons

1. Use the historical 42 Enco readings and the complete prior at both 100 and 10,000 km³. Recompute all 225,792 weights and [32-sector controls](../enco-moments/lower.csv) per transport with 4,096 radial subdivisions per earlier sector. Require agreement within $10^{-8}$ in log probability. Verify matching modes, inputs and thresholds before comparing with the previously calculated interpolation ceilings.
2. In each of the 256 covariance groups select the union of three lists of 16 labels each. Rank first by descending probability weight $w$ and separately at each threshold by descending $wp(1-p)$ for the earlier conditional sector floor $p$. Break ties by increasing prior shape index. This tests labels with both substantial mass and nontrivial earlier floors. There are at most 12,288 selected labels per transport. The selection cannot be used to estimate the mean improvement across labels.
3. Apply the disjoint-cell comparisons to the selected labels. Retain the earlier floor on every other label and take the greater of old and new on selected labels. **Keep the complete denominator.** This gives a full-law floor, even for this bounded pilot. Publish selection counts and mass, old and updated floors and the contribution of selected labels separately. Preserve all label identifiers and the winning rule and log probability among selected labels. Check the identity between direct summation and the earlier total plus weighted gains.
4. Require every resulting lower bound to stay below its corresponding upper limit and check threshold monotonicity. Report pairwise separation only if the lower bound of one law exceeds the upper bound of the other beyond the stated tolerance. Record unresolved comparisons explicitly. A floor above 0.025 places the model's 97.5th percentile above that threshold. A floor below 0.025 cannot locate it. Preserve earlier decisions alongside any stronger conclusions. No historical fits, catalogue values or comparison cases change. A larger survey or direction search would require a further protocol.

## Controls before reading survey results

* For exact cells with a common slope, the softmax of the means recovers the exact lognormal probability. Include deterministic zero variance, strict equality and either sign of the margin. Check invariance to splitting a cell into subcells of identical log thickness and to redistributing area accordingly.
* For slopes $+1,-1$ with equal deterministic terms, $V=2\cosh Z$. Its strict tail is one for $T\le 2$ and $2\Phi(-\operatorname{arcosh}(T/2))$ above. Check cancellation, a negative projection, a zero projection, the two directions and the difference between a single affine floor and the exact two-sided tail. Include a duplicate-area example where adding overlapping sectors fails.
* Check the projection inequalities and total Gaussian variance by direct matrix multiplication for a coupled multivariate example. Test uncertainty in the mean and basis by evaluating signed perturbations. Compare the offset-cell transport and basis bounds to a separate high-order integration of the production functions on a manufactured geometry, with a nonunit axis factor, nonzero local support, both powers, distinct bearings, a near-axis and an extreme outer wedge, and all three transports.
* Validate union size, tie resolution, duplicate rejection, weight normalization, unchanged unselected labels, shape indexing, threshold ordering, consistency of gains and complete-denominator arithmetic on synthetic data. Keep CPU and memory observations for the pilot and stop on any failed control.
