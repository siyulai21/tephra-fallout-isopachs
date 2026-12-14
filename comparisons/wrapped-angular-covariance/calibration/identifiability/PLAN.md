# Can the survey distinguish a change of diffuse tail?

This mathematical check uses the [frozen synthetic design](../DESIGN.md), independent of reconstruction scores, fitted parameters and simulated volumes. The long tail and observation thresholds are specified there. This study introduces three alternatives. Its results describe a specified set of statistical experiments, with no claim about the frequency of these fields or a physically likely volume.

## Two possible fields at a time

Use the same 25 km³ narrow pulse, orientation, vent, WGS84 equal-area disk and angular law as the diffuse design. Its broad pulse has $p=2$, $L=1250$ km and $V=25$ km³. Compare this original field separately with each $\lambda\in\{0.5,1.5,2\}$, holding broad-pulse thickness at the vent fixed by replacing

$$
 L\longmapsto\lambda L,\qquad
 V\longmapsto V_\lambda=V\lambda^2\,
 \frac{P(2,D/(\lambda L))}{P(2,D/L)}.
$$

Here $P$ is the regularized lower incomplete gamma function and $D$ the disk radius. This changes the broad thickness at radius $r$ by exactly the factor $\exp[(1-1/\lambda)r/L]$. The two total volumes are 50 and $25+V_\lambda$. Check the normalization independently by radial integration and the thickness ratio at every site.

## What can the estimator observe?

Condition separately on each of the three preregistered layouts. Use the rounded coordinates and world-frame orientation of that layout, including all site identities and planned masks. Consider repeated idealized measurements with **fresh independent** normal log scatter of standard deviation $\sigma=0.40$ at each site. The estimator may know the complete plan, the two possible fields including their shared orientation, and the measurement and reporting laws. It observes the reports for the specified arm, including their positions and flags. It has no access to the field label, noise realizations, a random seed that reveals those noises, or other independent measurements. The design indices identify fixed layouts for this calculation. A deterministic benchmark regenerated from a known seed would reveal its own hidden data. This experiment randomizes the scatter conditional on the layout.

For each position, let $Y$ have original mean $\mu$ and alternative mean $\nu$ in log centimetres. In the full inspected arm, values rounded to ten decimal places below $\log(0.2)$ generate an upper flag. For the capped arm rounded values at or above $\log(100)$ additionally generate a reported minimum. Evaluate an **at least as informative** experiment observing $Y$ without rounding between $a=\log(0.2)-10^{-10}$ and $b=\log(100)+10^{-10}$ for capped, or $b=+\infty$ otherwise. Observe flags outside that interval. Every real report in the design can be obtained from this more informative version by rounding and applying the actual thresholds. The random, sector and truncated arms have deterministic masks conditional on the layout. Use the corresponding subsets of the inspected law.

The detected arm loses all upper flags. With the complete sampling frame and row IDs, the missing positions themselves encode nondetections. Count-control keeps a random subset with size equal to the number of detections. Its sample size also encodes evidence. Treat the full permutation as known. Both arms and indeed all seven arms together, when built from the same readings, can be generated from the inspected reports. Apply its upper bound by data processing. Do not pretend that these are additional independent observations or that a detected subset can be fixed before observing its thicknesses. If an actual estimator lacks the full sampling plan, the same impossibility bound continues to apply.

## Independent analytic ceiling on distinguishability

Write $P_0,P_1$ for the two survey laws, $d=\|P_0-P_1\|_{\rm TV}$ for total variation, and $A=\int\sqrt{dP_0\,dP_1}$ for the affinity. Before any censoring, $d_G=2\Phi(\|\boldsymbol\nu-\boldsymbol\mu\|/(2\sigma))-1$ by the normal likelihood ratio test. Censoring cannot increase this distance. For the more informative reporting experiment the affinity is a product over sites. With $m=(\mu+\nu)/2$, the single-site affinity is

$$
\sqrt{\Phi((a-\mu)/\sigma)\Phi((a-\nu)/\sigma)}
+\sqrt{\Phi((\mu-b)/\sigma)\Phi((\nu-b)/\sigma)}
+e^{-(\nu-\mu)^2/(8\sigma^2)}
 \left[\Phi((b-m)/\sigma)-\Phi((a-m)/\sigma)\right].
$$

By Cauchy–Schwarz, $d\le\sqrt{1-A^2}$. Use the smaller of this and $d_G$ for the analytic ceiling. Check the affinity against independent scalar quadrature over the continuous observations. Require maximum absolute discrepancy below $10^{-9}$. Record the exact Gaussian distance for every design even if an independent calculation fails.

## Sharper numerical overlap bracket

For each of the five fixed designs (inspected, capped, random, sector, truncated), three layouts and three alternatives, enclose the distance under the more informative reporting experiment. Repeat for the nine fully uncensored controls on all 96 positions. Work with the overlap $1-d=\int\min(dP_0,dP_1)$. The log likelihood ratio $Z=\log(dP_1/dP_0)$ is a sum. Each continuous contribution is $(\nu-\mu)(Y-m)/\sigma^2$. For a flag use the log ratio of the corresponding normal tail probabilities.

Round each contribution to the nearest multiple of a common $h$. Compute the bin probabilities under each law separately by exact Gaussian CDF differences and add the flag masses in their own bins. For the continuous part only, discard observations beyond the interval from $\min(\mu,\nu)-8\sigma$ to $\max(\mu,\nu)+8\sigma$. Each survey loses at most $2n\Phi(-8)$ under either law by the union bound over its $n$ positions. Retain this possible overlap in the upper bound. Convolve the site histograms under independence to get masses $p_k,q_k$ at summed bin $k$ under the original and alternative laws.

On the outcomes in bin $k$ the exact likelihood ratio belongs to $[l,u]=[\exp(kh-nh/2),\exp(kh+nh/2)]$. The overlap there is at most $\min(p_k,q_k)$. If $u\le1$ it equals $q_k$ and if $l\ge1$ it equals $p_k$. Otherwise the chord below the concave function $x\mapsto\min(1,x)$ gives the lower bound

$$
\frac{l(u-1)p_k+(1-l)q_k}{u-l}.
$$

Sum these bounds and take complements to enclose total variation. The lower endpoint describes the more informative experiment only. Its **upper** endpoint also applies to the actual design. Use $h=0.002$ and $0.001$ and require the intervals to overlap within $10^{-8}$. For every convolution check that the sum matches the product of the individual input masses and that total negative mass from floating-point oscillation is below $10^{-9}$ before setting those negative entries to zero. Require these mass errors below $10^{-9}$ and report the maximum. For reported distance bounds pad by $10^{-8}$ on each side. Check the nine uncensored distances against their exact Gaussian values and all brackets for consistency with the analytic upper bound and the affinity lower bound $1-A$. Report any numerical failure. If these checks fail, retain the analytics separately and withhold a sharpened claim. The inequalities hold in exact arithmetic. Neither padding nor agreement between calculations certifies a floating-point implementation.

## Consequences for any procedure

Use $B$ equal to the analytic ceiling and separately its minimum with the finer numerical upper endpoint. Set $g=|\log[(25+V_\lambda)/50]|$. For any estimator of log volume the larger of its two expected absolute errors is at least $g(1-B)/2$. Its larger probability of absolute error at least $g/2$ is at least $(1-B)/2$. These follow from the triangle inequality on the common probability mass, or a two-point testing argument. Report the corresponding multiplicative error $\exp(g/2)$.

If an interval covers the true volume with probability at least 0.95 **under each law** over repeated noise realizations, then under either law its probability of covering both totals is at least $\max(0,0.90-B)$. Its mean log width under either law is therefore at least $g\max(0,0.90-B)$. These are necessary conditions for coverage uniformly over the two specified fields. They are not calibration tests of a particular posterior and they do not require any one reported credible interval to include both totals. No posterior or model change follows from this experiment alone.
