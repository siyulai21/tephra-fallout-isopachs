# Can the revised transport laws resolve the Pollena tail failure?

[Complete-disk upper bounds](../enco-envelope/design.md) · [Tilted sector lower bounds](../enco-tilt/design.md) · [Archived probabilities](../continuous-volume/retained.csv) · [Point-data screening](../enco-tail/methods.md#full-enco-mixture-and-screening)

The Pollena eruption of AD 472 passed the archived numerical checks. The finite sample nevertheless missed a large tail in the model. In the ongoing tilted-sector study, the original continuous expectation already has a lower bound above 57 million km³. The much smaller lower bounds for the revised laws alone cannot order the expectations. Test the two revisions with an upper bound covering the entire Earth. This case was chosen for a known failure. It remains development evidence.

## Fixed data and calculations

Use only Vesuvius–Pollena in the [29-survey edition](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4). The historical fitting file has SHA-256 8f4a996ee32fca3b9fbf7804c5f63ddecc0799256e8052d067d6e14590e72535. Keep the 123 training records, including 86 minima fitted at their stated values, the vent, local support, prior, covariance, regularization and reported observation errors. There are no latent upper or interval readings. The historical treatment of minima is a substantial geological assumption.

1. For each of planar normalization and tapered advection, apply the earlier [whole-disk method](../enco-envelope/design.md) to all 225,792 components at both registered resolutions. Keep 32 and 64 bearings with the same nested radial partitions, including the innermost continuation boundary if distinct. Keep both results and all annular contributions.
2. Compare the corrected full upper bounds with the original **full** expectation lower bound, first 1,408 km³ from the [earlier disjoint-band calculation](../enco-censored/bounded-surveys.csv), then the larger bound from the ten-survey tilt study. Compare the two corrected expectations to one another only by matching each upper bound with the other law's full lower bound. A smaller upper bound alone cannot establish an ordering. The earlier 256- and 512-subdivision original floors will both be retained. The corrected tilted floors use 256 subdivisions.
3. Use Markov's inequality at 10,000 km³, 1,000,000 km³ and the volume of a sphere with the surface area of Earth. Compare against the original continuous-sector lower probabilities at 4,096 radial subdivisions, adjusting each population as specified below. Use strict exceedance throughout. Retain every inconclusive result.
4. Make no changes to published fits, field choices, spatial validation or numerical stopping criteria. This experiment concerns the model's tail. Neither the estimated expectation nor a bound on it supplies an estimate of erupted volume.

## Keep the three posterior populations distinct

Let $A$ be the complete component set, $S$ the first-stage prefix and $R$ the final retained subset. For each of the three transport laws, independently reconstruct the complete Gaussian point likelihood and the corresponding normalized component probabilities. The first stage sorts weights in descending order and includes at least 96 components, stopping at cumulative mass 0.99999 or at exhaustion. Renormalize inside that prefix. The second stage keeps only weights **strictly greater than** $10^{-8}$ in the renormalized prefix. No additional latent readings are drawn in these point-only posteriors.

Report counts and probabilities of $A\setminus S$, $S\setminus R$ and $R$ under the full component weights. Report the second loss also as a fraction of $S$. Require reconstruction of the original archived prefix size, retained size and first-stage mass, and the [point audit](../enco-tail/point-wedges.csv) retained mass. Check the final sorted weights against the signed posterior. A numerical threshold ambiguity must be investigated. The two revised populations are idealized restrictions of their corresponding full point laws under these rules. Their membership is derived from the pre-screen weights. Do not imply final Monte Carlo samples are themselves exact representations of those populations.

For any of $G=A,S,R$ write $p_G=\Pr(G)$ under the relevant full point law. Let $L_R(T)$ be the earlier lower bound on $\Pr(V>T\mid R)$ under the **original** law. Because $R\subseteq G$, a valid lower bound under the corresponding original population is

$$
L_G(T)=\frac{p_R}{p_G} L_R(T).
$$

For any revised law with full expectation ceiling $U$, nonnegativity implies

$$
E[V\mid G]\le U/p_G,\qquad
\Pr(V>T\mid G)\le\min\{1,U/(T p_G)\}.
$$

These finite bounds use each law's own $p_G$. They do not assume the same components survive in different models. A corresponding lower bound on the original expectation in population $G$ follows by integrating the stepwise lower survival function,

$$
E[V\mid G]\ge\sum_{j=1}^3 (T_j-T_{j-1}) L_G(T_j),\qquad T_0=0.
$$

Use this lower bound at each stage, retaining stronger independent bounds for the full population where available. Never transfer the original full expectation lower bound directly to a screened population. The magnitude of the probability removed does not by itself control the change in expectation.

## Independent checks

Reproduce file and training identities, component counts, selected counts and both stages of mass accounting. Cross-check the first-stage weights against the production point screen and the second stage against a separate implementation of the point calculation. Inspect any difference at the thresholds. Check that both meshes have the area of the full authalic disk. Require every coarser annulus to dominate the sum of its finer children within rounding. Reuse the earlier geometry and Gaussian controls and verify each full corrected lower bound against its ceiling. Test the stage transfers in small finite mixtures with distinct retained subsets and extreme omitted values. Retain discrepancies, unsuccessful attempts and overlapping bounds. Numerical inequalities refer to real arithmetic before binary64 rounding.
