# How far can planar normalization move a posterior probability?

[Earlier point-data identity](../enco-tail/methods.md#what-planar-normalization-changes-after-fitting) · [Two censored readings](../enco-huilo/design.md) · [Conditional convex order](../enco-convex-events/design.md)

## Scope and questions

This is an exploratory follow-up. The original and planar-normalized transports already have widely separated mean volumes at Enco. Under the original transport at Huilo, the full posterior mean exceeds 26,121 km³ and the probability of more than 100 km³ is below 0.01. How large a probability change remains possible for **any fixed field event** under this prior adjustment? Check how much a bound improves when the event is rare. Estimate no eruptive volume from these results.

Use Enco as the point-only control, Huilo as the two-reading comparison, and Satsuma as the corresponding two-upper-limit control. Freeze the survey, model geometry and all 225,792 labels from the same [historical revision](../enco-tail/reproduce.md#restore-the-frozen-evidence) as before. Keep the stored angular variances even where a fresh geometry calculation differs at Satsuma. Enco has 42 point readings, Huilo has 37 readings with one upper limit and one interval, and Satsuma has 57 with two upper limits. The one Enco minimum and five Satsuma minima enter at their recorded endpoints. Repeat the input, row, vent, continuation, packet and covariance checks of the preceding studies. The likelihood includes independent reading variance, preservation variation and the diagonal addition of $10^{-9}$. Do not screen labels, substitute stored mixture weights, remove small probability components or change the data.

Call the original posterior $P$, the planar-normalized one $Q$. Check the marginal likelihood ratio for the observed readings, the variation distance between label distributions, the distance or bounds for the complete labelled state, and what follows for the distribution of a **common** regional field functional. Also compute a full posterior upper bound on mean volume for normalized Huilo. No change to tapering or the independent-volume prior is studied. These inputs were already used for development. Agreement with the observed readings cannot validate performance on new surveys.

## A common likelihood

For label $i$, planar normalization subtracts the constant $\delta_i=\alpha_i s_i(1-\sqrt{1-e_i^2})$ from log transport. The amplitude column of every basis row is 4. Use the coefficient coordinates of the original law, so the normalized model replaces the standard Gaussian prior by one with mean $-\delta_i e_0/4$, where $e_0$ selects its first coordinate. The conditional likelihood of all readings, the map from the state to the field, the prior label masses and the physical geometry now agree. Keep the latent bounded readings as part of the state.

After exact point readings but before the event $A$ on censored readings, let $\beta\sim N(b_i,C_i)$ in the original coordinates. With $u=\delta_i/4$, the shifted conditional Gaussian has the same covariance, mean $b_i-uC_ie_0$, and log point-evidence change

$$
-u b_{i,0}-u^2(1-C_{i,00})/2.
$$

The mean of residual readings changes by $-u\operatorname{Cov}(Y,\beta_0)$, with the covariance computed after conditioning on points alone. This follows by multiplying the common-coordinate density by $\exp(-u\beta_0-u^2/2)$. Check every identity against direct conditioning with the revised deterministic transport. The directly fitted revised coefficient mean requires **subtracting** $u e_0$ to enter the common coordinates.

## A probability comparison within one label

For $d=|u|\sqrt{C_{i,00}}>0$, write $X=-\operatorname{sign}(u)(\beta_0-b_{i,0})/\sqrt{C_{i,00}}$. It is standard normal after points and before $A$. Vary the tilt $\theta$ from zero to $d$. At each $\theta$ the within-label posterior is the same joint Gaussian tilted by $\exp(\theta X)$ and conditioned on the fixed convex event $A$. Before the event, $X$ has mean $\theta$ and variance one. With no bounded readings let $A$ be the whole space. Assume positive probability for every event used to define a conditional law. A label of zero prior or zero event probability has no posterior mass at either endpoint. If $d=0$, the likelihood ratio is constant at a fixed label.

Every polynomial in the Gaussian variables times $e^{d|X|}$ is integrable. On the compact parameter interval this dominates the unnormalized density and its derivatives with respect to the starting Gaussian law, including after multiplication by the event indicator. Its positive mass has a positive minimum by continuity. Normalized densities are therefore continuously differentiable in $L^1$ with derivative $(X-m_\theta)$ times the density, where $m_\theta=E_\theta[X\mid A]$. This gives an absolutely continuous path in total variation. The finite collection of label weights is smooth as well. The conditional centroid changes along the path, with

$$
m_\theta'=\operatorname{Var}_\theta(X\mid A)\le1.
$$

Here and below use [the scalar convex comparison](../enco-convex-events/design.md#scalar-convex-order-within-one-label) for each tilted Gaussian, comparing $X-m_\theta$ under the event with a standard normal $G$. Squaring gives the variance inequality. For an arbitrary fixed state event $B$, put $p(\theta)=P_\theta(B\mid i,A)$. The derivative is

$$
p'(\theta)=E_\theta[(X-m_\theta)\mathbf1_B\mid A]\le a p(\theta)+E[(G-a)_+].
$$

Choose $a=\Phi^{-1}(1-p)$, with $\Phi$ and $\phi$ denoting the standard normal CDF and density. This gives $p'\le\phi(\Phi^{-1}p)$. Applying the same inequality to the complement gives the opposite sign. Interior probabilities stay interior by equivalence of the tilted laws, so integration bounds the absolute change of $\Phi^{-1}p$ by $d$. Zero and one remain fixed. In particular

$$
Q(B\mid i)\le G_d(P(B\mid i)),\qquad G_d(x)=\Phi\big(\Phi^{-1}(x)+d\big).
$$

The two laws can be exchanged. For points alone Gaussian half-spaces in $X$ attain the curve at every $x$. Conditioning on a convex event can make it conservative. There is no such assertion for general nonconvex events.

## Restoring the label probabilities

Let $p_i,q_i$ be the **separately normalized** posterior masses of label $i$ including the joint probability of its bounded event. For $a,b\ge0$ define

$$
R(a,b,d)=\max_{0\le x\le1}\{bG_d(x)-ax\}.
$$

At $d=0$ use $(b-a)_+$. At $a=0$ use $b$ and at $b=0$ use zero. Otherwise the derivative vanishes at $x=\Phi(h)$ with $h=(\log b-\log a)/d-d/2$, giving $R=b\Phi(h+d)-a\Phi(h)$. The maximizer follows from decreasing slope. For the complete state,

$$
\tfrac12\sum_i |q_i-p_i|\le\operatorname{TV}(P,Q)\le\sum_i R(p_i,q_i,d_i).
$$

The left event selects only labels. In the point case the right side is exact because a labelled event can use a different optimizing half-space within each label. A measurable map of that state, such as the regional field or its integral, inherits the upper bound. It need not inherit either equality or the label-based lower bound. This argument is about a fixed common event. It does not bound the displacement of an integral of a pointwise quantile map, the value of an unbounded mean or the difference between model-specific posterior decisions.

For a separate check, the conditional affinity $\int\sqrt{dP_i\,dQ_i}$ is at least $\exp(-d_i^2/8)$, with equality for a pure Gaussian shift. Indeed if $K$ is the conditional log moment generating function of $X$ before tilting, the log affinity is $K(d/2)-[K(0)+K(d)]/2$ and $K''\le1$ throughout. Summing with $\sqrt{p_iq_i}$ gives an affinity lower bound $\rho$ and therefore $\operatorname{TV}(P,Q)\le\sqrt{1-\rho^2}$ by Cauchy–Schwarz.

Use [the paired event brackets](../enco-huilo/design.md) at 64 and 256 subdivisions to enclose each unnormalized mass and total evidence. Publish both resolutions, keeping 256 as the main comparison. For interval weights divide each lower mass by its law's total upper evidence and vice versa, capping individual probabilities at one. Bound label variation via positive parts in both directions. In the upper for complete TV use $p_i^-,q_i^+$ since $R$ decreases in the first argument and increases in the second. Repeat in reverse, retaining the smaller upper. Use both lower endpoints for the affinity control. Preserve both sources of discrepancy including label movement.

## Targeted transfer of an event bound

For any $\lambda\ge0$ and any event with $P(B)\le r$,

$$
Q(B)\le\lambda r+\sum_i R(\lambda p_i^-,q_i^+,d_i).
$$

This follows by subtracting $\lambda P(B)$, then maximizing in each label separately. Use the four previous volume thresholds at 100, 10,000, one million and Earth volume. At Enco transfer the normalized ceilings from [interpolation](../enco-interpolation/decisions.csv) to the original law, and use the [sector results](../enco-sector-sums/probabilities.csv) and earlier floors and ceilings to check a lower bound on volume TV. At Huilo and Satsuma transfer the original full-posterior ceilings from the [convex-event study](../enco-convex-events/decisions.csv) to the normalized law. Require matching input, mode and law. Preserve unresolved transfers. A ceiling below 0.025 places the 97.5th percentile at or below the given threshold.

Retain the best evaluated upper, including one, $r+\operatorname{TV}_{\rm upper}$, and the dual bound at $\lambda=1$. Search $\log\lambda\in[-32,32]$ by 28 bisections of the decreasing implied mass $\sum_i p_i^- x_i(\lambda)$ against $r$, where each $x_i$ maximizes its own term. At an exact tie in a zero-shift term use zero for this search. Include both final endpoints. A jump at a zero-shift term or an unbracketed optimum never licenses an extrapolated bound. Every chosen $\lambda$ gives an upper irrespective of search accuracy. Handle $r=0,1$ explicitly.

## Mean and numerical controls

At Huilo use the normalized transport and the [2,112 perturbed vertices](../enco-interpolation/design.md) on the complete disk, four subdivisions per coordinate, 64 radial error strips. For every label upper-bound $E[V\mathbf1_A\mid\text{points},i]$ by $E[V\mid\text{points},i]$ before multiplying by its point evidence and prior weight. Sum these nonnegative terms and divide by the **lower** total evidence including the event. Compare to the [earlier original mean floor](../enco-huilo/populations.csv). A loose result does not imply equality. Keep all previous conclusions.

* Verify the derivative and transfer on manufactured Gaussian shifts, exact ties, unequal label masses including zero masses, very small shifts, and a one-sided Gaussian event with correlated intercept. Use direct positive integration. Include a disconnected event such as $|X|>3$ where the bound can fail. Demonstrate that omitting discrete reweighting can miss variation and that state and marginal variation can differ.
* Guard cancellation and underflow in $R$. Compute probabilities on the small-tail side, using logarithmic differences where appropriate. Independently bracket the increment above $(b-a)_+$ from its derivative for $d>0$,

$$
\frac{\partial R}{\partial d}=\frac{\sqrt{ab}}{\sqrt{2\pi}}\exp\left(-\frac{\log^2(b/a)}{2d^2}-\frac{d^2}{8}\right).
$$

  For $a,b>0$ the derivative is unimodal. At zero use the right limit $\sqrt{ab}/\sqrt{2\pi}$ if $a=b$, zero otherwise. If either weight is zero the derivative is zero throughout. Use its endpoint values and the possible interior peak at $d=\sqrt{2|\log(b/a)|}$ on 32 and 128 equal subintervals to check the full Enco state TV independently. For unresolved individual subtractions enclose the increment between zero and $\min(a,b)[2\Phi(d/2)-1]$. Indeed $bG_d(x)-ax-(b-a)_+\le\min(a,b)(G_d(x)-x)$ and the unweighted difference is maximized at $x=\Phi(-d/2)$. Keep a separate arithmetic uncertainty total. The search uses the conservative endpoint. Tiny probabilities must never be silently interpreted as structural zeros.
* Match Enco’s [known log evidence ratio and label TV](../enco-tail/normalization.json) and the original two-event evidence brackets at Huilo and Satsuma. Check order-128 bivariate reference probabilities under both laws using separate conditioning, the same CDF transform and the common archived geometry. Verify the point and coefficient identities, covariance invariance and label priors. Retain exact formula, numerical bracket and reference estimate as distinct claims.
* Check the vertex calculation on a manufactured geometry and reproduce the previous Enco normalized first-moment ceiling with the same 2,112 vertices and settings as the Huilo comparison. Verify both surfaces use the same physical area convention and positive integrated weights. Preserve CPU, input and code references and per-group mass totals. No field outputs before manufactured controls pass. Investigate component log discrepancies above $10^{-7}$, aggregate or spatial discrepancies above $10^{-8}$, and every change in a conclusion inside those margins. Use absolute probability differences and log differences for positive integrals. Report strict separations only beyond these numerical sensitivities. No proof of directed rounding is assumed.
