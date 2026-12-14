# A sharper expectation check for bounded surveys

[Initial design](../enco-censored/design.md) · [Initial results](../enco-censored/README.md) · [Area-averaged basis enclosures](../../../benchmarks/wrapped_angular/sector_probability.py)

The first check gave a large lower bound on expected volume for Enco and Pollena. For most of the eight bounded surveys the result was inconclusive. A single event box chosen only for probability can exclude the most influential potential observations. The earlier calculation also discarded posterior variance and charged each component for the worst residual over all directions. Test whether a sharper, mathematically independent calculation detects extreme expectations while preserving all observed constraints.

## Fixed scope

Use the same archived inputs and the same 225,792 components for Pirehueico, Sakurajima Bunmei, Hudson, Askja, Sakurajima Satsuma, Huilo, Neltume, Sakurajima An-ei and the point controls Enco and Pollena. Keep all observation, dependence and regularization conventions in the [earlier design](../enco-censored/design.md). No location is replicated or discarded. Exact coordinate coincidences, including point and event overlaps, must reproduce the previous check. Continue to treat these surveys as development evidence.

Evaluate the original transport law and both existing experimental changes. Use disjoint 50 km bands from 100 to 1,250 km outside the inner continuation, as in the first study. Try half-angles 0.5°, 2°, 5°, 9° and 15° centred at each component's transport bearing. Maximize *within* each band and component over angular widths. Add the chosen contributions across disjoint radial bands. Include a separate fixed 0.5° calculation to distinguish the improvement at fixed angular coverage from the gain by varying coverage. For the sector enclosures use 256 radial cells and repeat with 512 for every survey under the archived kernel. Each resolution must independently give a valid bound. Keep both results and investigate any loss of more than 1% on refinement.

Compare each bound with its predecessor and with the corrected global ceilings where available. A new lower bound is informative about the ordering of expectations only when it exceeds the alternative upper bound. Do not interpret changes in the lower bound as differences in the actual expectation, or infer a quantile or event probability from them. In particular, a low bound leaves the upper tail unresolved.

## Conditional identity

Fix a shape and covariance, suppressing its index. Let $y$ denote the measured point logs. Use the Cholesky blocks $L,G,H$ of the full observation covariance from the [previous derivation](../enco-censored/design.md#joint-likelihood-bound). Let $P$ and $T$ be the point and event blocks of the whitened basis,

$$
\begin{bmatrix}P\\T\end{bmatrix}
=\begin{bmatrix}L&0\\G&H\end{bmatrix}^{-1}B.
$$

Write $b=P^\top L^{-1}(y-m_E)$ and $C=I-P^\top P$. Conditional only on the point observations, the coefficient mean is $b$ and its covariance is $C$. The event logs have the form $u=\mu+Hv$ with $v$ standard normal. The coefficients can be written $b+T^\top v+\eta$ where $\eta$ is independent of $v$ with covariance $C-T^\top T\succeq0$. This follows by conditioning a joint Gaussian on the whitened observations.

Let $M$ be the area average of the log-transport mean on a sector and $w$ the corresponding averaged basis column. Let $A$ be the allowed event rectangle and $D$ the sector area in km² times $10^{-5}$ for conversion from centimetres. Apply Jensen's inequality in area to the volume on this sector. Integrating the exponential of the resulting average log field over the Gaussian coefficients gives

$$
E[V_{\rm sector}\,\mathbf1_A(u)\mid y]\ \ge\
D\exp(M+w^\top b+\tfrac12 w^\top C w)
\Pr_{u\sim N(\mu+HTw,HH^\top)}(u\in A).
$$

This identity for the right-hand average follows by completing the square in $v$, shifting its mean by $Tw$. The shift applies only to a Gaussian integral. No shifted reading is entered in the evidence or the fit.

## A bound uniform over the enclosed basis

Use the [sector calculation](../../../benchmarks/wrapped_angular/sector_probability.py) to obtain $M\ge M_0$ and $w=c+d$ with $|d|\le e$ coordinatewise. For the tilted mean $\mu'=\mu+HTc$ choose the same finite interior box rule as before. Denote its centre by $a$, its Jensen log probability by $J$ and $z=H^{-1}(a-\mu')$. Keep that box fixed as $d$ varies. For the actual tilted mean the box log probability floor becomes

$$
J+z^\top Td-\tfrac12\lVert Td\rVert^2.
$$

Combining this with the variance term gives the quadratic remainder $\tfrac12d^\top(C-T^\top T)d\ge0$. Drop only that remainder and bound the remaining linear term over the box of possible basis values. A lower bound on the logarithm of the joint sector numerator is

$$
\log D + M_0 + c^\top b + \tfrac12c^\top C c + J
-e^\top\left| b+C c+T^\top z \right|.
$$

The implementation may replace the last penalty by the larger $\lVert e\rVert(\lVert b\rVert + \lVert c\rVert+\lVert z\rVert)$, since $C\preceq I$ and $T^\top T\preceq C$. Report which option was used. With no bounded observations the $J$ and $T^\top z$ terms vanish. Combine numerators over all components with their original point-likelihood weights $a_i$ in log space. Use the *untilted* joint probability upper bound $\sum_i a_i U_i$ in the denominator, as in the first study.

## Independent checks and failure conditions

- Compare the exponential-tilt expression against low-dimensional direct integration for correlated upper and interval events, including coincident rows and rare observations. Check its point-only limit, PSD assumptions and the identity for a perturbed averaged basis inside its enclosure.
- Verify representative sector averages using direct positive quadrature of the original geometry routines, with bearings in different quadrants and both active and inactive local directional support. Check widths and physical disk limits before averaging.
- Reproduce the original event denominator, input identities and held row order. Include all component log weights even where individual probabilities underflow. Do not exponentiate a large log moment until the reporting stage.
- Retain inconclusive, negative and numerical results. If malformed covariance, unmatched inputs, crossing probability bounds, a sector outside the physical disk or a discrepancy with direct checks is found, investigate before interpretation. All mathematical bounds precede floating point rounding.
