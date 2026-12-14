# When is the generic count sharp?

The [finite-evaluation result](PROBES.md) concerns a single coherent log field with common geometry on an open exterior annulus. The 127-probe count for a fixed pair of laws is a sharp **generic worst-case threshold** when local support is active. Here “generic” uses area measure on the Cartesian product of the annulus. It concerns equality of total variation in the exact mathematical model, with no implied stability.

## A lower example for every smaller count

At any registered scale $s>3$ km with positive local support, the 126 correction columns are independent on the annulus. Separate the constant, cosine and sine coefficients in angle. The angular mean has the global intercept and seven radial bands. In a vanishing linear combination the analytically continued exterior formula at radius zero first removes the intercept. The positive variance normalization then divides out, leaving the independent functions $x/(x+b_i^2)$ of $x=r^2$, distinguished by their simple poles.

For a nonzero angular order $m$, divide the radial coefficient by the common positive taper $h^m$, using [the same notation](FIELD-LAW.md#1-the-angular-terms-determine-the-directional-dilution). The seven band terms have a finite normalization and vanish toward zero. At orders 1–3 the additional local column after division tends to

$$
\frac{\text{support}}m\left[\left(\frac{s}{3}\right)^m-1\right]\ne0 .
$$

Indeed the ratio of the local taper to $h$ is $\sqrt{(x+s^2)/(x+3^2)}$, and the remaining envelope tends to one. Analyticity on $0<r<D$ therefore removes the local coefficient before the same pole test on the bands. Counting gives $1+7+16\cdot7+6=126$. At $s=3$ or zero support there are only 120 independent columns.

Now choose two isotropic reaches with one common source scale, power and amplitude and put a nonsingular Gaussian law on the correction coefficients in each family. Their affine supports are disjoint by [transport separation](FIELD-LAW.md), hence have total variation one. For any $1\le n\le126$ in the active case, the first $n$ independent columns already give full row rank for almost every $n$-tuple by the analytic determinant argument. Both evaluated laws then have positive Gaussian densities on all of $\mathbb R^n$, so their total variation is strictly below one. One fixed pair thus fails to preserve its distance at every smaller generic count. When all available correction spaces have dimension at most 120 and one such common scale and power is available, the same argument and the upper theorem give a threshold of 121.

This lower example does not establish a minimum count for a particular packet, forecast or comparison.

## The simultaneous requirement has a different threshold

To recover **every** model field on one generic tuple, the sufficient count 252 is also sharp in the active case. The two fields in this counterexample can depend on the tuple. There is no contradiction with almost sure recovery for two fixed laws.

Take angular power 2 and source scales $s_1=12,s_2=48$ km. Their correction spaces intersect only in constants. To prove this, set $x=r^2$, $y_j=h_j^2=x(1-x/D^2)/(x+s_j^2)$, and $N_j=\sqrt{T_2(y_j)/W_2(y_j)}$ with the [variance polynomials and spectral bounds](PROBES.md#exact-check-of-the-pole). In an identity between two corrections, take one harmonic of order $m$, including $m=0$, and divide by $h_1^m$. The band terms have the form

$$
N_j(h_j/h_1)^m f_j(x),\qquad
f_j(x)=\sum_i c_{ji}\frac{x}{x+b_i^2}.
$$

The taper ratios $\sqrt{(x+s_1^2)/(x+s_j^2)}$ and the divided local terms are analytic for all $x>0$. Use the exterior radial formulas only. Let $t_*\in(1.05,1.06)$ give the simple zero of $T_2(-t)$. The polynomial $W_2(-t)$ stays positive on $0\le t\le1.06$. After normalization its first two terms sum to at least $1-2(0.467)(1.06)>0$. The remaining alternating terms start positive and decrease in magnitude, by the same rational coefficient bounds.

Beyond $x=D^2$ each $y_j$ decreases strictly, reaching $-t_*$ at distinct points $x_1<x_2$. The identity of divided expressions continues analytically up to $x_1$. Unless $f_1$ vanishes identically, the square of the first band term has a zero of odd order at $x_1$, even if $f_1(x_1)=0$. The sum of every other term is analytic through $x_1$ and its square cannot have that zero order. Thus $f_1=0$. Continue the remaining identity up to $x_2$ to obtain $f_2=0$ by the same argument. Only these analytical expressions extend beyond the model disk.

At orders 1–3, dividing the remaining two local terms by their common envelope and the local taper of scale 3 km to power $m$ gives

$$
A\left[1-\left(\frac{x+9}{x+s_1^2}\right)^{m/2}\right]
+B\left[1-\left(\frac{x+9}{x+s_2^2}\right)^{m/2}\right]=0 .
$$

Continue this identity to $x\to-9$ from above. Then $A+B=0$ and the unequal scales give $A=B=0$. Only the shared intercept remains.

The sum of the correction spaces therefore has dimension $2\cdot126-1=251$. On any generic tuple of at most 251 evaluations, that sum maps onto the entire observation space by the rank argument. Hence it can cancel the difference of two isotropic transported means at these scales on that tuple. The two resulting fields agree on the tuple and are distinct by transport separation. With zero support the same pair of scales instead gives dimension $2\cdot120-1=239$ and the simultaneous threshold is 240.

## An exceptional ring can help or hurt

At any fixed radius the correction spans the 17 real Fourier functions through order eight. Two isotropic reaches differ there only by a constant. Changing one intercept can make two different model fields identical around the entire circle. Even infinitely many bearings there would not distinguish those point masses.

Conversely compare one isotropic reach with a mean having nonconstant angular dilution, such as the finite block with positive eccentricity. Their difference on that ring is outside the 17-dimensional span. A finite trigonometric representation of the log dilution would force its polynomial to be constant by the [logarithmic-derivative argument](FIELD-LAW.md#1-the-angular-terms-determine-the-directional-dilution). With 18 generic bearings **on the circle**, the 17 Fourier columns together with this mean difference have rank 18 by the same analytic determinant proof in one angular dimension. These two families then have disjoint evaluation sets. This ring design has zero probability under the area-based genericity assumption.

## Adding a nugget to the probes

Training noise changes the conditional coefficient distribution. Fresh independent Gaussian noise on the **probes** changes the observation itself. For any finite probe count and any common positive definite error covariance on log values, total variation strictly decreases whenever the original two field laws differ. Indeed write their signed difference as $\delta(P'-Q')$ by normalizing its positive and negative parts, with $\delta>0$ the original distance. After noisy evaluation $P',Q'$ have everywhere-positive Lebesgue densities. Those densities have positive overlap, so the new distance is strictly less than $\delta$.

The loss can be arbitrarily small. For two deterministic vectors with common Gaussian covariance $\Sigma$, the noisy distance is $2\Phi(\|\Sigma^{-1/2}\Delta\|/2)-1$ where $\Delta$ is the vector difference. Whitening and projecting onto the mean difference gives the separating half-space and this formula. A shared random offset alone is singular noise and leaves angular contrasts intact. Rounding or censoring needs its own analysis.

The [manufactured checks](../../../../tests/test_calibration_probe_count.py) exercise the column ranks, both exceptional-ring examples and the effect of independent versus common noise. The determinant and support arguments establish the real-arithmetic claims.
